"""Polymarket: edges priced on real asks, honest marks, safe order lifecycle."""
import asyncio
import math
import sys
import types
from datetime import datetime, timezone

import pytest

from modules.polymarket import executor as ex
from modules.polymarket.gamma_client import GammaClient, final_yes_price, parse_market
from modules.polymarket.main_polymarket import PolymarketEngine
from modules.polymarket.pricing import (
    Fee, Leg, net_direction_return, settle_legs, size_basket)
from modules.polymarket.strategies import detect_neg_risk_baskets, detect_risk_free_arb


def raw_market(mid="1", yes="0.5", no="0.5", **kw):
    return {"id": mid, "question": "Q", "active": True, "closed": False,
            "outcomes": '["Yes","No"]', "outcomePrices": [yes, no],
            "clobTokenIds": [f"{mid}y", f"{mid}n"], "volume24hr": 1e5,
            "liquidity": 1e5, "bestBid": 0.49, "bestAsk": 0.51, **kw}


def book(*asks, bid=0.4):
    return {"asks": list(asks), "bids": [(bid, 100.0)]}


# ── pricing ────────────────────────────────────────────────────────────────
def test_taker_fee_formula_and_unknown_schedule_is_not_free():
    m = parse_market(raw_market(feesEnabled=True, feeSchedule={"rate": 0.04, "exponent": 1}))
    assert m["fee"].per_share(0.5) == pytest.approx(0.01)
    assert parse_market(raw_market(feesEnabled=True))["fee"].rate == 0.05
    assert parse_market(raw_market())["fee"].per_share(0.5) == 0.0


def test_fees_remove_an_edge_that_exists_gross():
    market = parse_market(raw_market())
    books = {"1y": book((0.48, 500.0)), "1n": book((0.49, 500.0))}
    sigs, best = detect_risk_free_arb([market], books)
    assert len(sigs) == 1 and best == pytest.approx(0.03 / 0.97 * 1e4)
    market["fee"] = Fee(0.05, 1.0)  # 2 x 1.25c on a 3c edge
    sigs, best = detect_risk_free_arb([market], books)
    assert sigs == [] and best < 60


def test_basket_stops_where_depth_kills_the_edge():
    legs = [Leg("1", "YES", "y", [(0.45, 10.0), (0.60, 1000.0)]),
            Leg("1", "NO", "n", [(0.50, 1000.0)])]
    b = size_basket(legs, 1.0, max_cost_usd=500.0, min_edge_bps=100.0)
    assert b["shares"] == pytest.approx(10.0)
    assert b["profit_usd"] == pytest.approx(0.5)
    assert [leg["limit_price"] for leg in b["legs"]] == [0.45, 0.50]


def test_mid_prices_alone_never_make_an_arb():
    market = parse_market(raw_market(yes="0.46", no="0.51"))
    assert detect_risk_free_arb([market], {}) == ([], None)


def test_neg_risk_no_basket_profit_is_the_worst_case():
    markets = [parse_market(raw_market(str(i))) for i in range(3)]
    event = {"id": "9", "title": "E", "end_date": None, "complete": False, "markets": markets}
    # Three NO shares cost 1.92 and pay at least 2.
    books = {f"{i}n": book((0.64, 200.0)) for i in range(3)}
    sigs, _ = detect_neg_risk_baskets([event], books)
    assert [s["signal_type"] for s in sigs] == ["neg_risk_no_basket"]
    d = sigs[0]["details"]
    worst = settle_legs(d["legs"], {"0": 1.0, "1": 0.0, "2": 0.0})
    assert worst == pytest.approx(d["locked_profit_usd"], abs=1e-2) and worst > 0


def test_yes_basket_needs_a_complete_event():
    markets = [parse_market(raw_market(str(i))) for i in range(2)]
    books = {f"{i}y": book((0.48, 200.0)) for i in range(2)}
    event = {"id": "9", "title": "E", "end_date": None, "complete": False, "markets": markets}
    assert detect_neg_risk_baskets([event], books)[0] == []
    assert len(detect_neg_risk_baskets([{**event, "complete": True}], books)[0]) == 1


def test_net_return_charges_spread_and_fees():
    assert net_direction_return("YES", 0.49, 0.51, 0.55, 0.57, Fee()) == pytest.approx(4.0)
    assert net_direction_return("NO", 0.49, 0.51, 0.55, 0.57, Fee()) == pytest.approx(-8.0)
    assert net_direction_return("YES", 0.5, 0.5, 0.5, 0.5, Fee(0.04, 1)) == pytest.approx(-2.0)
    assert net_direction_return("YES", None, None, 0.5, 0.5, Fee()) is None


def test_only_resolved_markets_have_a_payout():
    closed = dict(yes="1", no="0", closed=True)
    assert final_yes_price(parse_market(raw_market(**closed))) == 1.0
    assert final_yes_price(parse_market(raw_market(yes="1", no="0"))) is None
    assert final_yes_price(parse_market(
        raw_market(**closed, umaResolutionStatus="disputed"))) is None


def test_mark_uses_a_price_from_the_horizon_window_only():
    due = 1_000_000.0
    live = parse_market(raw_market(yes="0.7", no="0.3"))
    quote = PolymarketEngine._mark_quote
    assert quote(live, due, due + 60)["yes_price"] == 0.7
    assert quote(live, due, due + 86400) is None  # late price is not the horizon price
    ended = datetime.fromtimestamp(due - 10, timezone.utc).isoformat()
    done = parse_market(raw_market(yes="0", no="1", closed=True, closedTime=ended))
    assert quote(done, due, due + 86400)["yes_price"] == 0.0


def test_category_filter_paging_is_bounded(monkeypatch):
    calls = []

    async def fake(self, path, params):
        calls.append(params["offset"])
        return [raw_market(str(params["offset"] + i)) for i in range(params["limit"])]
    monkeypatch.setattr(GammaClient, "_get_json", fake)
    assert asyncio.run(GammaClient().fetch_active_markets(category_filter="nope")) == []
    assert len(calls) == 20


# ── executor ───────────────────────────────────────────────────────────────
LIVE = {"shadow_mode": False, "live_execution_enabled": True, "order_fill_timeout_s": 2}


def pair_signal(**extra):
    market = parse_market(raw_market())
    sig = detect_risk_free_arb(
        [market], {"1y": book((0.48, 500.0)), "1n": book((0.49, 500.0))})[0][0]
    return {**sig, **extra}


class Client:
    """CLOB fake: `script` maps token+side to (post response or exception)."""

    def __init__(self, script):
        self.script, self.posted = script, []

    def create_order(self, args, options):
        return (args, options)

    def post_order(self, order, order_type):
        args, _ = order
        self.posted.append((args.token_id, args.side, args.price, order_type))
        answer = self.script[(args.token_id, args.side)]
        if isinstance(answer, Exception):
            raise answer
        return {"orderID": f"{args.token_id}{args.side}", "status": answer}

    def get_order(self, order_id):
        return {"status": "ORDER_STATUS_MATCHED"}

    def cancel_order(self, payload):
        pass


@pytest.fixture
def live(monkeypatch):
    sdk = types.ModuleType("py_clob_client_v2")
    ns = types.SimpleNamespace
    sdk.OrderArgs = lambda **k: ns(**k)
    sdk.OrderPayload = lambda **k: ns(**k)
    sdk.PartialCreateOrderOptions = lambda **k: ns(**k)
    sdk.OrderType = ns(FOK="FOK", FAK="FAK")
    monkeypatch.setitem(sys.modules, "py_clob_client_v2", sdk)
    monkeypatch.setattr("core.dry_run.should_skip_live", lambda *a, **k: False)

    def make(script, config=LIVE):
        e = ex.PolymarketExecutor(None, config)
        e._clob_client = Client(script)
        e.rows = []

        async def record(**row):
            e.rows.append(row)
            return len(e.rows)
        e._record_trade = record

        async def intent_done(row_id):
            e.rows = [r for r in e.rows if r["status"] != "live_pending"]
        e._drop_intent = intent_done

        async def allow(*a):
            return True, "ok"
        e.allocation_guard = types.SimpleNamespace(check=allow)
        return e
    return make


def run(e, sig=None):
    return asyncio.run(e.execute_arb(sig or pair_signal(), module_dry_run=False))


@pytest.mark.parametrize("config", [
    {}, {"shadow_mode": False}, {"live_execution_enabled": True},
    {"shadow_mode": "false", "live_execution_enabled": "true"}])
def test_any_closed_gate_keeps_it_simulated(live, config):
    e = live({}, config)
    assert run(e)["status"] == "simulated"
    assert e._clob_client.posted == [] and e.rows[0]["is_simulated"]


def test_baskets_never_go_live(live):
    e = live({})
    assert run(e, pair_signal(signal_type="neg_risk_no_basket"))["skip_reason"] \
        == "shadow_only_strategy"
    assert e._clob_client.posted == []


def test_pair_fills_and_counts_exposure(live):
    e = live({("1y", "BUY"): "matched", ("1n", "BUY"): "matched"})
    assert run(e)["status"] == "live_filled"
    assert e.live_exposure["1"] == pytest.approx(pair_signal()["details"]["cost_usd"], abs=0.01)
    assert {p[3] for p in e._clob_client.posted} == {"FOK"}


def test_failed_second_leg_is_sold_back_and_booked_as_a_sale(live):
    refused = Exception("no match")
    refused.status_code = 400
    e = live({("1y", "BUY"): "matched", ("1n", "BUY"): refused, ("1y", "SELL"): "matched"})
    assert run(e)["status"] == "live_leg2_failed"
    assert e._clob_client.posted[-1][:2] == ("1y", "SELL")
    assert e.live_exposure == {}
    assert [(r["status"], r["side"]) for r in e.rows] == [
        ("live_leg2_failed", "BUY"), ("live_unwound", "SELL")]


def test_unknown_second_leg_keeps_the_first_and_reserves_both(live):
    e = live({("1y", "BUY"): "matched", ("1n", "BUY"): TimeoutError(), ("1y", "SELL"): "matched"})
    kept = []

    async def drop(row_id):
        kept.append(row_id)
    e._drop_intent = drop
    assert run(e)["status"] == "live_pending"
    assert ("1y", "SELL") not in [p[:2] for p in e._clob_client.posted]
    cost = pair_signal()["details"]["cost_usd"]
    assert e.live_exposure["1"] == pytest.approx(cost, abs=0.01)
    assert e.rows[-1]["status"] == "live_pending" and e.rows[-1]["size_usd"] == pytest.approx(cost, abs=0.01)
    assert len(e.rows[-1]["details"]["legs"]) == 2 and kept == [1]


@pytest.mark.parametrize("reported, price, basis", [
    ("fills", 0.46, "fills"), (None, 0.90 * 0.48, "worst_allowed_price"),
    ("nonsense", 0.90 * 0.48, "worst_allowed_price")])
def test_sell_back_is_booked_at_fills_or_the_worst_price(live, reported, price, basis):
    refused = Exception("no match")
    refused.status_code = 400
    e = live({("1y", "BUY"): "matched", ("1n", "BUY"): refused, ("1y", "SELL"): "matched"})
    sig = pair_signal()
    sig["details"]["best_bid"] = 0.48
    shares = math.floor(sig["details"]["shares"] * 100) / 100
    post, booked = e._clob_client.post_order, []

    def with_proceeds(order, order_type):
        amount = str(shares * price) if reported == "fills" else reported
        return {**post(order, order_type), "takingAmount": amount}

    async def settle(row_id, pnl):
        booked.append(pnl)
    e._clob_client.post_order, e._settle_row = with_proceeds, settle
    run(e, sig)
    yes = sig["details"]["legs"][0]
    assert e.rows[-1]["details"]["price_is"] == basis
    assert booked[0] == pytest.approx(shares * (price - yes["price"]) - 2 * yes["fee_usd"], abs=0.011 * shares)
    assert booked[0] < 0


def test_a_pause_between_the_legs_does_not_stop_the_sell_back(live, monkeypatch):
    refused = Exception("no match")
    refused.status_code = 400
    e = live({("1y", "BUY"): "matched", ("1n", "BUY"): refused, ("1y", "SELL"): "matched"})
    post = e._clob_client.post_order

    def paused_after_first(order, order_type):
        monkeypatch.setattr("core.dry_run.should_skip_live", lambda *a, **k: True)
        return post(order, order_type)
    e._clob_client.post_order = paused_after_first
    run(e)
    assert e._clob_client.posted[-1][:2] == ("1y", "SELL") and e.live_exposure == {}


def test_timeout_on_post_is_treated_as_possibly_filled(live):
    e = live({("1y", "BUY"): TimeoutError(), ("1y", "SELL"): Exception("down")})
    assert run(e)["status"] == "live_leg2_failed"
    assert ("1n", "BUY") not in [p[:2] for p in e._clob_client.posted]
    assert e.live_exposure["1"] > 0  # not forgotten
    assert e.rows[-1]["status"] == "live_unwind_failed"


def test_risk_gate_fails_closed_on_bad_numbers():
    e = ex.PolymarketExecutor(None, {"max_total_exposure_usd": "nan"})
    assert e._validate_risk("1", 1.0) == "risk:total_exposure_cap"
    e.config = {"max_open_markets": "many"}
    assert e._validate_risk("1", 1.0) == "risk:gate_error"


def test_tick_rounding_never_loses_the_fill():
    assert ex.round_to_tick(0.4801, 0.01, "BUY") == 0.49
    assert ex.round_to_tick(0.4899, 0.01, "SELL") == 0.48
    assert ex.round_to_tick(0.48, 0.01, "BUY") == 0.48
