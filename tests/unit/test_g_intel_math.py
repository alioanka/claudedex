"""Advisory maths checked against values worked out independently, and feeds against fakes."""
import math
import statistics
from datetime import datetime, timedelta, timezone

import pytest

from modules.backtest_replay.core.replay_engine import run_replay
from modules.backtest_replay.core.trade_loader import RecRow, TradeRow
from modules.basis_desk import venues
from modules.basis_desk.carry_math import FeeModel, plan_carry
from modules.clmm_lp import engine as clmm_engine, fee_il_math as clmm
from modules.execution_quality.core.cost_model import TradeCostInputs, compute_trade_cost
from modules.intent_solver.main_intent_solver import IntentSolverEngine
from modules.market_data_warehouse.core import sources
from modules.meta_controller.core.health_scorer import (
    MetaThresholds, ModulePerf, TrackStats, decide, max_drawdown, sharpe,
)
from modules.options_vol import vol_math
from modules.options_vol.executor import OptionsVolExecutor
from modules.options_vol.hedge_advisor import build_hedge_advisory, build_surface, enrich_chain
from modules.param_tuner.core import bandit, challenge
from modules.portfolio_allocator.core.allocator import (
    AllocationInput, allocate, conservative_sharpe,
)
from modules.regime_allocator.core import regime_engine
from modules.sentinel.core.detectors import detect_full_rejection, extract_candidate_flow
from modules.treasury.core import treasury_engine


# ---- Sharpe, drawdown, allocation ----------------------------------------

def test_sharpe_is_annualised_from_days_less_one_standard_error():
    days = [1.0, 2.0, 0.0, 3.0] * 5
    daily = statistics.mean(days) / statistics.stdev(days)
    error = math.sqrt((1 + daily ** 2 / 2) / 20)
    assert conservative_sharpe(days) == pytest.approx((daily - error) * math.sqrt(365))
    assert conservative_sharpe(days[:13]) is None
    assert conservative_sharpe([1.0] * 20) is None


def test_losing_modules_get_nothing_and_floors_never_overflow():
    book = [AllocationInput(f"m{i}", True, 9.0) for i in range(3)]
    book += [AllocationInput("bad", True, -1.0, losing=True), AllocationInput("new", True, None)]
    report = allocate(book, 1000)
    pct = {p.module: p.pct_of_book for p in report.proposals}
    assert pct["bad"] == 0 and pct["new"] == 5
    assert sum(pct.values()) == pytest.approx(90, abs=0.05) and report.reserve_pct == pytest.approx(10, abs=0.05)
    alone = allocate([AllocationInput("weak", True, 0.2)], 1000)
    assert alone.proposals[0].pct_of_book == pytest.approx(9.0)  # 0.2/2 of 90%, not scaled up


def test_drawdown_and_trade_sharpe():
    newest_first = [2.0, -4.0, -2.0, 10.0]  # curve 10, 8, 4, 6
    assert max_drawdown(newest_first) == (6.0, 0.6)
    values = [1.0, -1.0, 2.0, 0.5, 3.0]
    assert sharpe(values) == pytest.approx(statistics.mean(values) / statistics.stdev(values))


def test_meta_live_loss_pauses_before_any_sample_minimum():
    th = MetaThresholds()
    perf = ModulePerf("sniper", TrackStats(), TrackStats(1, 0, -(th.pause_loss_usd + 1), [-1.0]))
    assert decide(perf, currently_paused=False, th=th).decision == "pause"
    paper = ModulePerf("sniper", TrackStats(1, 0, -9999.0, [-9999.0]), TrackStats())
    assert decide(paper, currently_paused=False, th=th).decision == "keep"


# ---- replay ---------------------------------------------------------------

def test_replay_charges_only_paper_trades_inside_live_periods():
    t0 = datetime(2026, 1, 1)

    def at(h):
        return t0 + timedelta(hours=h)

    trades = [TradeRow("m", at(1), 10, True), TradeRow("m", at(3), -4, True),
              TradeRow("m", at(4), -3, False), TradeRow("m", at(6), 1, True)]
    recs = [RecRow(at(2), "m", "to_live", 1.0, True), RecRow(at(5), "m", "to_dry", 1.0, True)]
    [r] = run_replay({"m": trades}, recs, "approve_all", {"live_haircut_usd_per_trade": 0.5}).per_module
    assert (r.actual_pnl_usd, r.counterfactual_pnl_usd, r.n_live_window_trades) == (4, 3.5, 2)
    assert r.max_drawdown_usd == 7.5 and r.max_drawdown_pct == 75.0
    assert r.equity_curve[-1][1] == 3.5


# ---- parameter tuner --------------------------------------------------------

def _arms(current, other):
    state = bandit.new_state("k", 1.0, 2.0, 2)
    for value, rewards in ((1.0, current), (2.0, other)):
        for x in rewards:
            bandit.update(state, value, x)
    return bandit.propose(state, 1.0, c=0.0, min_pulls_exploit=5, improvement_margin=0.05, lo=1, hi=2)


def test_bandit_needs_a_significant_gain_over_a_measured_current_value():
    tight, noisy = [0.6, 0.61, 0.6, 0.59, 0.6], [0.1, 1.0, 0.9, 0.2, 0.9]
    assert _arms([0.5, 0.51, 0.5, 0.49, 0.5], tight).kind == "exploit"
    assert _arms([0.9, 0.1, 0.8, 0.2, 0.5], noisy) is None
    assert _arms([], tight) is None and _arms([], []) is None  # no baseline yet


def test_challenge_needs_a_significant_paired_gain():
    lucky = [(0.1, -5.0)] + [(0.9, 1.0)] * 39          # one avoided loss decides everything
    steady = [(0.1, -5.0 + i % 2) for i in range(20)] + [(0.9, 1.0)] * 20

    def verdict(obs):
        return challenge.resolve(*challenge.accumulate(obs, 0.0, 0.5, 5.0), min_samples=20,
                                 min_edge_pct=1.0, window_elapsed=True)[0]

    assert verdict(lucky) == challenge.VERDICT_FAILED
    assert verdict(steady) == challenge.VERDICT_PASSED
    assert challenge.resolve(0, 0, 0, 0, min_samples=1, min_edge_pct=1, window_elapsed=False) is None


# ---- trading cost -----------------------------------------------------------

def test_trade_cost_by_hand():
    r = compute_trade_cost(TradeCostInputs(
        module="dex", trade_ref="1", notional_usd=1000, side="buy", is_simulated=False, venue="x",
        quoted_entry_price=100, entry_price=101, quoted_exit_price=110, exit_price=109.45,
        fee_usd=2, gas_usd=1, gross_pnl_usd=80, net_pnl_usd=77))
    assert (r.fee_bps, r.gas_bps) == (20, 10)
    assert r.entry_slippage_bps == pytest.approx(100) and r.exit_slippage_bps == pytest.approx(50)


# ---- options ----------------------------------------------------------------

def test_black76_textbook_value_and_put_call_parity():
    f, k, t, vol = 100.0, 95.0, 0.5, 0.4
    cdf = statistics.NormalDist().cdf
    d1 = (math.log(f / k) + vol ** 2 / 2 * t) / (vol * math.sqrt(t))
    call = f * cdf(d1) - k * cdf(d1 - vol * math.sqrt(t))
    assert vol_math.black_price(f, k, t, vol, "call") == pytest.approx(call)
    assert call - vol_math.black_price(f, k, t, vol, "put") == pytest.approx(f - k)
    assert vol_math.implied_vol(call, f, k, t, "call") == pytest.approx(vol, abs=1e-4)
    assert vol_math.black_delta(f, k, t, vol, "call") == pytest.approx(cdf(d1))


NOW = datetime(2026, 6, 12, 12, tzinfo=timezone.utc)
CFG = dict(hedge_delta_threshold_usd=1000, hedge_coverage_ratio=0.5, tenor_min_days=5, tenor_max_days=45,
           max_premium_per_hedge_usd=1e9, collar_min_ivrv=1.15, min_open_interest=10, max_quote_spread_frac=0.25)


def _chain(index, forwards, vol=0.55):
    rows = []
    for expiry, forward in forwards.items():
        t = (datetime.strptime(expiry, "%d%b%y").replace(hour=8, tzinfo=timezone.utc) - NOW).total_seconds() / (365 * 86400)
        for k in range(80_000, 125_000, 2_000):
            for cp, kind in (("C", "call"), ("P", "put")):
                mark = vol_math.black_price(forward, k, t, vol, kind) / forward
                rows.append(dict(instrument_name=f"BTC-{expiry}-{k}-{cp}", mark_price=mark, underlying_price=forward,
                                 bid_price=mark * 0.95, ask_price=mark * 1.05, open_interest=50))
    chain = enrich_chain(rows, index, NOW)
    return dict(chain=chain, surface=build_surface(chain, index), index_price=index)


def test_futures_basis_does_not_leak_into_implied_vol():
    chain = _chain(100_000.0, {"26JUN26": 103_000.0})["chain"]
    assert max(abs(o["iv"] - 0.55) for o in chain) < 1e-3


def test_hedge_pays_the_ask_and_the_collar_shares_one_expiry():
    book = _chain(100_000.0, {"26JUN26": 100_000.0, "17JUL26": 100_000.0})
    adv = build_hedge_advisory(**book, fleet_net_delta_usd=41_000, rv=0.3, cfg=CFG)
    put, call = adv["legs"]
    assert (put["side"], call["side"]) == ("BUY", "SELL") and put["expiry"] == call["expiry"]
    row = next(o for o in book["chain"] if o["instrument_name"] == put["instrument_name"])
    assert put["premium_usd"] == pytest.approx(put["contracts"] * row["_raw"]["ask_price"] * 100_000, rel=1e-3)
    assert adv["hedged_delta_usd"] == pytest.approx(20_000)
    assert adv["executable"]
    small = build_hedge_advisory(**book, fleet_net_delta_usd=2_000, rv=0.6, cfg=CFG)
    assert small and not small["executable"]


class FakeExchange:
    def __init__(self):
        self.orders = []

    async def create_order(self, *order):
        self.orders.append(order)
        return {"id": "1"}


@pytest.mark.parametrize("contracts, sent", [(0.27, 0.2), (0.05, None)])
async def test_live_option_orders_are_whole_lots_at_the_ask(monkeypatch, contracts, sent):
    ex = OptionsVolExecutor(None, {})
    ex._exchange = FakeExchange()

    async def allowed(**_):
        return None
    monkeypatch.setattr(ex, "_resolve_skip_reason", allowed)
    leg = dict(side="BUY", instrument_name="BTC-X", contracts=contracts, premium_usd=100, limit_price_coin=0.0123)
    result = await ex.execute_leg(structure_id="s", suggestion_type="t", currency="BTC", leg=leg, signal={},
                                  module_dry_run=False)
    if sent:
        assert ex._exchange.orders == [("BTC-X", "limit", "buy", sent, 0.0123)]
    else:
        assert ex._exchange.orders == [] and result["skip_reason"] == "below_min_order_size"


# ---- CLMM ---------------------------------------------------------------------

def test_impermanent_loss_matches_the_full_range_formula():
    liquidity = clmm.liquidity_for_value(1000, 100, 1e-6, 1e12)
    r = 1.44
    hodl = 1000 * (1 + r) / 2
    expected = (2 * math.sqrt(r) / (1 + r) - 1) * hodl
    assert clmm.il_usd(liquidity, 100, 144, 1e-6, 1e12) == pytest.approx(expected, rel=1e-3)
    assert clmm.lvr_apr(0.8) == pytest.approx(0.08)


async def test_clmm_fee_share_comes_from_active_liquidity(monkeypatch):
    # $1000 in +-10% around 2000 against a pool with 100x that liquidity in range.
    ours = clmm.liquidity_for_value(1000, 2000, 1800, 2200)
    apr = clmm.position_fee_apr(2000, 1800, 2200, 1e6, 0.0005, 5e6, ours * 100)
    assert apr * 1000 == pytest.approx(1e6 * 0.0005 * 365 / 100)
    assert clmm.position_fee_apr(2000, 1800, 2200, 1e6, 0.0005, 5e6, None) == pytest.approx(0.0365)

    client = clmm_engine.PoolDataClient()
    replies = {"0x0dfe1681": "0x" + "0" * 24 + "a" * 40, "0xd21220a7": "0x" + "0" * 24 + "b" * 40,
               "0x1a686502": hex(5 * 10 ** 18)}

    async def call(chain, to, data):
        return replies.get(data) or hex(6 if "a" * 40 in to else 18)
    monkeypatch.setattr(client, "_eth_call", call)
    assert await client.active_liquidity("ethereum", "0xp") == pytest.approx(5e6)
    assert await client.active_liquidity("solana", "p") is None


async def test_clmm_refuses_pools_not_quoted_in_dollars(monkeypatch):
    engine = clmm_engine.ClmmLpEngine(None, {
        "candidate_pools": '[{"chain": "c", "pool_address": "p", "fee_rate_bps": 5}]'}, None, True)
    considered = []

    async def snapshot(chain, pool):
        return dict(price=1.0, volume_24h_usd=1.0, tvl_usd=1.0, base_symbol=base, quote_symbol=quote)

    async def consider(pool, snap):
        considered.append((base, quote))

    async def nothing(*_):
        engine.stats["scorecard"] = {}
    monkeypatch.setattr(engine.pool_data, "fetch_pool_snapshot", snapshot)
    monkeypatch.setattr(engine.pool_data, "active_liquidity", nothing)
    monkeypatch.setattr(engine, "_consider_pool", consider)
    monkeypatch.setattr(engine, "_mark_positions", nothing)
    monkeypatch.setattr(engine, "_update_scorecard", nothing)
    for base, quote in (("WETH", "USDC"), ("USDC", "WETH"), ("USDC", "USDT"), ("WBTC", "WETH")):
        await engine._cycle()
    assert considered == [("WETH", "USDC")]


# ---- basis --------------------------------------------------------------------

def test_funding_apr_uses_the_real_interval():
    def plan(hours):
        return plan_carry(symbol="X", venue="v", funding_bps=10, perp_price=1, spot_price=1,
                          fees=FeeModel(), funding_interval_hours=hours)

    assert plan(8).apr_gross_pct == pytest.approx(109.5)
    assert plan(4).apr_gross_pct == pytest.approx(219.0)


async def test_venue_quotes_carry_their_funding_interval(monkeypatch):
    async def fake(url, params=None):
        if url.endswith("fundingInfo"):
            return [{"symbol": "SOLUSDT", "fundingIntervalHours": 4}]
        if "premiumIndex" in url:
            return [{"symbol": s, "lastFundingRate": "0.0001", "markPrice": "10"} for s in ("SOLUSDT", "BTCUSDT")]
        if "ticker/price" in url:
            return [{"symbol": s, "price": "10"} for s in ("SOLUSDT", "BTCUSDT")]
        if bybit_down:
            return {"retCode": 10006, "retMsg": "rate limit"}
        return {"retCode": 0, "result": {"list": [
            {"symbol": "SOLUSDT", "lastPrice": "10", "markPrice": "10", "fundingRate": "0.0001",
             "fundingIntervalHour": "1"}]}}
    monkeypatch.setattr(venues, "_get_json", fake)
    monkeypatch.setattr(venues, "_binance_intervals", {})
    bybit_down = False
    got = await venues.BinancePublicClient().fetch_quotes(["SOLUSDT", "BTCUSDT"])
    assert (got["SOLUSDT"].interval_hours, got["BTCUSDT"].interval_hours) == (4, 8)
    bybit = venues.BybitPublicClient()
    assert (await bybit.fetch_quotes(["SOLUSDT"]))["SOLUSDT"].interval_hours == 1
    bybit_down = True
    assert await bybit.fetch_quotes(["SOLUSDT"]) == {} and "rate limit" in bybit.last_error


# ---- feeds ----------------------------------------------------------------------

async def test_warehouse_bybit_funding_sends_both_ends_and_raises_on_error(monkeypatch):
    seen = []

    async def fake(session, url, params):
        seen.append(params)
        return {"retCode": 0, "result": {"list": [
            {"fundingRateTimestamp": "1760000000000", "fundingRate": "0.0001"}]}}
    monkeypatch.setattr(sources, "_get_json", fake)
    assert len(await sources.fetch_bybit_funding(None, "BTC/USDT", start_ms=1_759_000_000_000)) == 1
    assert seen[0]["endTime"] > seen[0]["startTime"]

    async def refused(session, url, params):
        return {"retCode": 10001, "retMsg": "bad"}
    monkeypatch.setattr(sources, "_get_json", refused)
    with pytest.raises(ValueError):
        await sources.fetch_bybit_funding(None, "BTC/USDT")


async def test_regime_drops_the_open_bar_and_falls_back(monkeypatch):
    async def binance(session, symbol, interval, limit):
        raise ConnectionError("blocked")

    async def bybit(session, symbol, interval, limit):
        return [float(i) for i in range(limit)]
    monkeypatch.setattr(regime_engine, "_fetch_binance_closes", binance)
    monkeypatch.setattr(regime_engine, "_fetch_bybit_closes", bybit)
    got = await regime_engine.fetch_closes("4h", 5)
    assert got["BTC"] == [0, 1, 2, 3, 4] and got["ETH_source"] == "bybit"
    monkeypatch.setattr(regime_engine, "_fetch_bybit_closes", binance)
    assert await regime_engine.fetch_closes("4h", 5) is None


def test_sentinel_sees_the_snipers_full_rejection():
    flow = extract_candidate_flow({"tokens_analyzed": 200, "pools_passed": 0})
    assert detect_full_rejection("sniper", *flow, 25).severity == "critical"


async def test_intent_solver_prices_xdai_as_a_dollar(monkeypatch):
    engine = IntentSolverEngine(None, {"native_usd_fallback": 3000})

    async def none(*_, **__):
        return None
    monkeypatch.setattr(engine.prices, "price_usd", none)
    monkeypatch.setattr(engine.cow, "fetch_native_price", none)
    order = dict(kind="sell", buy_token="t", buy_amount=1)
    _, xdai = await engine._usd_context("xdai", order)
    _, eth = await engine._usd_context("mainnet", order)
    assert eth == pytest.approx(3000 * xdai)


# ---- treasury ---------------------------------------------------------------------

async def test_unreadable_stablecoin_is_unknown_not_zero(monkeypatch, caplog):
    async def native(*_):
        return 1.0

    async def broken(*_):
        raise ConnectionError("https://rpc.example/v2/SECRETKEY1234567890abcdef refused")
    monkeypatch.setattr(treasury_engine.br, "evm_native_balance", native)
    monkeypatch.setattr(treasury_engine.br, "evm_erc20_balance", broken)
    cfg = {"evm_tokens": {"base": [{"symbol": "USDC", "address": "0x1", "stable": True}]}}
    wallet = {"chain": "base", "address": "0xabc"}
    got = await treasury_engine._read_wallet(None, None, "u", wallet, cfg)
    assert got["stable_usd"] is None
    assert "SECRETKEY" not in caplog.text
    alerts = treasury_engine.evaluate_alerts(wallet, got, {"open_positions": 0, "exposure_usd": 0}, 5000.0, {})
    assert "reconcile_drift" not in {a["type"] for a in alerts}


def test_clmm_position_keeps_its_fee_share_as_the_price_moves():
    liquidity = clmm.liquidity_for_value(1000, 2000, 1800, 2200)
    fees = clmm.fee_usd_per_year(liquidity, 1000, 1e6, 0.0005, 5e6, liquidity * 100)
    assert fees == pytest.approx(1e6 * 0.0005 * 365 / 100)
    assert clmm.fee_usd_per_year(liquidity, 1000, 1e6, 0.0005, 5e6, None) == pytest.approx(36.5)
