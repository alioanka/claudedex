"""Sniper: pool detection, screening, honest paper fills, exits, live gates."""
import time
from datetime import timedelta

import base58
import pytest

import modules.sniper.core.sniper_engine as engine_module
from core import dry_run as dry_run_module
from modules.sniper.core.sniper_engine import DEFAULTS, Snipe, SniperEngine, exit_signal, parse_setting, utcnow
from modules.sniper.core.solana_listener import SOURCES, NewPool, SolanaListener, parse_pool_creation
from modules.sniper.core.token_safety import Market, ScreenConfig, market_rejection, token_rejection
from modules.solana_strategies.jupiter_helper import SwapResult
from modules.solana_strategies.rugcheck import RugReport, parse_report
from modules.solana_strategies.solana_rpc import SOL_MINT

MINT = "7xKXtg2CW87d97TXJSDpbD5jBkheTqA83TZRuJosgAsU"
SOL = 1_000_000_000


class FakeJupiter:
    """1 SOL buys 1000 tokens (6 decimals); `sell_factor` scales what a sale returns."""
    max_priority_fee_lamports = 0
    pubkey = "wallet"

    def __init__(self):
        self.sell_factor = 0.99
        self.last_quote_error = None
        self.swaps = []
        self.next_swap = None

    async def get_quote(self, input_mint, output_mint, amount, slippage_bps, **_):
        if self.sell_factor == 0 and output_mint == SOL_MINT:
            self.last_quote_error = "no_route"
            return None
        self.last_quote_error = None
        if input_mint == SOL_MINT:
            return {"outAmount": str(amount)}
        return {"outAmount": str(int(amount * self.sell_factor))}

    async def swap(self, input_mint, output_mint, raw, slippage, *, blocked, on_signed, urgent):
        if blocked():
            return SwapResult("blocked")
        await on_signed("sig")
        self.swaps.append((input_mint, output_mint, raw))
        return self.next_swap

    async def close(self):
        pass


class FakeRpc:
    urls = ["x"]

    def __init__(self):
        self.blockers, self.balance, self.status, self.outcome = [], (0, 6), None, None

    async def mint_blockers(self, mint):
        return self.blockers

    async def mint_decimals(self, mint):
        return 6

    async def token_balance(self, owner, mint):
        return self.balance

    async def sol_balance(self, owner):
        return 10 * SOL

    async def signature_status(self, signature):
        return self.status

    async def transaction_outcome(self, signature, owner, attempts=5):
        return self.outcome

    async def close(self):
        pass


def pair(price=0.15, liquidity=50_000, buys=60, sells=20):
    return {"priceUsd": str(price), "liquidity": {"usd": liquidity}, "baseToken": {"address": MINT, "symbol": "NEW"},
            "txns": {"m5": {"buys": buys, "sells": sells}}}


def report(**changes):
    return RugReport(**{"mint": MINT, "holders": 500, "top_holder_pct": 4, "top10_pct": 18, "lp_locked_pct": 100,
                        **changes})


def gate(ok):
    async def allowed(module, *, live):
        assert module == "sniper" and live
        return ok, "edge verdict NEGATIVE"
    return allowed


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.setattr(dry_run_module, "_GLOBAL_KILL_SWITCH", False)
    monkeypatch.setattr(engine_module, "is_module_paused", lambda module: False)
    monkeypatch.setattr(engine_module, "FLAG_DIR", tmp_path)
    monkeypatch.setattr(engine_module, "entries_allowed", gate(True))
    eng = SniperEngine()
    eng.jupiter, eng.rpc = FakeJupiter(), FakeRpc()
    eng.sol_price, eng._unrestored, eng.is_running = 150.0, False, True
    eng.cfg["sniper_paper_latency_s"] = 0.0
    eng.market = {MINT: pair()}
    eng.report = report()

    async def pairs(session, mints):
        return {m: eng.market[m] for m in mints if m in eng.market}

    async def fetch(session, mint):
        return eng.report

    async def session():
        return None

    async def sol(mint):
        return eng.sol_price, "test"
    monkeypatch.setattr(engine_module, "dexscreener_pairs", pairs)
    monkeypatch.setattr(engine_module, "fetch_report", fetch)
    eng.prices.session, eng.prices.get_price = session, sol
    return eng


def listed(age_s=400.0):
    now = time.time()
    return NewPool(MINT, "pool", "pump_fun", now - age_s, now, "sig")


async def buy(eng):
    eng.watch(listed())
    await eng._screen_watchlist()
    return eng.active_snipes.get(MINT)


async def settle(eng):
    await eng._monitor()
    while eng._tasks:
        await next(iter(eng._tasks))


# ---- detection -------------------------------------------------------------

def creation_tx(source, data, base=MINT, quote=SOL_MINT, inner=False, err=None):
    accounts = [f"acc{i}" for i in range(12)]
    accounts[source.pool_at], accounts[source.base_at], accounts[source.quote_at] = "POOL", base, quote
    ix = {"programId": source.program, "accounts": accounts, "data": base58.b58encode(data).decode()}
    return {"meta": {"err": err, "innerInstructions": [{"instructions": [ix]}] if inner else []},
            "transaction": {"message": {"instructions": [] if inner else [ix]}}}


@pytest.mark.parametrize("source", list(SOURCES.values()), ids=lambda s: s.name)
def test_pool_creation_is_recognised_and_a_swap_is_not(source):
    creation = source.create[0] + b"\x00" * 8
    assert parse_pool_creation(creation_tx(source, creation, inner=True), source) == (MINT, "POOL")
    # SOL listed first: the token is still the other side.
    assert parse_pool_creation(creation_tx(source, creation, SOL_MINT, MINT), source) == (MINT, "POOL")
    assert parse_pool_creation(creation_tx(source, b"\x09" + b"\x00" * 16), source) is None
    assert parse_pool_creation(creation_tx(source, creation, err={"InstructionError": []}), source) is None


async def test_listener_pages_with_a_cursor_and_retries_unreadable_transactions(monkeypatch):
    monkeypatch.setenv("SNIPER_AMM_SOURCES", "pump_fun")
    source, calls = SOURCES["pump_fun"], []

    class Rpc:
        ready = False

        async def call(self, method, params):
            calls.append((method, params))
            if method == "getSignaturesForAddress":
                return [] if "until" in params[1] else [{"signature": "s1", "err": None, "blockTime": time.time()}]
            return creation_tx(source, source.create[0]) if self.ready else None
    rpc = Rpc()
    listener = SolanaListener(rpc)
    assert await listener.poll() == []
    rpc.ready = True
    pools = await listener.poll()
    assert [p.mint for p in pools] == [MINT] and listener.status == "ok"
    assert calls[-2][1][1]["until"] == "s1"


async def test_listener_reports_an_rpc_that_refuses_the_key():
    class Rpc:
        async def call(self, method, params):
            raise ConnectionError("https://rpc: HTTP 401")
    listener = SolanaListener(Rpc())
    assert await listener.poll() == []
    assert listener.status == "rpc_auth_failed"


# ---- screening -------------------------------------------------------------

def test_a_real_rugcheck_payload_can_pass():
    """The old parser read fields that do not exist, so holders and liquidity were always 0."""
    parsed = parse_report(MINT, {
        "totalMarketLiquidity": 80_000, "totalHolders": 640, "token": {"supply": 1000}, "creatorBalance": 10,
        "topHolders": [{"address": "a", "pct": 3.0}], "markets": [{"lp": {"lpLockedPct": 100}}], "risks": []})
    assert token_rejection([], parsed, ScreenConfig()) is None


def test_missing_safety_data_rejects_but_not_for_ever():
    config = ScreenConfig()
    for blockers, rug in ((None, report()), ([], None)):
        rejection = token_rejection(blockers, rug, config)
        assert rejection.code == "safety_unavailable" and not rejection.final


def test_screening_gates():
    config = ScreenConfig()
    assert token_rejection(["freeze authority set"], None, config).final
    assert token_rejection([], report(danger_risks=["x"]), config).code == "danger"
    assert token_rejection([], report(holders=10), config).code == "low_holders"
    assert token_rejection([], report(creator_pct=20), config).code == "high_dev_holding"
    assert token_rejection([], report(top10_pct=60, lp_locked_pct=0), config).code == "low_score"
    assert market_rejection(Market(1, 1_000, 60, 20), config).code == "low_liquidity"
    assert market_rejection(Market(1, 50_000, 30, 0), config).code == "honeypot"
    assert market_rejection(Market(1, 50_000, 30, 20), config).code == "low_buy_sell_ratio"
    assert market_rejection(Market(1, 50_000, 60, 20), config) is None


async def test_young_pools_wait_and_rejected_ones_back_off(engine):
    engine.watch(listed(age_s=10))
    await engine._screen_watchlist()
    assert engine.stats["evaluated"] == 0
    engine.watchlist.clear()
    engine.market[MINT] = pair(liquidity=10)
    engine.watch(listed())
    await engine._screen_watchlist()
    await engine._screen_watchlist()
    assert engine.stats["evaluated"] == 1 and engine.rejections["low_liquidity"] == 1
    assert engine.watchlist[MINT].next_at > time.time() + 50


async def test_final_rejection_drops_the_token(engine):
    engine.rpc.blockers = ["permanent delegate"]
    assert await buy(engine) is None
    assert MINT not in engine.watchlist
    engine.watch(listed())
    assert MINT not in engine.watchlist


async def test_position_cap_blocks_before_any_screening(engine):
    engine.cfg["max_active_positions"] = 1
    engine.active_snipes["other"] = Snipe("t", "other", "O", 0.1, True)
    assert await buy(engine) is None
    assert engine.stats["evaluated"] == 0


# ---- paper accounting --------------------------------------------------------

async def test_paper_buy_and_sale_carry_every_cost(engine):
    snipe = await buy(engine)
    assert snipe.is_simulated and snipe.amount_raw == 50_000_000
    assert snipe.cost_sol > 0.05 + 0.002           # rent and fees on top of the swap
    assert snipe.entry_price == pytest.approx(0.05 * 150 / 50)
    await engine._sell(MINT, "MANUAL_CLOSE")
    expected = 0.05 * 0.99 - engine.paper_costs.network_lamports / SOL - snipe.meta["entry_fees_sol"] - 0.05
    assert engine._daily_pnl_usd == pytest.approx(expected * 150, rel=1e-6)
    assert engine._daily_pnl_usd < 0               # flat price is a loss


async def test_no_quote_means_no_trade(engine):
    engine.jupiter.sell_factor = 0
    assert await buy(engine) is None
    assert engine.rejections["not_tradable"] == 1


async def test_partial_sale_splits_cost_and_counts_towards_the_daily_loss(engine):
    snipe = await buy(engine)
    cost = snipe.cost_sol
    engine.jupiter.sell_factor = 1.4
    engine.market[MINT] = pair(price=0.21)
    await settle(engine)
    assert snipe.meta["partial_taken"] and snipe.amount_raw == 25_000_000
    assert snipe.cost_sol == pytest.approx(cost / 2)
    first = engine._daily_pnl_usd
    assert first > 0
    engine.jupiter.sell_factor = 1.0
    engine.market[MINT] = pair(price=0.15)
    await settle(engine)
    assert MINT not in engine.active_snipes and engine._daily_pnl_usd < first


async def test_price_spike_without_a_matching_quote_sells_nothing(engine):
    snipe = await buy(engine)
    engine.market[MINT] = pair(price=1.5)          # +900 % on the screen only
    await settle(engine)
    assert MINT in engine.active_snipes and not snipe.meta.get("partial_taken")


async def test_unsellable_paper_position_is_retried_and_then_written_off(engine):
    await buy(engine)
    engine.jupiter.sell_factor = 0
    await engine._sell(MINT, "STOP_LOSS")
    assert MINT in engine.active_snipes and engine.safety.exits[MINT].failures == 1
    state = engine.safety.exits[MINT]
    state.no_route, state.first_no_route_at = 9, time.monotonic() - 10_000
    await engine._sell(MINT, "STOP_LOSS")
    assert MINT not in engine.active_snipes and engine._daily_pnl_usd < -7


async def test_daily_loss_stops_entries_but_not_exits(engine):
    await buy(engine)
    engine._daily_pnl_usd = -60
    assert "daily loss" in engine._entry_block()
    assert await engine._sell(MINT, "STOP_LOSS")


# ---- exits -------------------------------------------------------------------

def test_exit_rules():
    cfg = dict(DEFAULTS)
    snipe = Snipe("t", MINT, "X", 0.05, True, 1, 0, entry_price=1.0, sol_price_at_entry=150,
                  meta={"liquidity_at_entry": 50_000})
    assert exit_signal(snipe, cfg, 1.1) is None
    assert exit_signal(snipe, cfg, 0.85) == ("STOP_LOSS", 1.0)
    assert exit_signal(snipe, cfg, 1.3) == ("PARTIAL_TAKE", 0.5)
    assert exit_signal(snipe, cfg, 5.0) == ("TAKE_PROFIT", 1.0)      # more than +300 % is a real exit too
    snipe.meta.update(partial_taken=True, high=1.5)
    assert exit_signal(snipe, cfg, 1.27) == ("TRAIL_STOP", 1.0)
    snipe.liquidity = 5_000
    assert exit_signal(snipe, cfg, 1.4) == ("LIQUIDITY_PULLED", 1.0)
    snipe.liquidity, snipe.opened_at = None, utcnow() - timedelta(hours=2)
    assert exit_signal(snipe, cfg, None) == ("TIME_STOP", 1.0)       # also without a price


async def test_dashboard_close_request_is_taken(engine, tmp_path):
    snipe = await buy(engine)
    flag = tmp_path / f".close_sniper_{snipe.trade_id}"
    flag.write_text("1")
    await settle(engine)
    assert not flag.exists() and MINT not in engine.active_snipes


# ---- live gates ----------------------------------------------------------------

class Risk:
    def __init__(self, ok=True):
        self.ok, self.seen = ok, []

    def set_balance_provider(self, provider):
        pass

    async def validate_trade(self, token, amount_usd, chain):
        self.seen.append(amount_usd)
        return self.ok, "no"


@pytest.fixture
def live(engine):
    engine.dry_run, engine.wallet = False, "wallet"

    async def saved(snipe):
        return True
    engine._save = saved
    return engine


async def test_live_needs_an_explicit_opt_in(live):
    live.set_risk_manager(Risk())
    assert await buy(live) is None and not live.jupiter.swaps
    assert "sniper_live_enabled" in live._entry_block()


async def test_live_entry_fails_closed_without_risk_approval(live):
    live.cfg["sniper_live_enabled"] = True
    assert await buy(live) is None                 # no RiskManager at all
    live._traded.clear()
    live.set_risk_manager(Risk(ok=False))
    assert await buy(live) is None and not live.jupiter.swaps
    assert live.risk_manager.seen == [pytest.approx(0.05 * 150)]     # USD, not SOL


async def test_unknown_buy_is_resolved_and_never_repeated(live):
    live.cfg["sniper_live_enabled"] = True
    live.set_risk_manager(Risk())
    live.jupiter.next_swap = SwapResult("unknown", "sig")
    snipe = await buy(live)
    assert snipe.meta["pending"]["side"] == "buy" and snipe.amount_raw == 0
    live.rpc.status = "confirmed"
    live.rpc.outcome = type("O", (), {"fee_lamports": 5000, "sol_delta_lamports": -52_000_000,
                                      "token_deltas": {MINT: 49_000_000}})()
    await settle(live)
    assert snipe.amount_raw == 49_000_000 and snipe.cost_sol == pytest.approx(0.052)
    assert len(live.jupiter.swaps) == 1


async def test_real_position_is_never_paper_closed(engine):
    engine.active_snipes[MINT] = Snipe("t", MINT, "X", 0.05, False, 50_000_000, 6, entry_price=0.15,
                                       sol_price_at_entry=150)
    assert await engine._sell(MINT, "STOP_LOSS") is False       # process runs in DRY_RUN
    assert MINT in engine.active_snipes and engine._daily_pnl_usd == 0


async def test_live_sale_uses_the_wallet_balance_and_the_realised_proceeds(live):
    live.active_snipes[MINT] = Snipe("t", MINT, "X", 0.05, False, 50_000_000, 6, entry_price=0.15,
                                     sol_price_at_entry=150)
    live.rpc.balance = (49_999_000, 6)
    live.jupiter.next_swap = SwapResult("confirmed", "sig", fee_lamports=5000, sol_delta_lamports=60_000_000)
    assert await live._sell(MINT, "TAKE_PROFIT")
    assert live.jupiter.swaps == [(MINT, SOL_MINT, 49_999_000)]
    assert live._daily_pnl_usd == pytest.approx(0.01 * 150)


async def test_operator_closes_a_real_position_while_paused(live, monkeypatch, tmp_path):
    monkeypatch.setattr(engine_module, "is_module_paused", lambda module: True)
    live.active_snipes[MINT] = Snipe("t", MINT, "X", 0.05, False, 50_000_000, 6, entry_price=0.15,
                                     sol_price_at_entry=150)
    live.rpc.balance = (50_000_000, 6)
    live.jupiter.next_swap = SwapResult("confirmed", "sig", fee_lamports=5000, sol_delta_lamports=60_000_000)
    seen = []
    swap = live.jupiter.swap

    async def spy(*args, blocked, **kwargs):
        seen.append(blocked())
        return await swap(*args, blocked=blocked, **kwargs)
    live.jupiter.swap = spy
    (tmp_path / ".close_sniper_t").touch()
    assert live._close_requests() == {"t"} and live._entry_block()
    assert await live._sell(MINT, "MANUAL_CLOSE")
    assert seen == [False] and MINT not in live.active_snipes


async def test_live_refuses_disabled_safety(live):
    live.cfg["safety_check_enabled"] = False
    with pytest.raises(RuntimeError, match="safety_check_enabled=false in LIVE mode"):
        live.check_live_settings()


def test_settings_survive_garbage():
    assert parse_setting("stop_loss_pct", "abc") == 15.0
    assert parse_setting("stop_loss_pct", "nan") == 15.0
    assert parse_setting("max_active_positions", "10.0") == 10
    assert parse_setting("sniper_live_enabled", None) is False


async def test_live_gate_refuses_real_entries(live, monkeypatch):
    live.cfg["sniper_live_enabled"] = True
    live.set_risk_manager(Risk())
    monkeypatch.setattr(engine_module, "entries_allowed", gate(False))
    assert await buy(live) is None
    assert not live.jupiter.swaps


async def test_open_position_publishes_its_mark(engine):
    snipe = await buy(engine)
    engine.market[MINT] = pair(price=0.14)
    await settle(engine)
    assert snipe.meta["marked_at"] and snipe.meta["unrealized_usd"] < 0


async def test_listener_does_not_grind_through_the_backlog_when_the_node_is_down():
    calls = []

    class Rpc:
        async def call(self, method, params):
            calls.append(method)
            raise ConnectionError("timeout")
    listener = SolanaListener(Rpc())
    listener._backlog.extend((SOURCES["pump_fun"], {"signature": str(i)}, 0) for i in range(50))
    await listener.poll()
    assert calls.count("getTransaction") == 3 and len(listener._backlog) == 50
