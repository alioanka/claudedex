"""Solana engine: accounting, exits, pending swaps and live gates, with fake Jupiter and RPC."""
import time
from datetime import timedelta

import pytest

import modules.solana_trading.core.solana_engine as mod
from modules.solana_strategies.jupiter_helper import SwapResult
from modules.solana_strategies.solana_rpc import SOL_MINT, TOKEN_ACCOUNT_RENT_LAMPORTS, TxOutcome
from modules.solana_trading.core.models import Position, RiskMetrics, Strategy, utcnow
from modules.solana_trading.core.exits import exit_signal

MINT = "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263"
SOL = 1_000_000_000


class FakeJupiter:
    """Sells `rate` raw tokens per lamport with a fee on each side."""

    def __init__(self, rate=10.0, fee=0.003):
        self.rate, self.fee, self.sell_ok = rate, fee, True
        self.last_quote_error = None
        self.pubkey = "wallet"
        self.swaps, self.swap_result = [], None

    async def get_quote(self, inp, out, amount, slippage_bps=50, **_):
        if inp != SOL_MINT and not self.sell_ok:
            self.last_quote_error = "no_route"
            return None
        got = amount * self.rate if inp == SOL_MINT else amount / self.rate
        return {"outAmount": str(int(got * (1 - self.fee)))}

    async def swap(self, inp, out, amount, slippage_bps, *, blocked, on_signed=None, urgent=False, **_):
        if blocked():
            return SwapResult("blocked")
        await on_signed("SIG")
        self.swaps.append((inp, out, amount))
        return self.swap_result

    async def close(self):
        pass


class FakeRPC:
    urls, current_url = ["https://rpc.example/secret-key"], "https://rpc.example/secret-key"

    def __init__(self):
        self.balance, self.status, self.outcome = (10 ** 12, 6), "pending", None

    async def token_balance(self, owner, mint):
        return self.balance

    async def mint_decimals(self, mint):
        return 6

    async def sol_balance(self, owner):
        return 100 * SOL

    async def signature_status(self, sig):
        return self.status

    async def transaction_outcome(self, sig, owner):
        return self.outcome

    async def block_height(self):
        return 1

    async def close(self):
        pass


def gate(ok):
    async def allowed(module, *, live):
        assert module == "solana" and live
        return ok, "edge verdict NEGATIVE"
    return allowed


@pytest.fixture
def engine(monkeypatch, tmp_path):
    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "is_global_kill_switch", lambda: False)
    monkeypatch.setattr(mod, "entries_allowed", gate(True))
    e = mod.SolanaTradingEngine(None, ["jupiter", "pumpfun", "drift"])
    e.jupiter, e.rpc, e.wallet_pubkey = FakeJupiter(), FakeRPC(), "wallet"
    e.config._config_cache = {**e.config.DEFAULTS, "solana_paper_latency_s": 0.0,
                              "jupiter_position_size": 1.0}
    e.sol_price_usd = 100.0
    e.saved = []

    async def save(position):
        e.saved.append(dict(position.metadata))
        return True
    e._save_position = save
    e.sales = []

    async def store(position, row, full):
        e.sales.append((row, full))
    e._store_sale = store
    return e


def held(engine, simulated=True, strategy=Strategy.JUPITER, **meta):
    p = Position("id", MINT, "BONK", strategy, entry_price=0.01, current_price=0.01, amount_raw=10 ** 10,
                 decimals=6, value_sol=1.0, fees_paid=0.0, is_simulated=simulated, metadata=meta)
    engine.active_positions[MINT] = p
    return p


async def buy(engine):
    # 1 SOL = $100 buys ~10 000 tokens
    return await engine._open_position(MINT, "BONK", Strategy.JUPITER, 1.0, 0.01, {})


async def test_flat_round_trip_loses_exactly_its_costs(engine):
    assert await buy(engine)
    position = engine.active_positions[MINT]
    network = engine.paper_costs.network_lamports / SOL
    assert position.fees_paid == pytest.approx(network + TOKEN_ACCOUNT_RENT_LAMPORTS / SOL)
    assert await engine._close_position(MINT, "manual_close")
    row, full = engine.sales[0]
    expected = 0.997 ** 2 - 1 - 2 * network - TOKEN_ACCOUNT_RENT_LAMPORTS / SOL
    assert full and row[9] == pytest.approx(expected, abs=1e-6)
    assert row[12] > 0                      # fees_sol was always 0 in production
    assert engine.risk_metrics.consecutive_losses == 1


async def test_partial_sales_add_up_and_count_as_one_position(engine):
    position = held(engine)
    engine.jupiter.rate = 5.0               # price doubled: 1e10 raw -> ~2 SOL
    assert await engine._close_position(MINT, "partial_exit_tier1", 0.25)
    assert position.amount_raw == 7_500_000_000 and position.value_sol == pytest.approx(0.75)
    assert engine.total_trades == 0
    assert await engine._close_position(MINT, "max_hold_time")
    assert engine.total_trades == engine.winning_trades == 1
    network = engine.paper_costs.network_lamports / SOL
    assert engine.total_pnl_sol == pytest.approx(2 * 0.997 - 1 - 2 * network, abs=1e-6)


async def test_failed_partial_is_not_marked_as_done(engine):
    position = held(engine, strategy=Strategy.PUMPFUN)
    position.current_price = 0.0125
    signal = exit_signal(position, engine._cfg, 0.0125)
    assert signal.reason == "partial_exit_tier05"
    engine.jupiter.sell_ok = False
    await engine._execute_signal(MINT, signal)
    assert position.metadata["trailing"]["partials_done"] == []
    engine.jupiter.sell_ok = True
    await engine._execute_signal(MINT, signal)
    assert position.metadata["trailing"]["partials_done"] == ["tier05"]


async def test_unsellable_token_is_written_off_only_after_repeated_refusals(engine, monkeypatch):
    held(engine)
    engine.jupiter.sell_ok = False
    clock = [1000.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    for _ in range(mod.WRITE_OFF_ATTEMPTS):
        assert not await engine._close_position(MINT, "stop_loss")
    assert MINT in engine.active_positions
    clock[0] += mod.WRITE_OFF_AFTER_S
    assert await engine._close_position(MINT, "stop_loss")
    assert engine.sales[0][0][9] == pytest.approx(-1.0) and engine.sales[0][0][13] == "unsellable_write_off"


async def test_token_that_cannot_be_sold_back_is_not_bought(engine):
    engine.jupiter.sell_ok = False
    assert not await buy(engine) and not engine.active_positions


async def test_expensive_round_trip_is_not_bought(engine):
    engine.jupiter.fee = 0.02
    assert not await buy(engine)


async def test_wrong_market_price_cannot_trigger_a_buy(engine):
    assert not await engine._open_position(MINT, "BONK", Strategy.JUPITER, 1.0, 50.0, {})


async def test_pause_stops_paper_entries_but_not_exits(engine, monkeypatch):
    held(engine)
    monkeypatch.setattr(mod, "is_module_paused", lambda m: True)
    assert engine._entry_block() == "module paused"
    assert await engine._close_position(MINT, "stop_loss")


async def test_live_entry_needs_strategy_flag(engine):
    engine.dry_run = False
    assert not await buy(engine) and not engine.jupiter.swaps


async def test_operator_closes_a_real_position_while_paused(engine, monkeypatch):
    held(engine, simulated=False)
    engine.dry_run = False
    monkeypatch.setattr(mod, "is_module_paused", lambda m: True)
    engine.jupiter.swap_result = SwapResult("confirmed", "SIG", fee_lamports=10_000, sol_delta_lamports=SOL)
    seen = []
    swap = engine.jupiter.swap

    async def spy(*args, blocked, **kwargs):
        seen.append(blocked())
        return await swap(*args, blocked=blocked, **kwargs)
    engine.jupiter.swap = spy
    assert (await engine.close_position(MINT))[0]
    assert seen == [False] and MINT not in engine.active_positions


@pytest.mark.parametrize("block", ["dry_run", "kill"])
async def test_real_position_is_never_paper_closed(engine, monkeypatch, block):
    held(engine, simulated=False)
    engine.dry_run = block == "dry_run"
    monkeypatch.setattr(mod, "is_global_kill_switch", lambda: block == "kill")
    assert not await engine._close_position(MINT, "stop_loss")
    closed, why = await engine.close_position(MINT)
    assert not closed and "blocked" in why
    assert MINT in engine.active_positions and not engine.sales and not engine.jupiter.swaps


async def test_live_sell_books_realised_amount_and_sells_at_most_the_balance(engine):
    held(engine, simulated=False)
    engine.dry_run, engine.rpc.balance = False, (9_990_000_000, 6)
    engine.jupiter.swap_result = SwapResult("confirmed", "SIG", fee_lamports=10_000, sol_delta_lamports=SOL // 2)
    assert await engine._close_position(MINT, "stop_loss")
    assert engine.jupiter.swaps == [(MINT, SOL_MINT, 9_990_000_000)]
    assert engine.sales[0][0][9] == pytest.approx(-0.5)


async def test_unknown_balance_keeps_the_position(engine):
    held(engine, simulated=False)
    engine.dry_run, engine.rpc.balance = False, None
    for _ in range(5):
        assert not await engine._close_position(MINT, "stop_loss")
    assert MINT in engine.active_positions and not engine.jupiter.swaps


async def test_unknown_sell_is_never_sent_twice_and_resolves_later(engine):
    position = held(engine, simulated=False)
    engine.dry_run = False
    engine.jupiter.swap_result = SwapResult("unknown", "SIG")
    assert not await engine._close_position(MINT, "stop_loss")
    assert engine.saved[-1]["pending"]["signature"] == "SIG"
    assert not await engine._close_position(MINT, "stop_loss")
    assert len(engine.jupiter.swaps) == 1
    await engine._resolve_pending(MINT)
    assert position.metadata.get("pending")          # still undecided
    engine.rpc.status, engine.rpc.outcome = "confirmed", TxOutcome(5000, 2 * SOL, {MINT: -10 ** 10})
    await engine._resolve_pending(MINT)
    assert MINT not in engine.active_positions
    assert engine.sales[0][0][9] == pytest.approx(1.0)


async def test_expired_buy_is_dropped(engine):
    position = held(engine, simulated=False)
    position.amount_raw = 0
    position.metadata["pending"] = {"side": "buy", "signature": "SIG", "raw": SOL, "at": time.time() - 999,
                                    "reason": "", "fraction": 1.0}
    await engine._resolve_pending(MINT)
    assert not engine.active_positions and not engine.sales


async def test_live_buy_uses_tokens_received(engine):
    engine.dry_run = False
    engine.config._config_cache["jupiter_live_enabled"] = True

    class Gate:
        async def validate_trade(self, mint, usd, chain):
            assert usd == pytest.approx(100.0)
            return True, ""
    engine.risk_manager = Gate()
    engine.jupiter.swap_result = SwapResult("confirmed", "SIG", out_amount=9_000_000_000, fee_lamports=10_000,
                                            sol_delta_lamports=-(SOL + 2_049_280))
    assert await buy(engine)
    p = engine.active_positions[MINT]
    assert p.amount == 9000 and not p.is_simulated and p.fees_paid == pytest.approx(0.00204928)


async def test_live_without_risk_manager_or_when_it_fails_is_refused(engine):
    engine.dry_run = False
    engine.config._config_cache["jupiter_live_enabled"] = True
    assert not await buy(engine)

    class Broken:
        async def validate_trade(self, *a):
            raise RuntimeError
    engine.risk_manager = Broken()
    engine.token_cooldowns.clear()
    assert not await buy(engine) and not engine.jupiter.swaps


def test_time_exits_need_no_price_and_ignore_the_sign(engine):
    engine.config._config_cache["jupiter_auto_exit"] = 60
    p = held(engine)
    p.opened_at = utcnow() - timedelta(seconds=61)
    p.unrealized_pnl_pct = -1.0
    assert exit_signal(p, engine._cfg, None).reason == "jupiter_time_exit"
    q = held(engine, strategy=Strategy.PUMPFUN)
    q.opened_at = utcnow() - timedelta(hours=3)
    assert exit_signal(q, engine._cfg, None).reason == "max_hold_time"


def test_loss_block_ends_and_can_be_restored():
    r = RiskMetrics(max_consecutive_losses=3)
    for _ in range(3):
        r.record_result(-1)
    assert not r.can_trade
    r.loss_block_start -= timedelta(hours=3)
    assert r.can_trade and r.check_and_reset_loss_block() and r.consecutive_losses == 0
    r.restore_streak(3, utcnow())
    assert not r.can_trade
    r.clear_loss_block()
    r.restore_streak(3, utcnow() - timedelta(days=1))
    assert r.can_trade


async def test_health_never_shows_the_rpc_key(engine):
    engine.is_running = True
    assert "secret-key" not in str(await engine.get_health())


async def test_history_and_open_positions_need_momentum_over_time(engine, monkeypatch):
    """No buy on the first polls after a start, whatever the price does."""
    opened, clock, price = [], [10_000.0], [0.01]

    async def quote(mint):
        return price[0]

    async def nothing(*a, **k):
        return None

    async def opening(mint, *a, **k):
        opened.append(mint)
    engine.config._config_cache["jupiter_tokens"] = f"BONK:{MINT}"
    engine._validated_price, engine._open_position, engine.prices.refresh = quote, opening, nothing
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    for step in range(60):
        await engine._scan_jupiter(True)
        clock[0] += 15
        price[0] *= 1.0005
        if clock[0] - 10_000 < 700:
            assert not opened
    assert opened


# ---- robustness ------------------------------------------------------------

async def test_live_gate_refuses_real_entries(engine, monkeypatch):
    engine.dry_run = False
    engine.config._config_cache["jupiter_live_enabled"] = True

    class Gate:
        async def validate_trade(self, *a):
            return True, ""
    engine.risk_manager = Gate()
    monkeypatch.setattr(mod, "entries_allowed", gate(False))
    assert not await buy(engine)
    assert not engine.active_positions and not engine.jupiter.swaps


async def test_no_entry_while_open_positions_are_unknown(engine):
    engine._unrestored = True
    assert "restored" in engine._entry_block()
    engine._unrestored = False
    assert engine._entry_block() is None


async def test_failed_sale_that_cannot_be_read_does_not_block_the_next_exit(engine):
    position = held(engine, simulated=False)
    engine.dry_run = False
    position.metadata["pending"] = {"side": "sell", "signature": "SIG", "raw": 10 ** 10, "at": time.time(),
                                    "reason": "stop_loss", "fraction": 1.0}
    engine.rpc.status, engine.rpc.outcome = "failed", None
    await engine._resolve_pending(MINT)
    assert MINT in engine.active_positions and "pending" not in position.metadata


async def test_partial_sale_resolved_later_is_marked_as_taken(engine):
    position = held(engine, simulated=False)
    engine.dry_run = False
    engine.jupiter.swap_result = SwapResult("unknown", "SIG")
    await engine._execute_signal(MINT, mod.ExitSignal("tier", 0.2, "tier_1"))
    engine.rpc.status, engine.rpc.outcome = "confirmed", TxOutcome(5000, SOL, {MINT: -2 * 10 ** 9})
    await engine._resolve_pending(MINT)
    assert "tier_1" in position.metadata["trailing"]["partials_done"] and MINT in engine.active_positions


async def test_one_broken_position_does_not_stop_the_others(engine, monkeypatch):
    first = held(engine)
    engine.active_positions["other"] = first
    checked = []

    async def check(mint, position):
        checked.append(mint)
        if mint == MINT:
            raise KeyError("bad metadata")
    monkeypatch.setattr(engine, "_check_position", check)
    await engine._monitor_positions()
    assert checked == [MINT, "other"]
