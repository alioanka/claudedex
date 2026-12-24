"""Advisory modules against real SQL, in throwaway copies of the migrated tables."""
import asyncio
import json
import math
import os
import uuid
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from modules.backtest_replay.core.trade_loader import load_trades
from modules.clmm_lp.engine import ClmmLpEngine
from modules.execution_quality.core import tca_engine
from modules.meta_controller.core import meta_engine
from modules.options_vol.executor import OptionsVolExecutor
from modules.options_vol.exposure_reader import get_fleet_net_delta_usd
from modules.orchestrator_ai.core import circuit_breaker, orchestrator_engine
from modules.param_tuner.core import bandit, tuner_engine
from modules.portfolio_allocator.core import rebalance_engine
from modules.regime_allocator.core import regime_engine
from modules.sentinel.core import sentinel_engine
from modules.treasury.core.treasury_engine import collect_ledger

pytestmark = pytest.mark.requires_db

TABLES = (
    "trades sniper_trades copytrading_trades futures_trades solana_trades ai_trades arbitrage_trades "
    "futures_positions solana_positions circuit_breaker_events portfolio_allocations "
    "orchestrator_recommendations config_settings config_history meta_decisions meta_calibration "
    "sentinel_anomalies param_proposals param_bandit_state tca_trade_costs tca_scorecards "
    "clmm_shadow_positions options_vol_suggestions regime_snapshots regime_allocation_proposals"
).split()


class OneConnPool:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        return self

    async def __aenter__(self):
        return self.conn

    async def __aexit__(self, *exc):
        return False


@pytest.fixture
async def conn(tmp_path, monkeypatch):
    """Empty copies of the tables in their own schema; nothing is ever committed."""
    try:
        c = await asyncpg.connect(
            host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "5432")),
            user=os.getenv("DB_USER", "bot_user"), password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "tradingbot"), timeout=3)
    except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as e:
        pytest.skip(f"no usable Postgres: {e}")
    tx = c.transaction()
    await tx.start()
    schema = f"t_{uuid.uuid4().hex[:12]}"
    try:
        await c.execute(f'CREATE SCHEMA "{schema}"')
        for t in TABLES:
            await c.execute(f'CREATE TABLE "{schema}".{t} (LIKE public.{t} INCLUDING ALL)')
        await c.execute(f'SET LOCAL search_path = "{schema}"')
        await c.execute("SET LOCAL timezone = 'UTC'")
    except asyncpg.UndefinedTableError as e:
        await c.close()
        pytest.skip(f"database is not migrated: {e}")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs").mkdir()
    for key in list(os.environ):
        if key.endswith("DRY_RUN"):
            monkeypatch.delenv(key)
    yield c
    await tx.rollback()
    await c.close()


def ago(**kw):
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(**kw)


async def sniper(c, pnl, *, simulated=True, closed=None, opened=None, status="closed", meta=None, **extra):
    closed = closed or ago(hours=1)
    row = dict(trade_id=uuid.uuid4().hex, token_address="mint", chain="solana", side="buy",
               entry_usd=100, profit_loss=pnl, status=status, is_simulated=simulated,
               entry_timestamp=opened or closed - timedelta(minutes=5),
               exit_timestamp=closed if status != "open" else None,
               metadata=json.dumps(meta or {}), **extra)
    await c.execute(f"INSERT INTO sniper_trades ({', '.join(row)}) VALUES "
                    f"({', '.join(f'${i + 1}' for i in range(len(row)))})", *row.values())


async def setting(c, config_type, key, value):
    await c.execute("INSERT INTO config_settings (config_type, key, value, value_type) "
                    "VALUES ($1, $2, $3, 'string')", config_type, key, str(value))


# ---- circuit breaker ----------------------------------------------------

async def test_breaker_pauses_a_losing_live_module_and_leaves_it_live(conn, tmp_path):
    await setting(conn, "sniper_config", "dry_run", "false")
    await sniper(conn, -30, simulated=False)
    await sniper(conn, -30, simulated=False, opened=ago(days=3))  # opened long ago, lost today
    await sniper(conn, +500, simulated=True)                      # paper profit must not hide it
    pool = OneConnPool(conn)
    result = {r["module"]: r for r in await circuit_breaker.check_all_modules(pool)}["sniper"]
    assert result["tripped"] and result["pct_loss"] == -6.0  # -60 of the 1000 default
    assert (tmp_path / "logs/.pause_sniper").read_text().startswith("circuit_breaker")
    assert await conn.fetchval("SELECT value FROM config_settings WHERE key = 'dry_run'") == "false"

    # The operator resumes: the same losses do not trip it again.
    (tmp_path / "logs/.pause_sniper").unlink()
    await conn.execute("UPDATE circuit_breaker_events SET tripped_at = NOW()")
    assert (await orchestrator_engine.run_breaker(pool)) == {"breaker_trips": 0, "breaker_errors": []}


async def test_breaker_keeps_the_operators_pause_and_ignores_paper(conn, tmp_path):
    flag = tmp_path / "logs/.pause_sniper"
    await sniper(conn, -500, simulated=True)
    assert (await orchestrator_engine.run_breaker(OneConnPool(conn)))["breaker_trips"] == 0
    assert not flag.exists()
    flag.write_text("operator")
    assert circuit_breaker.pause_module("sniper") and flag.read_text() == "operator"


# ---- orchestrator, allocator, meta ---------------------------------------

async def test_orchestrator_counts_realised_trades_only(conn):
    await sniper(conn, 5)
    await sniper(conn, -2)
    await sniper(conn, -1, status="failed")                   # gas burnt
    await sniper(conn, 9999, meta={"excluded": True})         # known fake
    await sniper(conn, None, status="open")
    schema = orchestrator_engine._MODULE_QUERIES["sniper"]
    got = await orchestrator_engine._collect_module_inputs(conn, "sniper", schema, 24, None)
    assert (got.closed_trades, got.winning_trades, got.total_pnl_usd) == (3, 1, 2.0)
    assert got.daily_paper_pnls == [2.0] and got.live_trades == 0


async def test_orchestrator_tick_on_empty_tables(conn):
    summary = await orchestrator_engine.run_tick(OneConnPool(conn))
    assert not summary["errors"]
    verdicts = {r["recommended"] for r in
                await conn.fetch("SELECT recommended FROM orchestrator_recommendations")}
    assert verdicts == {"hold"}


async def test_allocator_reads_trades_and_never_fills_the_book(conn, monkeypatch):
    for flag in rebalance_engine._ENABLED_ENV.values():
        monkeypatch.setenv(flag, "true")
    midday = datetime.now(timezone.utc).replace(tzinfo=None, hour=0, minute=1, second=0)
    for i in range(1, 21):
        await sniper(conn, 3.0 + i % 3, closed=midday - timedelta(days=i))
    for i in range(1, 21):
        when = midday - timedelta(days=i)
        await conn.execute(
            "INSERT INTO futures_trades (symbol, side, entry_price, exit_price, size, notional_value, "
            "pnl, pnl_pct, net_pnl, entry_time, exit_time, is_simulated) "
            "VALUES ('BTCUSDT', 'long', 1, 1, 1, 1, 0, 0, $1, $2, $2, TRUE)", -1.0 - i % 2, when)
    summary = await rebalance_engine.run_tick(OneConnPool(conn), 720, 1000.0)
    assert not summary["errors"]
    pct = {r["module"]: float(r["pct_of_book"]) for r in
           await conn.fetch("SELECT module, pct_of_book FROM portfolio_allocations")}
    assert pct["sniper"] == 40.0      # proven, at the ceiling
    assert pct["futures"] == 0.0      # proven loser
    assert pct["dex"] == 5.0          # no evidence: trial size
    assert summary["reserve_pct"] == 100 - sum(pct.values()) >= 10


async def test_meta_autopilot_only_lifts_its_own_pause(conn, tmp_path):
    flag = tmp_path / "logs/.pause_sniper"
    flag.write_text("circuit_breaker 2026")
    assert not meta_engine._actuate("sniper", meta_engine.DECISION_ACTIVATE) and flag.exists()
    flag.unlink()
    assert meta_engine._actuate("sniper", meta_engine.DECISION_PAUSE)
    assert meta_engine._actuate("sniper", meta_engine.DECISION_ACTIVATE) and not flag.exists()


async def test_meta_tick_separates_paper_from_live(conn):
    await sniper(conn, 4)
    await sniper(conn, -7, simulated=False)
    perf = await meta_engine.collect_module_perf(conn, "sniper", 24)
    assert (perf.dry.total_pnl_usd, perf.live.total_pnl_usd) == (4.0, -7.0)
    assert (await meta_engine.run_tick(OneConnPool(conn), {}))["scored"] == 7
    assert await conn.fetchval("SELECT COUNT(*) FROM meta_decisions") == 7


# ---- sentinel ------------------------------------------------------------

async def test_sentinel_reports_an_incident_once_and_can_be_acknowledged(conn):
    a = sentinel_engine.Anomaly(detector="loss_velocity", subject="sniper", severity="critical",
                                value=-80.0, threshold=-50.0, message="m", details={}, module_scoped=True)
    assert await sentinel_engine._persist_anomaly(conn, a, 60)
    assert not await sentinel_engine._persist_anomaly(conn, a, 60)
    [row] = await sentinel_engine.list_open_anomalies(conn)
    assert row["fire_count"] == 2
    assert await sentinel_engine.acknowledge_anomaly(conn, row["id"], "alice")
    assert not await sentinel_engine.acknowledge_anomaly(conn, row["id"], "bob")
    assert not await sentinel_engine.acknowledge_anomaly(conn, -1, "bob")
    [row] = await sentinel_engine.list_open_anomalies(conn)
    assert row["acknowledged_by"] == "alice"


async def test_sentinel_loss_window_uses_exit_time(conn):
    await sniper(conn, -80, opened=ago(hours=30), closed=ago(minutes=5))
    await sniper(conn, -500, closed=ago(hours=5))
    assert await sentinel_engine._window_pnl(conn, "sniper", 60) == (-80.0, 1)
    assert await sentinel_engine._window_pnl(conn, "futures", 60) is None


# ---- param tuner ----------------------------------------------------------

async def test_auto_apply_updates_the_value_and_its_history(conn):
    await setting(conn, "sniper_config", "x", "1")
    entry = {"config_type": "sniper_config", "key": "x", "module": "sniper", "min": 0.5, "max": 2.0,
             "value_type": "float"}
    p = bandit.Proposal(current_value=1.0, proposed_value=1.5, kind=tuner_engine.KIND_EXPLOIT,
                        reason="r", current_mean=0.4, proposed_mean=0.6, proposed_pulls=9, ucb_score=1.0)
    pid = await tuner_engine._persist_proposal(conn, entry, p)
    assert not await tuner_engine.try_auto_apply(conn, entry, p, pid, {})  # off by default
    assert await tuner_engine.try_auto_apply(conn, entry, p, pid, {"auto_apply_enabled": True})
    assert await conn.fetchval("SELECT value FROM config_settings WHERE key = 'x'") == "1.5"
    row = await conn.fetchrow("SELECT * FROM config_history")
    assert (row["old_value"], row["new_value"], row["changed_by_username"]) == ("1", "1.5", "param_tuner")


# ---- execution quality, replay, treasury ----------------------------------

async def test_tca_live_costs_are_not_averaged_with_paper(conn):
    await sniper(conn, 10, simulated=False, native_price_at_entry=100, native_price_at_exit=200,
                 meta={"entry_fees_sol": 0.01, "exit_fee_sol": 0.02})
    await sniper(conn, 10, simulated=True)
    summary = await tca_engine.run_tick(OneConnPool(conn), {})
    assert summary["modules"]["sniper"]["track"] == "live"
    row = await conn.fetchrow("SELECT * FROM tca_trade_costs WHERE NOT is_simulated")
    assert float(row["fee_bps"]) == pytest.approx((0.01 * 100 + 0.02 * 200) / 100 * 10_000)
    assert float(row["gross_pnl_usd"]) == pytest.approx(15.0)  # net 10 + 5 of fees


async def test_replay_loads_by_exit_time_and_rejects_unknown_modules(conn):
    await sniper(conn, 3, opened=ago(days=2), closed=ago(hours=1))
    pool = OneConnPool(conn)
    now = datetime.now(timezone.utc)
    got = await load_trades(pool, now - timedelta(hours=2), now)
    assert [t.pnl_usd for t in got["sniper"]] == [3.0] and set(got) == set(orchestrator_engine._MODULE_QUERIES)
    with pytest.raises(ValueError):
        await load_trades(pool, now, now, ["sniper; DROP TABLE trades"])


async def test_treasury_ledger_counts_live_positions_only(conn):
    await sniper(conn, None, status="open", simulated=False)
    await sniper(conn, None, status="open", simulated=True)
    ledger = await collect_ledger(conn, "solana")
    assert (ledger["open_positions"], ledger["exposure_usd"]) == (1, 100.0)


# ---- options hedge exposure, CLMM scorecard, regime -----------------------

async def test_live_hedge_looks_at_live_positions_and_standing_hedges(conn):
    for symbol, side, simulated in (("A", "long", True), ("B", "short", False)):
        await conn.execute(
            "INSERT INTO futures_positions (symbol, side, entry_price, size, notional_value, is_simulated) "
            "VALUES ($1, $2, 1, 1, 1000, $3)", symbol, side, simulated)
    await sniper(conn, None, status="open", simulated=False)
    pool = OneConnPool(conn)
    assert (await get_fleet_net_delta_usd(pool))["net_delta_usd"] == 100.0
    assert (await get_fleet_net_delta_usd(pool, live_only=True))["net_delta_usd"] == -900.0
    assert await get_fleet_net_delta_usd(OneConnPool(None)) is None  # unreadable is not zero

    for simulated, days in ((False, 7), (True, 7), (False, -1)):
        await conn.execute(
            "INSERT INTO options_vol_suggestions (suggestion_type, currency, side, option_type, contracts, "
            "delta, index_price, status, is_simulated, expiry) VALUES ('protective_put', 'BTC', 'BUY', "
            "'put', 0.1, -0.25, 100000, $1, $2, NOW() + make_interval(days => $3))",
            "simulated" if simulated else "live_submitted", simulated, days)
    assert await OptionsVolExecutor(pool, {}).live_hedged_delta_usd() == pytest.approx(2500.0)


async def test_clmm_scorecard_compares_with_the_promise(conn):
    await conn.execute(
        "INSERT INTO clmm_shadow_positions (chain, pool_address, fee_rate_bps, entry_price, price_lower, "
        "price_upper, size_usd, amount0, amount1, liquidity, status, net_usd, expected_net_apr, "
        "created_at, closed_at) VALUES ('e', 'p', 5, 1, 0.9, 1.1, 100, 1, 1, 1, 'closed', -2, 0.365, "
        "NOW() - INTERVAL '10 days', NOW())")
    engine = ClmmLpEngine(OneConnPool(conn), {}, None, True)
    await engine._update_scorecard()
    card = engine.stats["scorecard"]
    assert (card["closed"], card["realised_net_usd"], card["expected_net_usd"]) == (1, -2.0, 1.0)
    assert card["verdict"] == "too few closed positions to judge"


async def test_regime_tick_replaces_the_pending_batch(conn, monkeypatch):
    async def closes(interval, limit):
        path = [100 * math.exp(0.01 * math.sin(i)) for i in range(limit)]
        return {"BTC": path, "ETH": path, "BTC_source": "t", "ETH_source": "t"}
    monkeypatch.setattr(regime_engine, "fetch_closes", closes)
    pool = OneConnPool(conn)
    cfg = await regime_engine.load_regime_config(conn)
    first, second = await regime_engine.run_tick(pool, cfg), await regime_engine.run_tick(pool, cfg)
    assert first["proposals_written"] == second["proposals_written"] > 0
    assert await conn.fetchval("SELECT COUNT(*) FROM regime_allocation_proposals "
                               "WHERE superseded_at IS NULL") == second["proposals_written"]
