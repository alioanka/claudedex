"""capital_guard, allocation guard and live gate against a real schema."""
import asyncio
import os
import re
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import asyncpg
import pytest

from core import dry_run, live_gate
from core.allocation_guard import AllocationGuard, get_all_committed
from modules.capital_guard.core.guard_engine import CapitalGuard
from modules.capital_guard.core.sources import CLOSED, OPEN

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ("002_add_config_tables", "006_add_futures_trades_table", "008_add_solana_trades_table",
          "009_add_arbitrage_copytrading_tables", "010_add_sniper_ai_tables",
          "013_add_solana_positions_table", "018_orchestrator_recommendations", "034_solana_trades_timestamptz",
          "038_solana_positions_entry_usd", "046_allocation_guard", "101_polymarket_module",
          "132_stat_arb_module", "155_capital_guard", "155_capital_guard")
NOW = datetime.now(timezone.utc)


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dry_run, "_REPO_LOGS", tmp_path / "repo_logs")
    live_gate._cache = None


@pytest.fixture
async def pool(monkeypatch):
    creds = dict(host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "5432")),
                 user=os.getenv("DB_USER", "bot_user"), password=os.getenv("DB_PASSWORD", ""))
    name = f"t_{uuid.uuid4().hex[:12]}"
    try:
        admin = await asyncpg.connect(**creds, database="postgres", timeout=3)
        await admin.execute(f'CREATE DATABASE "{name}"')
    except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as e:
        pytest.skip(f"no usable Postgres: {e}")
    try:
        async with asyncpg.create_pool(**creds, database=name, min_size=1, max_size=4) as p:
            await p.execute("CREATE TABLE users (id serial PRIMARY KEY)")
            for migration in SCHEMA:
                await p.execute((ROOT / "migrations" / f"{migration}.sql").read_text())
            await p.execute("ALTER TABLE polymarket_trades ADD COLUMN IF NOT EXISTS "
                            "realized_pnl_usd float8, ADD COLUMN IF NOT EXISTS settled_at timestamptz")
            await p.execute("UPDATE config_settings SET value = '2000-01-01' "
                            "WHERE key LIKE 'evidence_since_%'")
            monkeypatch.setenv("DB_NAME", name)
            yield p
    finally:
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


class Said(list):
    async def __call__(self, title, *lines):
        self.append(title)


async def ai_trade(pool, pnl, closed_at=None, simulated=False, usd=50, meta="{}"):
    """An open trade when closed_at is None."""
    naive = closed_at and closed_at.astimezone(timezone.utc).replace(tzinfo=None)
    await pool.execute(
        "INSERT INTO ai_trades (trade_id, token_symbol, chain, side, entry_price, amount, "
        "entry_usd, profit_loss, status, is_simulated, entry_timestamp, exit_timestamp, metadata) "
        "VALUES ($1, 'BTC', 'bybit', 'buy', 1, 1, $2, $3, $4, $5, now(), $6, $7::jsonb)",
        uuid.uuid4().hex, usd, pnl, "closed" if closed_at else "open", simulated, naive, meta)


async def set_config(pool, config_type, key, value):
    await pool.execute("UPDATE config_settings SET value = $3 WHERE config_type = $1 AND key = $2",
                       config_type, key, value)


async def test_every_source_query_fits_the_schema(pool):
    # The dex table is created by its own process: absent here, then present.
    said = Said()
    guard = CapitalGuard(pool, said)
    await guard.tick(NOW)
    assert guard.readings["unreadable"] == {} and guard.healthy_at == NOW
    ddl = (ROOT / "migrations/154_core_tables.sql").read_text()
    await pool.execute(re.search(r"CREATE TABLE IF NOT EXISTS trades \(.*?\n\);", ddl, re.S)[0])
    await guard.tick(NOW)
    await guard.assess_all(NOW)
    assert guard.readings["unreadable"] == {}
    assert set(guard.verdicts) == set(CLOSED) and set(OPEN) <= set(CLOSED)
    assert set(guard.verdicts.values()) == {"INCONCLUSIVE"}


async def test_freeze_latches_until_the_next_day_and_survives_a_restart(pool):
    noon = NOW.replace(hour=12, minute=0, second=0, microsecond=0)
    said = Said()
    guard = CapitalGuard(pool, said)
    await ai_trade(pool, -500, noon - timedelta(hours=1), simulated=True)  # paper never counts
    await guard.tick(noon)
    assert live_gate.read_freeze() is None
    await ai_trade(pool, -21, noon - timedelta(hours=1))
    await guard.tick(noon)
    assert "daily loss $21.00" in live_gate.read_freeze()["reason"]
    assert said == ["LIVE ENTRIES FROZEN"]

    live_gate.clear_freeze()  # the logs directory was lost with the container
    guard = CapitalGuard(pool, said)
    await guard.tick(noon + timedelta(hours=1))
    assert live_gate.read_freeze() is not None

    await guard.tick(noon + timedelta(hours=11, minutes=59))
    assert live_gate.read_freeze() is not None
    await guard.tick(noon + timedelta(hours=12))
    assert live_gate.read_freeze() is None and said[-1] == "LIVE entries are allowed again"
    kinds = [r["kind"] for r in await pool.fetch("SELECT kind FROM capital_guard_events ORDER BY id")]
    assert kinds == ["frozen", "released"]


async def test_operator_release_sticks_until_new_losses(pool):
    guard = CapitalGuard(pool, Said())
    for _ in range(3):
        await ai_trade(pool, -7, NOW - timedelta(seconds=30))
    await guard.tick(NOW)
    assert live_gate.read_freeze()
    live_gate.clear_freeze()
    later = NOW + timedelta(seconds=30)
    await guard.tick(later)
    await guard.tick(later + timedelta(seconds=30))
    assert live_gate.read_freeze() is None
    await ai_trade(pool, -45, later + timedelta(seconds=40))
    await guard.tick(later + timedelta(seconds=60))
    assert live_gate.read_freeze()


async def test_the_operators_own_freeze_is_never_released_by_the_guard(pool):
    noon = NOW.replace(hour=12, minute=0, second=0, microsecond=0)
    guard = CapitalGuard(pool, Said())
    flag = dry_run.flag_paths(live_gate.FREEZE_FLAG)[0]
    flag.parent.mkdir(exist_ok=True)
    flag.touch()
    await ai_trade(pool, -21, noon - timedelta(hours=1))
    await guard.tick(noon)
    assert guard.freeze
    await guard.tick(noon + timedelta(hours=12))
    assert guard.freeze is None and live_gate.read_freeze() == {"reason": "set by hand"}


async def test_open_losses_and_missing_marks(pool):
    said = Said()
    guard = CapitalGuard(pool, said)
    mark = '{"monitor_updated_at": "%s"}' % NOW.replace(tzinfo=None).isoformat()
    await ai_trade(pool, -9, meta=mark)
    await ai_trade(pool, 5, meta=mark)
    await guard.tick(NOW)
    assert guard.readings["open_loss_usd"] == 9 and guard.readings["unmarked_positions"] == {}
    await pool.execute("INSERT INTO solana_positions (position_id, token_mint, is_simulated, "
                       "opened_at, metadata) VALUES ('p', 'm', FALSE, now(), '{}')")
    await guard.tick(NOW)
    assert guard.readings["unmarked_positions"] == {"solana": 1}
    assert said == ["Real positions without a current valuation"]
    await pool.execute("UPDATE solana_positions SET metadata = jsonb_build_object("
                       "'unrealized_usd', -12.5, 'marked_at', extract(epoch from now()))")
    await guard.tick(NOW)
    assert guard.readings["unmarked_positions"] == {}
    assert guard.readings["open_loss_usd"] == 21.5 and live_gate.read_freeze()


async def test_blind_guard_alerts_and_the_gate_closes(pool):
    said = Said()
    guard = CapitalGuard(pool, said)
    await guard.tick(NOW)
    await guard.assess_all(NOW)
    await set_config(pool, "live_gate_config", "allow_unproven_ai", "true")
    assert (await live_gate.entries_allowed("ai", live=True))[0]
    assert not (await live_gate.entries_allowed("futures", live=True))[0]

    await pool.execute("ALTER TABLE futures_trades RENAME COLUMN net_pnl TO gone")
    later = NOW + timedelta(minutes=16)
    await guard.tick(later)
    assert "futures" in guard.readings["unreadable"] and guard.healthy_at == NOW
    assert said == ["CAPITAL GUARD IS BLIND"]
    assert not live_gate.decide("ai", await live_gate._read_snapshot(), later)[0]


async def test_negative_verdict_blocks_even_an_accepted_module(pool):
    said = Said()
    for i in range(60):
        await ai_trade(pool, -1 + 1.5 * (i % 4 == 0), NOW - timedelta(days=30 - i / 3),
                       simulated=True)
        await ai_trade(pool, 99, NOW - timedelta(days=5), simulated=True,
                       meta='{"excluded": true}')
    guard = CapitalGuard(pool, said)
    await guard.tick(NOW)
    await guard.assess_all(NOW)
    assert guard.verdicts["ai"] == "NEGATIVE" and "NEGATIVE" in said[0]
    await set_config(pool, "live_gate_config", "allow_unproven_ai", "true")
    ok, reason = await live_gate.entries_allowed("ai", live=True)
    assert not ok and "loses money" in reason


# ---- allocation guard -------------------------------------------------------

async def test_paper_positions_do_not_use_up_live_budget(pool):
    guard = AllocationGuard(pool, dry_run=False, module="ai")
    await ai_trade(pool, 0, simulated=True, usd=5000)
    assert await guard.check("ai", 60) == (True, "ok")
    await ai_trade(pool, 0, usd=60)
    ok, reason = await guard.check("ai", 60)  # budget_usd_ai is 100
    assert not ok and "ai budget" in reason
    async with pool.acquire() as conn:
        assert (await get_all_committed(conn))["ai"] == 5060


async def test_orchestrator_can_only_lower_a_budget_and_zero_means_stop(pool):
    guard = AllocationGuard(pool, dry_run=False, module="ai")

    async def advise(budget, approved=None):
        await pool.execute(
            "INSERT INTO orchestrator_recommendations (module, recommended, confidence, reason, "
            "budget_usd, approved, created_at) VALUES ('ai', 'hold', 0.5, '', $1, $2, clock_timestamp())",
            budget, approved)
    await advise(5000)
    assert not (await guard.check("ai", 150))[0]
    await advise(0)
    assert not (await guard.check("ai", 1))[0]
    await pool.execute("DELETE FROM orchestrator_recommendations")
    await advise(0, approved=False)  # rejected advice has no effect
    assert (await guard.check("ai", 50))[0]


async def test_live_allocation_check_fails_closed(pool):
    guard = AllocationGuard(pool, dry_run=False)
    assert not (await guard.check("ai", float("nan")))[0]
    await pool.execute("ALTER TABLE sniper_trades RENAME COLUMN entry_usd TO gone")
    ok, reason = await guard.check("ai", 1)
    assert not ok and "unreadable" in reason
    assert (await AllocationGuard(pool, dry_run=True).check("ai", 1))[0]


async def test_a_typo_does_not_switch_the_allocation_guard_off(pool):
    await set_config(pool, "allocation_guard_config", "enabled", "ture")
    assert not (await AllocationGuard(pool, dry_run=False).check("ai", 1))[0]
