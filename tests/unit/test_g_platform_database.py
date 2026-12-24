"""DatabaseManager and MigrationManager against a real, empty Postgres."""
import asyncio
import os
import uuid
from datetime import datetime, timedelta, timezone

import asyncpg
import pytest

from core.db_maintenance import RETENTION, run_retention
from data.migration_manager import DEFAULT_DIR, MigrationError, MigrationManager
from data.storage.database import DatabaseManager

pytestmark = pytest.mark.requires_db


@pytest.fixture
async def dsn():
    creds = dict(host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "5432")),
                 user=os.getenv("DB_USER", "bot_user"), password=os.getenv("DB_PASSWORD", ""))
    name = f"t_{uuid.uuid4().hex[:12]}"
    try:
        admin = await asyncpg.connect(**creds, database="postgres", timeout=3)
        await admin.execute(f'CREATE DATABASE "{name}"')
    except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as e:
        pytest.skip(f"no usable Postgres: {e}")
    yield {**creds, "database": name}
    await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
    await admin.close()


@pytest.fixture
async def pool(dsn):
    async with asyncpg.create_pool(**dsn, min_size=1, max_size=5) as p:
        yield p


def _write(path, name, sql):
    (path / name).write_text(sql)


async def test_a_migration_in_either_ledger_is_not_run_again(pool, tmp_path):
    _write(tmp_path, "001_a.sql", "CREATE TABLE a (v int); INSERT INTO a VALUES (1);")
    _write(tmp_path, "002_b.sql", "INSERT INTO a VALUES (2);")
    mgr = MigrationManager(pool, tmp_path)
    assert await mgr.run_migrations() == 2
    await pool.execute("DELETE FROM migrations WHERE version='001_a'")
    await pool.execute("DELETE FROM schema_migrations WHERE migration_name='002_b.sql'")
    assert await mgr.run_migrations() == 0
    assert await pool.fetchval("SELECT count(*) FROM a") == 2


async def test_concurrent_runners_apply_each_migration_once(pool, tmp_path):
    _write(tmp_path, "001_a.sql", "CREATE TABLE a (v int);")
    _write(tmp_path, "002_b.sql", "SELECT pg_sleep(0.2); INSERT INTO a VALUES (1);")
    done = await asyncio.gather(*(MigrationManager(pool, tmp_path).run_migrations() for _ in range(3)))
    assert sorted(done) == [0, 0, 2]
    assert await pool.fetchval("SELECT count(*) FROM a") == 1


async def test_a_failure_stops_the_run_and_can_be_retried(pool, tmp_path):
    _write(tmp_path, "001_bad.sql", "CREATE TABLE a (v int); SELECT nope;")
    _write(tmp_path, "002_later.sql", "CREATE TABLE b (v int);")
    mgr = MigrationManager(pool, tmp_path)
    with pytest.raises(MigrationError, match="001_bad.sql"):
        await mgr.run_migrations()
    assert await pool.fetchval("SELECT to_regclass('b')") is None
    _write(tmp_path, "001_bad.sql", "CREATE TABLE a (v int);")
    assert await mgr.run_migrations() == 2


@pytest.fixture
async def db(dsn, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    # Only the core tables; the whole schema has its own test below.
    async def core_tables(self):
        await self.pool.execute((DEFAULT_DIR / "154_core_tables.sql").read_text())
    monkeypatch.setattr(MigrationManager, "run_migrations", core_tables)
    d = DatabaseManager({"DB_HOST": dsn["host"], "DB_PORT": dsn["port"], "DB_USER": dsn["user"],
                         "DB_PASSWORD": dsn["password"], "DB_NAME": dsn["database"]})
    await d.connect()  # plain Postgres: must not require TimescaleDB
    yield d
    await d.disconnect()


async def test_candles_work_without_timescaledb(db):
    t0 = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    for minute, price in ((0, 10), (10, 30), (20, 5), (50, 20)):
        await db.save_market_data({"time": t0 + timedelta(minutes=minute), "token_address": "T",
                                   "chain": "bsc", "price": price})
    (candle,) = await db.get_historical_data("T", "1h")
    assert [float(candle[k]) for k in ("open", "high", "low", "close")] == [10, 30, 5, 20]


async def test_position_lookup_and_column_injection(db):
    await db.save_position({"position_id": "p1", "token_address": "T", "chain": "bsc", "entry_price": 1,
                            "amount": 1, "usd_value": 1, "opened_at": datetime.now(timezone.utc)})
    assert await db.find_position_by_token("T") is not None
    with pytest.raises(ValueError):
        await db.update_position("p1", {"status = 'closed', metadata": "x"})
    assert await db.update_position("p1", {"status": "closed"})


async def test_summary_leaves_out_excluded_trades(db):
    base = dict(token_address="T", chain="bsc", side="buy", entry_price=1, amount=1, usd_value=1,
                strategy="s", entry_timestamp=datetime.now(timezone.utc), status="closed")
    await db.save_trade({**base, "trade_id": "a", "profit_loss": 5})
    await db.save_trade({**base, "trade_id": "b", "profit_loss": 9999, "metadata": {"excluded": True}})
    assert (await db.get_performance_summary())["total_pnl"] == 5


async def test_retention_deletes_only_expired_telemetry(db):
    now = datetime.now(timezone.utc)
    for age in (1, RETENTION["market_data"][1] + 1):
        await db.save_market_data({"time": now - timedelta(days=age), "token_address": "T",
                                   "chain": "bsc", "price": 1})
    async with db.acquire() as conn:
        assert await run_retention(conn) == {"market_data": 1}
        assert await conn.fetchval("SELECT count(*) FROM market_data") == 1


async def test_an_empty_database_gets_the_whole_schema(pool):
    assert await MigrationManager(pool).run_migrations() > 100
    assert await MigrationManager(pool).run_migrations() == 0
    for table in ("trades", "positions", "config_settings", "users", "secure_credentials"):
        assert await pool.fetchval("SELECT to_regclass($1)", table), table
