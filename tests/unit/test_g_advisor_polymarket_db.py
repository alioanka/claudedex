"""Polymarket ledger queries against the migrated tables, in a rolled-back transaction."""
import json

import pytest

from modules.polymarket.main_polymarket import PolymarketEngine
from tests.unit import test_g_intel_db as db

pytestmark = pytest.mark.requires_db


@pytest.fixture
def conn_tables(monkeypatch):
    monkeypatch.setattr(db, "TABLES", ["polymarket_trades", "polymarket_signals",
                                       "polymarket_signal_outcomes", "polymarket_price_snapshots"])


conn = db.conn


@pytest.fixture
async def engine(conn_tables, conn):
    if not await conn.fetchval("SELECT count(*) FROM information_schema.columns WHERE table_schema = 'public' "
                               "AND table_name = 'polymarket_trades' AND column_name = 'settled_at'"):
        pytest.skip("migration 163 is not applied")
    return PolymarketEngine(db.OneConnPool(conn), {}, True)


def market(mid, yes, closed=False):
    return {"market_id": mid, "yes_price": yes, "best_bid": yes, "best_ask": yes,
            "closed": closed, "closed_at": None}


async def test_a_day_of_open_signals_does_not_starve_the_newer_marks(engine, conn):
    await conn.execute(
        "INSERT INTO polymarket_signals (signal_type, market_id, direction, yes_price, details, created_at) "
        "SELECT 'momentum', 'old', 'YES', 0.5, '{}', NOW() - INTERVAL '10 hours' FROM generate_series(1, 300)")
    new = await conn.fetchval(
        "INSERT INTO polymarket_signals (signal_type, market_id, direction, yes_price, details, created_at) "
        "VALUES ('momentum', '7', 'YES', 0.5, '{}', NOW() - INTERVAL '65 minutes') RETURNING id")
    asked = []

    async def by_id(ids):
        asked.extend(ids)
        return {}
    engine.gamma.fetch_markets_by_id = by_id
    await engine._mark_outcomes({"7": market("7", 0.6)})
    assert await conn.fetchval(
        "SELECT fwd_return_1h FROM polymarket_signal_outcomes WHERE signal_id = $1", new) == 10.0
    assert asked == []  # marks that can no longer be made are not looked up every cycle


async def test_partly_sold_leg_settles_on_what_is_still_held(engine, conn, monkeypatch):
    # 100 YES bought at 0.48; 60 sold back at 0.40; the market resolves YES.
    leg = {"market_id": "1", "outcome": "YES", "shares": 100, "price": 0.48, "fee_usd": 0}
    insert = ("INSERT INTO polymarket_trades (market_id, strategy, side, outcome, price, size_usd, status, "
              "order_id, is_simulated, details) VALUES ('1', 'risk_free_arb', $1, 'YES', $2, $3, $4, $5, FALSE, $6)")
    await conn.execute(insert, "BUY", 0.48, 48.0, "live_leg2_failed", "o1", json.dumps({"legs": [leg]}))
    await conn.execute(insert, "SELL", 0.40, 28.8, "live_unwound", "o2", json.dumps(
        {"legs": [], "unwind_of": "o1", "unwind": {"filled_shares": 60}}))
    engine.executor.live_exposure = {"1": 19.2 + 5.0}  # 5.0 belongs to another trade

    async def by_id(ids):
        return {"1": {}}
    engine.gamma.fetch_markets_by_id = by_id
    monkeypatch.setattr("modules.polymarket.main_polymarket.final_yes_price", lambda m: 1.0)
    await engine._settle_trades()
    pnl = await conn.fetchval("SELECT realized_pnl_usd FROM polymarket_trades WHERE order_id = 'o1'")
    assert pnl == pytest.approx(60 * 0.40 + 40 * 1.0 - 48.0)
    assert engine.executor.live_exposure["1"] == pytest.approx(5.0)
    assert await conn.fetchval("SELECT count(*) FROM polymarket_trades WHERE settled_at IS NULL") == 0
