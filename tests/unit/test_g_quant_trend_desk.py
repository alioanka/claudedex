"""Trend desk: the running engine reproduces the backtest and never loses its book."""
import copy
import os
import re
import uuid
from pathlib import Path

import asyncpg
import numpy as np
import pytest

from modules.trend_desk.core import data
from modules.trend_desk.core.engine import TrendDeskEngine, apply_fill, reduce_only
from modules.trend_desk.core.settings import NUMBERS, parse
from modules.trend_desk.core.store import SKIP_REASON, FillRow, Position, State, Store
from modules.trend_desk.core.strategy import Params
from research import backtest
from tests.unit.test_g_quant_research import make_panel

MIGRATION = Path(__file__).resolve().parents[2] / "migrations/166_trend_desk.sql"


class MemoryStore:
    def __init__(self, **settings):
        self.rows, self.saved, self.fills, self.fail = settings, None, [], False

    async def settings(self):
        return self.rows

    async def load(self):
        return copy.deepcopy(self.saved)

    async def save(self, st, now, fills=(), details=None):
        if self.fail:
            raise ConnectionError("db down")
        self.saved = copy.deepcopy(st)
        self.fills += fills


class PanelMarket:
    """Serves a backtest panel through the live data interface."""

    def __init__(self, panel):
        self.p, self.t, self.missing = panel, 0, set()
        self.epoch_ms = [int(ts.timestamp() * 1000) for ts in panel.index]

    async def prices(self, symbols):
        return {s: float(self.p.open[self.t, self.p.symbols.index(s)]) for s in symbols}

    def _rates(self, s, lo, hi):
        i = self.p.symbols.index(s)
        return [(ms, float(self.p.funding[k, i])) for k, ms in enumerate(self.epoch_ms)
                if lo < ms <= hi and self.p.funding[k, i]]

    async def settlements(self, symbols, after_ms, until_ms):
        return {s: self._rates(s, after_ms, until_ms) for s in symbols}

    async def history(self, symbols, today, days, funding_days):
        out = {}
        for s in set(symbols) - self.missing:
            i = self.p.symbols.index(s)
            # Last hourly close per day, plus the candle still forming.
            candles = {ms // 86_400_000 * 86_400_000: float(self.p.close[k, i])
                       for k, ms in enumerate(self.epoch_ms[:self.t + 1])}
            closes = data.daily_closes(list(candles.items()), today, days)
            if closes:
                out[s] = (closes, data.daily_funding(self._rates(s, 0, today * 86_400_000 - 1), today, funding_days))
        return out


def build(panel, **settings):
    store = MemoryStore(universe=",".join(panel.symbols), **settings)
    return TrendDeskEngine(store, PanelMarket(panel)), store


async def replay(engine, start, end, step=1, entries=lambda t: True):
    m = engine.market
    for m.t in range(start, end, step):
        await engine.step(m.epoch_ms[m.t] / 1000, entries(m.t))


async def test_engine_reproduces_the_backtest_to_the_cent():
    panel = make_panel(days=112)
    start = 100 * 24
    expected = backtest.run_strategy(panel, Params(), start=str(panel.index[start].date()))
    engine, store = build(panel)
    await replay(engine, start, len(panel.index), step=8)
    last = panel.index[engine.market.t]
    assert engine.state.equity == pytest.approx(expected.equity[last], rel=1e-9)
    assert len(store.fills) == expected.fills > 50


async def test_books_balance():
    panel = make_panel(days=108)
    engine, store = build(panel)
    await replay(engine, 100 * 24, len(panel.index), step=8)
    st = engine.state
    unrealized = sum(p.units * (p.last_price - p.avg_price) for p in st.positions.values())
    realized = sum(f.realized_pnl for f in store.fills)
    assert st.equity == pytest.approx(st.start_equity + realized + unrealized - st.fees - st.slippage + st.funding)
    assert st.fees > 0 and st.funding != 0


async def test_missing_data_postpones_the_decision_instead_of_liquidating():
    panel = make_panel(days=112)
    engine, store = build(panel)
    await replay(engine, 100 * 24, 100 * 24 + 1)
    held = {s: p.units for s, p in engine.state.positions.items() if p.units}
    victim = next(iter(held))
    engine.market.missing = set(panel.symbols)
    await replay(engine, 101 * 24, 101 * 24 + 1)
    assert {s: p.units for s, p in engine.state.positions.items() if p.units} == held
    assert engine.stats["waiting_for"] and engine.state.decided_day == int(engine.market.epoch_ms[100 * 24] / 86_400_000)
    # One symbol gone for good must not freeze the other nine for ever.
    engine.market.missing = {victim}
    await replay(engine, 102 * 24, 104 * 24, step=24)
    assert engine.state.positions[victim].units == held[victim]
    await replay(engine, 104 * 24, 104 * 24 + 1)
    assert engine.state.positions[victim].units == 0


async def test_pause_allows_reductions_only():
    panel = make_panel(days=106)
    engine, store = build(panel)
    await replay(engine, 100 * 24, 100 * 24 + 1)
    before = {s: p.units for s, p in engine.state.positions.items()}
    await replay(engine, 101 * 24, 106 * 24, step=24, entries=lambda t: False)
    for s, p in engine.state.positions.items():
        assert abs(p.units) <= abs(before[s]) + 1e-9 and p.units * before[s] >= 0
    fresh, _ = build(panel)
    await replay(fresh, 100 * 24, 100 * 24 + 1, entries=lambda t: False)
    assert not any(p.units for p in fresh.state.positions.values())
    assert list(reduce_only(np.array([.5, -.2, .1, 0]), np.array([.2, -.5, -.3, .4]))) == [.2, -.2, 0, 0]


async def test_failed_save_and_restart_continue_from_the_database():
    panel = make_panel(days=104)
    engine, store = build(panel)
    await replay(engine, 100 * 24, 100 * 24 + 1)
    saved = await store.load()
    store.fail = True
    with pytest.raises(ConnectionError):
        await replay(engine, 101 * 24, 101 * 24 + 1)
    store.fail = False
    for desk in (engine, TrendDeskEngine(store, engine.market)):
        store.saved, store.fills = copy.deepcopy(saved), []
        await replay(desk, 101 * 24, 101 * 24 + 1)
        assert desk.state.decided_day == saved.decided_day + 1
        decided = len(store.fills)
        assert decided
        await replay(desk, 101 * 24 + 1, 101 * 24 + 9)
        assert len(store.fills) == decided        # one decision per day


def test_apply_fill_average_price():
    p = Position()
    assert apply_fill(p, 2, 10) == 0 and apply_fill(p, 2, 20) == 0 and p.avg_price == 15
    assert apply_fill(p, -1, 25) == 10 and p.avg_price == 15
    assert apply_fill(p, -5, 10) == -15 and (p.units, p.avg_price) == (-2, 10)
    assert apply_fill(p, 2, 5) == 10 and p.units == 0


def test_forming_candle_and_gaps_are_rejected():
    day = 86_400_000
    rows = [(d * day, 100.0 + d) for d in range(5, 11)]
    assert data.daily_closes(rows, 10, 3) == [107.0, 108.0, 109.0]      # day 10 is still forming
    assert data.daily_closes([r for r in rows if r[0] != 8 * day], 10, 3) is None
    assert data.daily_closes(rows, 12, 3) is None                       # stale feed
    assert data.daily_funding([(8 * day, .1), (9 * day - 1, .2), (10 * day, .4)], 10, 2) == pytest.approx([.3, 0])


def test_bad_settings_fall_back(caplog):
    s = parse({"target_vol": "nan", "max_gross": "50", "sleeves": "trend,magic", "universe": "btc/usdt, ETHUSDT"})
    assert s.params == Params() and s.symbols == ("BTCUSDT", "ETHUSDT")
    assert len(caplog.records) == 3
    assert parse({}).params == Params() and parse({}).band == 0.25


def test_migration_seeds_equal_the_code_defaults():
    seeds = dict(re.findall(r"\('trend_desk', '(\w+)',\s*'([^']*)'", MIGRATION.read_text()))
    assert set(seeds) == {*NUMBERS, "universe", "sleeves"}
    assert parse(seeds) == parse({})


@pytest.fixture
async def pool():
    """A pool whose tables live in a throwaway schema."""
    schema = "g_quant_" + uuid.uuid4().hex[:8]
    try:
        made = await asyncpg.create_pool(
            host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "5432")),
            user=os.getenv("DB_USER", "x"), password=os.getenv("DB_PASSWORD", "x"),
            database=os.getenv("DB_NAME", "x"), timeout=3, min_size=1, max_size=2,
            server_settings={"search_path": schema})
    except Exception:
        pytest.skip("no database")
    tables = MIGRATION.read_text().split("INSERT INTO config_settings")[0] + "COMMIT;"
    await made.execute(f"CREATE SCHEMA {schema}")
    try:
        await made.execute(tables)
        await made.execute(tables)
        yield made
    finally:
        await made.execute(f"DROP SCHEMA {schema} CASCADE")
        await made.close()


async def test_store_round_trip(pool):
    store, now = Store(pool), 1_767_323_000.0
    assert await store.load() is None
    st = State(1000, 990, 1010, 5, 1, 2, 3, 20000, {"BTCUSDT": Position(0.1, 100, 110), "ETHUSDT": Position()})
    await store.save(st, now, [FillRow("BTCUSDT", .1, 100, .01, .01, 0, .1)], {"day": "x"})
    st.positions["BTCUSDT"].units = 0
    st.positions["ETHUSDT"] = Position(-1, 50, 40)
    await store.save(st, now + 60)
    back = await store.load()
    assert back.positions == {"ETHUSDT": Position(-1, 50, 40)}
    st.positions = back.positions
    assert back == st
    assert await pool.fetchval("SELECT count(*) FROM trend_desk_equity") == 1
    assert await pool.fetchval("SELECT details->>'day' FROM trend_desk_state") == "x"
    assert await pool.fetchval("SELECT unrealized_pnl FROM trend_desk_positions") == 10
    assert await pool.fetchval("SELECT skip_reason FROM trend_desk_fills WHERE is_simulated") == SKIP_REASON


async def test_one_delisted_symbol_does_not_hide_the_venue(monkeypatch):
    md, asked = data.MarketData(spacing_s=0), []

    async def candles(venue, symbol, days):
        asked.append((venue, symbol))
        return None if symbol == "GONE" or venue == "binance" else [(1, 1.0)]

    async def settlements(*a):
        return [(1, 0.0)]
    monkeypatch.setattr(md, "_candles", candles)
    monkeypatch.setattr(md, "_settlements", settlements)
    monkeypatch.setattr(data, "daily_closes", lambda *a: [1.0])
    got = await md.history(["GONE", "A", "B", "C", "D"], 20000, 1, 1)
    assert sorted(got) == ["A", "B", "C", "D"]
    assert sum(v == "binance" for v, _ in asked) == 3  # a dead venue is given up quickly


async def test_no_rebalance_before_the_old_position_paid_its_funding():
    engine, store = build(make_panel())
    await replay(engine, 24 * 100, 24 * 101)
    market, decided, fills = engine.market, engine.state.decided_day, len(store.fills)
    working = market.settlements

    async def down(*_):
        return None
    market.settlements = down
    await replay(engine, 24 * 101, 24 * 101 + 3)
    assert (engine.state.decided_day, len(store.fills)) == (decided, fills)
    market.settlements = working
    await replay(engine, 24 * 101 + 3, 24 * 101 + 4)
    assert engine.state.decided_day == decided + 1
