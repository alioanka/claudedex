"""stat_arb: bars are aligned and closed, exits need no entry gate, PnL carries all costs."""
import json
import math
import random
import time
from datetime import datetime, timedelta, timezone

import pytest

from modules.stat_arb.core import engine as engine_mod
from modules.stat_arb.core import pair_math
from modules.stat_arb.core.data import Bars, last_closed_bar, parse_bars
from modules.stat_arb.core.engine import StatArbEngine
from modules.stat_arb.executor import NO_LIVE_PATH, StatArbExecutor

HOUR = 3_600_000


class FakePool:
    """Keeps inserted and updated trades; `fail` makes every write raise."""

    def __init__(self, rows=(), stops=()):
        self.rows, self.stops, self.inserted, self.updated, self.fail = list(rows), list(stops), [], [], False

    async def fetch(self, sql, *args):
        return self.stops if "hard_z_stop" in sql else self.rows

    async def fetchval(self, sql, *args):
        if self.fail:
            raise ConnectionError
        self.inserted.append(args)
        return len(self.inserted)

    async def execute(self, sql, *args):
        if self.fail:
            raise ConnectionError
        if "UPDATE stat_arb_trades" in sql:
            self.updated.append(args)


class FakeFeed:
    bars, funding = {}, {}

    def __init__(self, *_):
        pass

    async def get_bars(self, symbol, timeframe, limit):
        return self.bars.get(symbol)

    async def funding_sum(self, symbol, start, end):
        return self.funding.get(symbol)

    async def close(self):
        pass


@pytest.fixture
def feed(monkeypatch):
    monkeypatch.setattr(engine_mod, "PriceFeed", FakeFeed)
    monkeypatch.setattr("core.dry_run.is_module_paused", lambda m: False)
    monkeypatch.setattr("core.dry_run.is_global_kill_switch", lambda: False)
    FakeFeed.bars, FakeFeed.funding = {}, {}
    return FakeFeed


def bars(closes, price=None):
    return Bars(list(closes), last_closed_bar("1h", time.time()), price or closes[-1])


def cointegrated(n=240, last_z=2.5, seed=4):
    """A pair whose last spread sits last_z standard deviations rich."""
    rng = random.Random(seed)
    lx, s, spread = [math.log(100)], 0.0, []
    for _ in range(n - 1):
        lx.append(lx[-1] + rng.gauss(0, 0.01))
    for _ in range(n):
        s = 0.85 * s + rng.gauss(0, 0.004)
        spread.append(s)
    sd = (sum(v * v for v in spread) / n) ** 0.5
    spread[-1] = last_z * sd
    return [math.exp(a + b) for a, b in zip(lx, spread)], [math.exp(a) for a in lx]


def make_engine(pool, **config):
    cfg = {"pairs": "AAA/USDT|BBB/USDT", **config}
    return StatArbEngine(pool, cfg, StatArbExecutor(pool, cfg), True)


def next_bar(engine):
    engine._decided_bar = None


async def test_pair_lifecycle_books_funding_and_costs(feed):
    y, x = cointegrated()
    feed.bars = {"AAA/USDT": bars(y), "BBB/USDT": bars(x)}
    pool = FakePool()
    eng = make_engine(pool)
    await eng._cycle()
    assert list(eng.open_pairs) == ["AAA/USDT~BBB/USDT"]
    pos = eng.open_pairs["AAA/USDT~BBB/USDT"]
    assert pos["short_symbol"] == "AAA/USDT"
    await eng._cycle()
    assert eng.stats["bars_decided"] == 1          # same bar: nothing to decide

    feed.bars["AAA/USDT"] = bars([*y[1:], y[-2]], price=y[-1] * 0.97)
    feed.funding = {"AAA/USDT": 0.002, "BBB/USDT": 0.0005}
    next_bar(eng)
    await eng._cycle()
    assert not eng.open_pairs
    _, reason, _, _, _, pnl, details = pool.updated[0]
    assert reason == "mean_revert"
    gross = 100 * (1 - 0.97)
    assert pnl == pytest.approx(gross + 100 * (0.002 - 0.0005) - 4 * 100 * 8.5 / 1e4)
    assert json.loads(details)["funding_usd"] == pytest.approx(0.15)


async def test_low_correlation_no_longer_closes_an_open_pair(feed):
    y, x = cointegrated()
    feed.bars = {"AAA/USDT": bars(y), "BBB/USDT": bars(x)}
    eng = make_engine(FakePool())
    await eng._cycle()
    eng.config["min_correlation"] = 1.1             # the entry gate now rejects every pair
    for _ in range(8):
        next_bar(eng)
        await eng._cycle()
    assert eng.open_pairs and eng.stats["tradable_pairs"] == 0


async def test_hard_stop_uses_the_entry_fit_and_bars_reentry_after_restart(feed):
    y, x = cointegrated()
    feed.bars = {"AAA/USDT": bars(y), "BBB/USDT": bars(x)}
    pool = FakePool()
    eng = make_engine(pool)
    await eng._cycle()
    feed.bars["AAA/USDT"] = bars([*y[1:], y[-1] * 1.05])
    next_bar(eng)
    await eng._cycle()
    assert pool.updated[0][1] == "hard_z_stop"
    pool.stops = [{"pair_key": "AAA/USDT~BBB/USDT", "at": datetime.now(timezone.utc) - timedelta(hours=1)}]
    restarted = make_engine(pool)
    await restarted.reconcile_open_positions()
    feed.bars["AAA/USDT"] = bars(y)
    await restarted._cycle()
    assert not restarted.open_pairs


async def test_failed_close_keeps_the_pair_and_pause_still_allows_exits(feed, monkeypatch):
    y, x = cointegrated()
    feed.bars = {"AAA/USDT": bars(y), "BBB/USDT": bars(x)}
    pool = FakePool()
    eng = make_engine(pool)
    await eng._cycle()
    monkeypatch.setattr("core.dry_run.is_module_paused", lambda m: True)
    feed.bars["AAA/USDT"] = bars([*y[1:], y[-2]])
    pool.fail = True
    next_bar(eng)
    await eng._cycle()
    assert eng.open_pairs
    pool.fail = False
    next_bar(eng)
    await eng._cycle()
    assert not eng.open_pairs
    feed.bars["AAA/USDT"] = bars(y)
    eng.cooldown_until.clear()
    next_bar(eng)
    await eng._cycle()
    assert not eng.open_pairs                        # paused: no new entry


async def test_unavailable_database_does_not_start_flat():
    class Down(FakePool):
        async def fetch(self, *a):
            raise ConnectionError
    with pytest.raises(ConnectionError):
        await make_engine(Down()).reconcile_open_positions()


def test_no_flag_combination_reaches_an_exchange(monkeypatch):
    monkeypatch.setattr("core.dry_run.should_skip_live", lambda *a, **k: False)
    ex = StatArbExecutor(None, {"shadow_mode": False, "live_execution_enabled": True})
    assert ex.skip_reason(False) == NO_LIVE_PATH
    assert StatArbExecutor(None, {}).skip_reason(False) == "shadow_mode"
    assert not [n for n in dir(ex) if "live" in n]


def test_only_fresh_contiguous_closed_bars_are_used():
    now = 1000 * 3600 + 60
    rows = [(h * HOUR, 100.0 + h) for h in range(990, 1001)]
    b = parse_bars(rows, "1h", 5, now)
    assert b.closes == [1095.0, 1096.0, 1097.0, 1098.0, 1099.0] and b.last_ts == 999 * 3600 and b.price == 1100.0
    assert parse_bars([r for r in rows if r[0] != 997 * HOUR], "1h", 5, now) is None    # gap
    assert parse_bars(rows[:-2], "1h", 5, now) is None                                  # a bar behind
    assert parse_bars(rows, "1h", 50, now) is None                                      # too short


def test_frozen_z_equals_entry_z_and_does_not_drift():
    y, x = cointegrated()
    ev = pair_math.evaluate_pair(y, x)
    fit = dict(alpha=ev["alpha"], beta=ev["beta"], std=ev["spread_std"])
    assert pair_math.frozen_z(y[-1], x[-1], **fit) == pytest.approx(ev["zscore"], abs=1e-6)
    # The spread stays where it is for ten days: refitting calls that a reversion.
    stuck_y, stuck_x = y + [y[-1]] * 240, x + [x[-1]] * 240
    refit = pair_math.evaluate_pair(stuck_y[-300:], stuck_x[-300:], min_correlation=-1)["zscore"]
    assert abs(refit) < 1 and pair_math.frozen_z(stuck_y[-1], stuck_x[-1], **fit) > 2
