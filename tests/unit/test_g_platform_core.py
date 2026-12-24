"""Shared core services: portfolio breakers, performance maths, LLM budget, config, gateway."""
import asyncio
import json
import multiprocessing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import core.llm_budget as llm_budget
from core.pnl_tracker import PnLTracker, TradeRecord



def _trade(day, net):
    t = datetime.now(timezone.utc) - timedelta(days=day)
    return TradeRecord('i', 'S', 'long', 1, 1, 1, net, 0, net, 0, t, t, 60)


def test_idle_days_count_as_zero_returns():
    sparse, busy = PnLTracker(1000), PnLTracker(1000)
    for d, pnl in ((20, 10), (0, 5)):
        sparse.record_trade(_trade(d, pnl))
    for d, pnl in ((1, 10), (0, 5)):
        busy.record_trade(_trade(d, pnl))
    assert len(sparse._get_daily_returns(30)) == 21
    assert 0 < sparse.get_sharpe_ratio() < busy.get_sharpe_ratio()


def test_calmar_compares_like_with_like():
    big, small = PnLTracker(100_000), PnLTracker(1_000)
    for t, k in ((big, 100), (small, 1)):
        t.record_trade(_trade(2, 10 * k))
        t.record_trade(_trade(0, -5 * k))
    assert big.get_calmar_ratio() == small.get_calmar_ratio() != 0


def test_drawdown_percent_uses_the_peak_it_happened_from():
    t = PnLTracker(100)
    t.record_trade(_trade(0, -20))      # 20%
    t.record_trade(_trade(0, 1000))
    t.record_trade(_trade(0, -30))      # 2.8%, larger in money
    assert t.max_drawdown == 30 and t.max_drawdown_pct == pytest.approx(20)


@pytest.fixture
def budget_file(tmp_path, monkeypatch):
    f = tmp_path / "budget.json"
    monkeypatch.setattr(llm_budget, "_BUDGET_FILE", f)
    monkeypatch.setattr(llm_budget, "_own_today", {})
    monkeypatch.delenv("BOT_LLM_DAILY_MAX_CALLS", raising=False)
    return f


def test_a_corrupt_budget_file_does_not_refund_spend(budget_file):
    assert [llm_budget.try_consume(cap=3) for _ in range(3)] == [True] * 3
    budget_file.write_text("{broken")
    assert llm_budget.try_consume(cap=3) is False


def _burn(path, n):
    llm_budget._BUDGET_FILE = Path(path)
    for _ in range(n):
        llm_budget.try_consume(cap=100_000, kind="x")


def test_concurrent_processes_do_not_lose_counts(budget_file):
    ctx = multiprocessing.get_context("fork")
    procs = [ctx.Process(target=_burn, args=(str(budget_file), 100)) for _ in range(4)]
    [p.start() for p in procs]
    [p.join(30) for p in procs]
    assert json.loads(budget_file.read_text())["count"] == 400


class _Pool:
    def __init__(self, rows): self.rows = rows

    def acquire(self):
        pool = self

        class Conn:
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False

            async def fetch(self, *a): return pool.rows
        return Conn()


async def test_one_bad_setting_does_not_discard_the_others(tmp_path, monkeypatch):
    from config.config_manager import ConfigManager, ConfigType
    monkeypatch.delenv("MAX_POSITION_SIZE_USD", raising=False)
    cm = ConfigManager(config_dir=str(tmp_path))
    cm.db_pool = _Pool([
        dict(key='max_position_size_usd', value='7', value_type='float'),
        dict(key='max_positions', value='lots', value_type='int'),
        dict(key='max_concurrent_positions', value='not a number', value_type='string'),
    ])
    await cm._load_config(ConfigType.PORTFOLIO)
    cfg = cm.get_portfolio_config()
    assert cfg.max_position_size_usd == 7
    assert cfg.max_positions == type(cfg)().max_positions
    assert cfg.max_concurrent_positions == type(cfg)().max_concurrent_positions


def test_execution_gateway_send_pipeline():
    from modules.execution_gateway.selftest import main
    asyncio.run(main())


def test_trade_metadata_always_serialises():
    import json
    from decimal import Decimal

    import numpy as np

    from data.storage.database import _dumps

    out = json.loads(_dumps({
        "f": np.float64(1.5), "i": np.int64(3), "arr": np.array([1.0, float("nan")]),
        "nan": float("nan"), "d": Decimal("2.5"), 7: object, "nested": [{"inf": float("inf")}],
    }))
    assert (out["f"], out["i"], out["d"]) == (1.5, 3, 2.5)
    assert out["arr"] == [1.0, None] and out["nan"] is None and out["nested"][0]["inf"] is None
    assert "7" in out


async def test_event_bus_stop_returns_with_a_stuck_handler():
    import asyncio
    import time

    from core.event_bus import Event, EventBus, EventType

    bus, seen = EventBus(), []

    async def stuck(event):
        await asyncio.sleep(3600)

    bus.subscribe_sync(EventType.POSITION_OPENED, lambda e: seen.append(e.data))
    bus.subscribe_sync(EventType.POSITION_CLOSED, stuck)
    await bus.start()
    await bus.emit(Event(EventType.POSITION_OPENED, 1))
    await bus.emit(Event(EventType.POSITION_CLOSED, 2))
    started = time.monotonic()
    await bus.stop(timeout=0.2)
    assert time.monotonic() - started < 2
    assert seen == [1] and not bus.is_running


async def test_cache_outage_is_a_miss_not_an_error():
    from data.storage.cache import CacheManager

    cache = CacheManager({"REDIS_HOST": "h", "REDIS_PASSWORD": "p@ss/w"})
    assert cache._url() == "redis://:p%40ss%2Fw@h:6379/0"
    await cache.set("k", {"a": 1})
    assert await cache.get("k") is None

    class Down:
        async def get(self, key):
            raise OSError("down")

        async def set(self, *a, **k):
            raise OSError("down")

    cache.redis_client = Down()
    await cache.set("k", 1)
    assert await cache.get("k") is None


def test_withdraw_plan_keeps_gas():
    import pytest

    from scripts.withdraw_funds import plan_transfer

    gas = 10**9
    assert plan_transfer(10**18, gas, "all") == 10**18 - 21_000 * gas
    assert plan_transfer(10**18, gas, "0.5") == 5 * 10**17
    for amount in ("1", "0", "-1", "x"):
        with pytest.raises(ValueError):
            plan_transfer(10**18, gas, amount)


def test_emergency_stop_writes_the_flag(tmp_path, monkeypatch):
    import json

    from scripts import emergency_stop

    monkeypatch.setattr(emergency_stop, "FLAG_PATH", tmp_path / "logs" / ".killswitch")
    monkeypatch.setattr("sys.argv", ["emergency_stop.py", "--reason", "drill"])
    assert emergency_stop.main() == 0
    assert json.loads((tmp_path / "logs" / ".killswitch").read_text())["reason"] == "drill"


async def test_a_trade_without_a_result_does_not_break_the_module_statistics():
    from core.analytics_engine import AnalyticsEngine, TimeFrame

    now = datetime.now(timezone.utc)

    class Db:
        async def fetch_all(self, *a):
            return [{"pnl": pnl, "fees": None, "timestamp": now} for pnl in (3, None, -1)]

    m = await AnalyticsEngine(db_manager=Db())._calculate_performance_metrics("solana", TimeFrame.ALL)
    assert (m.total_trades, float(m.total_pnl)) == (2, 2)
