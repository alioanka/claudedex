# tests/unit/test_dry_run.py
"""Smoke tests for core.dry_run."""
import asyncio
import logging
import re
from pathlib import Path

import pytest

from core import dry_run
from core.dry_run import (
    is_global_kill_switch,
    is_module_paused,
    load_module_dry_run,
    resolve_dry_run_env,
    resolve_module_dry_run,
    set_global_kill_switch,
    set_module_pause,
    should_skip_live,
    start_killswitch_poller,
    stop_killswitch_poller,
)


@pytest.fixture(autouse=True)
def _reset_kill_switch():
    set_global_kill_switch(False)
    yield
    set_global_kill_switch(False)


def test_resolve_dry_run_env_truthy(monkeypatch):
    for v in ("true", "TRUE", "1", "yes", "on", " True "):
        monkeypatch.setenv("DRY_RUN", v)
        assert resolve_dry_run_env() is True


def test_resolve_dry_run_env_falsy(monkeypatch):
    for v in ("false", "FALSE", "0", "no", "off"):
        monkeypatch.setenv("DRY_RUN", v)
        assert resolve_dry_run_env() is False


def test_resolve_dry_run_env_missing(monkeypatch):
    monkeypatch.delenv("DRY_RUN", raising=False)
    assert resolve_dry_run_env() is True  # safe default
    assert resolve_dry_run_env(default=False) is False


def test_resolve_dry_run_env_typo(monkeypatch):
    monkeypatch.setenv("DRY_RUN", "ture")  # typo -> safe default
    assert resolve_dry_run_env() is True
    assert resolve_dry_run_env(default=False) is False


def test_should_skip_live_honors_module_flag():
    assert should_skip_live(True) is True
    assert should_skip_live(False) is False
    assert should_skip_live(True, module="solana", account="abc") is True


def test_should_skip_live_honors_global_kill_switch():
    assert should_skip_live(False) is False
    set_global_kill_switch(True)
    assert should_skip_live(False) is True
    assert should_skip_live(False, module="dex") is True


def test_global_kill_switch_toggle():
    assert is_global_kill_switch() is False
    set_global_kill_switch(True)
    assert is_global_kill_switch() is True
    set_global_kill_switch(False)
    assert is_global_kill_switch() is False


def test_module_state_round_trip():
    # ensure import surface stable
    assert hasattr(dry_run, "should_skip_live")
    assert hasattr(dry_run, "resolve_dry_run_env")
    assert hasattr(dry_run, "start_killswitch_poller")
    assert hasattr(dry_run, "stop_killswitch_poller")


@pytest.fixture
def _reset_poller():
    """Tear the per-process poller down between tests."""
    yield
    stop_killswitch_poller()
    set_global_kill_switch(False)


async def test_poller_flips_switch_when_file_present(tmp_path, _reset_poller):
    flag = tmp_path / ".killswitch"
    flag.write_text('{"reason": "test"}')
    assert is_global_kill_switch() is False
    start_killswitch_poller(flag, interval=0.05)
    await asyncio.sleep(0.2)
    assert is_global_kill_switch() is True


async def test_poller_no_flip_when_file_absent(tmp_path, _reset_poller):
    flag = tmp_path / "does_not_exist"
    start_killswitch_poller(flag, interval=0.05)
    await asyncio.sleep(0.2)
    assert is_global_kill_switch() is False


async def test_poller_is_idempotent(tmp_path, caplog, _reset_poller):
    p1 = tmp_path / ".killswitch"
    p2 = tmp_path / "other.killswitch"
    t1 = start_killswitch_poller(p1, interval=0.05)
    t2 = start_killswitch_poller(p1, interval=0.05)
    assert t1 is t2
    with caplog.at_level(logging.WARNING, logger="core.dry_run"):
        t3 = start_killswitch_poller(p2, interval=0.05)
    assert t3 is t1
    assert any("already running" in r.message for r in caplog.records)


async def test_poller_survives_read_errors(tmp_path, _reset_poller):
    # Make the killswitch path a directory: exists() True, read_text() fails.
    flag_dir = tmp_path / ".killswitch"
    flag_dir.mkdir()
    task = start_killswitch_poller(flag_dir, interval=0.05)
    await asyncio.sleep(0.2)
    assert is_global_kill_switch() is True
    assert not task.done()


def test_is_module_paused_no_flag(tmp_path, monkeypatch):
    """No flag file => not paused."""
    monkeypatch.setattr(dry_run, "_PAUSE_FLAG_DIR", tmp_path)
    assert is_module_paused("dex_trading") is False
    assert is_module_paused("") is False


def test_is_module_paused_with_flag(tmp_path, monkeypatch):
    """Flag file present => paused."""
    monkeypatch.setattr(dry_run, "_PAUSE_FLAG_DIR", tmp_path)
    (tmp_path / ".pause_solana_strategies").write_text("")
    assert is_module_paused("solana_strategies") is True
    assert is_module_paused("dex_trading") is False  # unrelated module


def test_set_module_pause_writes_and_deletes(tmp_path, monkeypatch):
    monkeypatch.setattr(dry_run, "_PAUSE_FLAG_DIR", tmp_path)
    assert set_module_pause("futures_trading", True) is True
    assert (tmp_path / ".pause_futures_trading").exists()
    assert is_module_paused("futures_trading") is True
    assert set_module_pause("futures_trading", False) is True
    assert not (tmp_path / ".pause_futures_trading").exists()
    assert is_module_paused("futures_trading") is False


def test_should_skip_live_honors_module_pause(tmp_path, monkeypatch):
    """MB-30: should_skip_live returns True when paused even if module_dry_run=False."""
    monkeypatch.setattr(dry_run, "_PAUSE_FLAG_DIR", tmp_path)
    assert should_skip_live(False, module="dex_trading") is False
    (tmp_path / ".pause_dex_trading").write_text("")
    assert should_skip_live(False, module="dex_trading") is True
    # Unrelated modules unaffected
    assert should_skip_live(False, module="solana_strategies") is False


async def test_base_module_start_wires_poller(_reset_poller):
    """Concrete BaseModule subclasses get the killswitch poller for free."""
    from modules.base_module import BaseModule, ModuleConfig, ModuleType

    class _TestModule(BaseModule):
        async def initialize(self): return True
        async def start(self):
            self.started_flag = True
            return True
        async def stop(self): return True
        async def process_opportunity(self, opp): return None
        async def get_positions(self): return []
        async def get_metrics(self): return self.metrics

    cfg = ModuleConfig(name="test_wiring", module_type=ModuleType.CUSTOM)
    inst = _TestModule(cfg)
    assert await inst.start() is True
    assert inst.started_flag is True
    # The poller task should now be live on this loop.
    assert dry_run._POLLER_TASK is not None
    assert not dry_run._POLLER_TASK.done()


@pytest.mark.parametrize("env, row, paper", [
    ("true", None, True), ("true", "false", True), ("true", "true", True),
    ("false", None, False), ("false", "false", False), ("false", "true", True),
    ("false", "flase", True), ("false", "", True), (None, "false", True), ("fals", "false", True)])
def test_live_needs_the_environment_and_the_row(monkeypatch, env, row, paper):
    monkeypatch.delenv("STAT_ARB_DRY_RUN", raising=False)
    monkeypatch.delenv("DRY_RUN", raising=False)
    if env is not None:
        monkeypatch.setenv("DRY_RUN", env)
    assert resolve_module_dry_run("stat_arb", db_row_value=row) is paper
    monkeypatch.setenv("STAT_ARB_DRY_RUN", "true")
    assert resolve_module_dry_run("stat_arb", db_row_value="false") is True


class _ConfigPool:
    def __init__(self, row="missing"):
        self.row, self.asked = row, []

    async def fetchrow(self, _sql, config_type):
        self.asked.append(config_type)
        if isinstance(self.row, Exception):
            raise self.row
        return None if self.row == "missing" else {"value": self.row}


@pytest.mark.parametrize("pool, forced, paper", [
    (_ConfigPool("false"), False, False), (_ConfigPool("true"), False, True),
    (_ConfigPool(), False, False), (_ConfigPool(None), False, True),
    (_ConfigPool(OSError("down")), False, True), (None, False, True),
    (_ConfigPool("false"), True, True)])
async def test_start_up_mode_from_the_database(monkeypatch, pool, forced, paper):
    monkeypatch.delenv("SOLANA_DRY_RUN", raising=False)
    monkeypatch.setenv("DRY_RUN", "false")
    assert await load_module_dry_run(pool, "solana", forced=forced) is paper
    # The engines read the variable.
    assert resolve_dry_run_env() is paper


async def test_the_row_alone_never_turns_on_live(monkeypatch):
    monkeypatch.delenv("DEX_DRY_RUN", raising=False)
    monkeypatch.setenv("DRY_RUN", "true")
    assert await load_module_dry_run(_ConfigPool("false"), "dex") is True


MAINS = {"dex": "dex_trading/main_dex.py", "solana": "solana_trading/main_solana.py",
         "copy_trading": "copy_trading/main_copy.py", "ai": "ai_analysis/main_ai.py",
         "futures": "futures_trading/main_futures.py", "sniper": "sniper/main_sniper.py"}


@pytest.mark.parametrize("module", MAINS)
async def test_every_engine_reads_the_row_that_is_seeded_as_paper(monkeypatch, module):
    root = Path(__file__).resolve().parents[2]
    assert re.search(rf"await load_module_dry_run\([^)]*'{module}'",
                     (root / "modules" / MAINS[module]).read_text().replace('"', "'"))
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.delenv(f"{module.upper()}_DRY_RUN", raising=False)
    pool = _ConfigPool("true")
    assert await load_module_dry_run(pool, module) is True
    seeds = "".join(f.read_text() for f in (root / "migrations").glob("022*.sql"))
    assert re.search(rf"'{pool.asked[0]}',\s*'dry_run',\s*'true'", seeds)
