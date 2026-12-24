"""Orchestrator: restart policy, hang detection, clean stop, log rotation."""
import asyncio
import os
import time

import pytest

import main as orch


@pytest.fixture
def module(tmp_path, monkeypatch):
    monkeypatch.setattr(orch, "LOG_DIR", tmp_path)
    monkeypatch.setattr(orch, "TICK_SECONDS", 0.05)
    monkeypatch.setattr(orch, "RESTART_BACKOFF_SECONDS", (0.05, 0.1))
    monkeypatch.setenv("TEST_MODULE_ENABLED", "true")
    monkeypatch.setenv("DB_PASSWORD", "x")
    monkeypatch.setattr(orch, "_check_encryption_key", lambda: True)

    def make(source, key="fake"):
        script = tmp_path / f"{key}.py"
        script.write_text(source)
        return orch.ModuleProcess("Fake", str(script), "TEST_MODULE_ENABLED", key)
    return make


async def _until(predicate, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


GRACEFUL = """
import asyncio, pathlib
async def main():
    try:
        pathlib.Path(__file__ + '.up').touch()
        await asyncio.sleep(60)
    finally:
        pathlib.Path(__file__ + '.clean').touch()
asyncio.run(main())
"""


async def test_stop_runs_the_modules_cleanup(module, tmp_path):
    m = module(GRACEFUL)
    assert m.start()
    assert await _until((tmp_path / "fake.py.up").exists)
    await m.stop(grace=10)
    assert not m.is_running()
    assert (tmp_path / "fake.py.clean").exists()


async def test_stop_kills_a_module_that_ignores_signals_without_blocking_the_loop(module, tmp_path):
    m = module("import signal,pathlib,time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
               "pathlib.Path(__file__+'.up').touch()\ntime.sleep(60)")
    m.start()
    assert await _until((tmp_path / "fake.py.up").exists)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.01)
    t = asyncio.create_task(ticker())
    await m.stop(grace=0.5)
    t.cancel()
    assert not m.is_running()
    assert ticks > 20


async def test_crashing_module_is_retried_past_any_budget(module):
    m = module("raise SystemExit(3)")
    o = orch.TradingBotOrchestrator()
    task = asyncio.create_task(o._supervise(m))
    try:
        assert await _until(lambda: m.restart_count >= 5, timeout=20)
    finally:
        o.shutdown_event.set()
        await task


async def test_restart_flag_restarts_a_healthy_module_and_is_consumed(module, tmp_path):
    m = module(GRACEFUL)
    o = orch.TradingBotOrchestrator()
    task = asyncio.create_task(o._supervise(m))
    try:
        assert await _until((tmp_path / "fake.py.up").exists)
        first = m.process.pid
        m.restart_flag.touch()
        assert await _until(lambda: m.process.pid != first and m.is_running())
        assert not m.restart_flag.exists()
    finally:
        o.shutdown_event.set()
        await task
        await m.stop(grace=10)


async def test_blocked_event_loop_is_detected_and_restarted(module, monkeypatch):
    root = os.path.dirname(os.path.abspath(orch.__file__))
    m = module(f"""
import asyncio, sys, time
sys.path.insert(0, {root!r})
import core.heartbeat as hb
hb.INTERVAL_SECONDS = 0.1
async def main():
    hb.start_heartbeat()
    await asyncio.sleep(0.3)
    time.sleep(60)
asyncio.run(main())
""")
    monkeypatch.setattr(orch, "HANG_SECONDS", 1.0)
    o = orch.TradingBotOrchestrator()
    task = asyncio.create_task(o._supervise(m))
    try:
        assert await _until(lambda: m.restart_count >= 1, timeout=15)
    finally:
        o.shutdown_event.set()
        await task
        await m.stop(grace=1)


def test_module_without_heartbeat_is_never_called_hung(module):
    assert module("pass").is_hung() is False


def test_backoff_grows_and_an_hour_of_uptime_resets_it(module):
    m = module("pass")
    assert [m.next_backoff() for _ in range(3)] == [0.05, 0.1, 0.1]
    m.started_at = time.monotonic() - orch.STABLE_AFTER_SECONDS - 1
    assert m.next_backoff() == 0.05


def test_solana_starts_without_an_rpc_env_var(module, monkeypatch):
    monkeypatch.delenv("SOLANA_RPC_URL", raising=False)
    monkeypatch.delenv("SOLANA_RPC_URLS", raising=False)
    assert module("pass", key="solana").validate_secrets()[0]


def test_rotation_keeps_the_childs_open_file_usable(tmp_path):
    log = tmp_path / "stdout.log"
    with open(log, "ab", buffering=0) as child:
        child.write(b"a" * 2000)
        assert orch.rotate_capture_log(log, max_bytes=1000)
        child.write(b"new")
    assert log.read_bytes() == b"new"
    assert (tmp_path / "stdout.log.1").stat().st_size == 2000


def test_every_registered_script_exists_and_keys_are_unique():
    modules = orch.build_modules()
    assert len(modules) == len({m.script_path for m in modules.values()})
    for m in modules.values():
        assert os.path.exists(m.script_path), m.script_path


def test_oom_kill_is_named():
    assert "memory" in orch.describe_exit(-9)
