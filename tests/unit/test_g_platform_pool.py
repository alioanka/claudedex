"""PoolEngine and governor: priority handling, cooldowns, execution routing."""
import asyncio
import time
from datetime import datetime, timedelta, timezone

import pytest

from config import pool_engine as pe
from config.pool_engine import Endpoint, EndpointStatus, PoolEngine
from config.rpc_governor import RpcGovernor


@pytest.fixture
def pool(monkeypatch):
    for var in ("SOLANA_RPC_URL", "ETHEREUM_RPC_URL"):
        monkeypatch.delenv(var, raising=False)
    p = PoolEngine()
    p.initialized = True
    return p


def add(pool, id, provider="ETHEREUM_RPC", url=None, **kw):
    ep = Endpoint(id=id, provider_type=provider, name=f"e{id}", url=url or f"https://n{id}.example", **kw)
    pool._add_endpoint(ep)
    pool._endpoint_cache[ep.url] = ep
    return ep


async def test_rate_limit_keeps_the_operators_priority_and_the_demotion_fades(pool, monkeypatch):
    fallback = add(pool, 1, priority=200)
    await pool.report_rate_limit("ETHEREUM_RPC", fallback.url)
    assert fallback.priority == 200
    assert fallback.effective_priority > 240
    later = time.monotonic() + 600
    monkeypatch.setattr(pe.time, "monotonic", lambda: later)
    assert fallback.effective_priority == 200


async def test_success_does_not_promote_a_fallback_over_the_primary(pool):
    add(pool, 1, priority=100)
    fallback = add(pool, 2, priority=200)
    for _ in range(50):
        await pool.report_success("ETHEREUM_RPC", fallback.url, 10)
    assert {await pool.get_endpoint("ETHEREUM_RPC") for _ in range(4)} == {"https://n1.example"}


async def test_a_burst_of_429s_is_one_episode(pool):
    ep = add(pool, 1)
    for _ in range(10):
        await pool.report_rate_limit("ETHEREUM_RPC", ep.url)
    assert ep.rate_limit_count == 1
    assert ep.seconds_until_available <= 301


async def test_dead_endpoint_gets_a_trial_after_its_rest(pool):
    ep = add(pool, 1, status=EndpointStatus.UNHEALTHY, consecutive_failures=12,
             last_failure_at=datetime.now(timezone.utc))
    assert not ep.is_available
    ep.last_failure_at -= timedelta(minutes=10)
    assert ep.is_available


async def test_execution_avoids_a_cooled_endpoint_when_the_chain_has_another(pool):
    sol = add(pool, 1, "SOLANA_RPC", "https://public.example")
    add(pool, 2, "HELIUS_API", "https://helius.example/?api-key=k")
    await pool.report_rate_limit("SOLANA_RPC", sol.url)
    assert await pool.get_endpoint("SOLANA_RPC", priority="execution") == "https://helius.example/?api-key=k"
    # Scans get no such privilege, and an exit is never left without any URL.
    assert await pool.get_endpoint("SOLANA_RPC") == sol.url
    pool.providers.pop("HELIUS_API")
    assert await pool.get_endpoint("SOLANA_RPC", priority="execution") == sol.url


def test_naive_cooldown_timestamps_are_utc(pool):
    ep = add(pool, 1, status=EndpointStatus.RATE_LIMITED,
             rate_limit_until=(datetime.now(timezone.utc) + timedelta(minutes=5)).replace(tzinfo=None))
    assert 290 < ep.seconds_until_available <= 300


@pytest.mark.parametrize("provider,url,expected", [
    ("HELIUS_API", "https://h.example", "https://h.example?api-key=KEY"),
    ("HELIUS_API", "https://h.example/?api-key=KEY", "https://h.example/?api-key=KEY"),
    ("SOLANA_RPC", "https://mainnet.helius-rpc.com/", "https://mainnet.helius-rpc.com/?api-key=KEY"),
    ("SOLANA_RPC", "https://s.example", "https://s.example"),
    ("BIRDEYE_API", "https://b.example", "https://b.example"),
])
def test_effective_url_carries_the_key_exactly_once(provider, url, expected):
    assert Endpoint(1, provider, "x", url, api_key="KEY").get_effective_url() == expected


class _Conn:
    def __init__(self, rows): self.rows, self.calls = rows, []
    async def fetch(self, *a): return self.rows
    async def execute(self, *a): self.calls.append(a)
    async def executemany(self, sql, rows): self.calls.append((sql, rows))


class _Db:
    def __init__(self, rows): self.conn = _Conn(rows)
    def acquire(self):
        conn = self.conn

        class Ctx:
            async def __aenter__(self): return conn
            async def __aexit__(self, *a): return False
        return Ctx()


def _row(id, **kw):
    return {**dict(id=id, endpoint_type="rpc", provider_type="ETHEREUM_RPC", name=f"e{id}",
                   url=f"https://n{id}.example", api_key=None, status="active", is_enabled=True,
                   priority=100, weight=100, rate_limit_until=None, last_success_at=None,
                   last_failure_at=None, success_count=0, failure_count=0, avg_latency_ms=0,
                   health_score=100, consecutive_failures=0, chain="ethereum",
                   supports_ws=False, ws_url=None), **kw}


async def test_reload_replaces_endpoints_and_keeps_runtime_health(pool):
    pool.db_pool = _Db([_row(1), _row(2), _row(3, status="nonsense")])
    assert await pool._load_from_database()
    assert [e.id for e in pool.providers["ETHEREUM_RPC"].endpoints] == [1, 2]
    await pool.report_rate_limit("ETHEREUM_RPC", "https://n1.example")
    pool.db_pool.conn.rows = [_row(1, priority=50)]
    await pool._load_from_database()
    (ep,) = pool.providers["ETHEREUM_RPC"].endpoints
    assert ep.priority == 50 and not ep.is_available


async def test_usage_is_written_as_totals(pool):
    ep = add(pool, 1)
    pool.db_pool = _Db([])
    for _ in range(100):
        await pool.report_success("ETHEREUM_RPC", ep.url, 20)
    pool.db_pool.conn.calls.clear()
    await pool._flush_usage()
    ((_, rows),) = pool.db_pool.conn.calls
    assert len(rows) == 1 and rows[0][-1] == 100 and rows[0][3] == 20


async def test_governor_recovery_credits_all_clean_time():
    g = RpcGovernor()
    g.on_rate_limit("P", "m"); g._pair("m", "P").rps = 1.0
    pair = g._pair("m", "P")
    pair.last_429_mono = time.monotonic() - g.clean_window_s - 10
    g._maybe_recover(pair, time.monotonic())
    assert pair.rps == pytest.approx(1.0 + 10 * g.recover_step, abs=0.1)


async def test_coalesce_calls_a_failing_factory_once_and_expires_results():
    g, calls = RpcGovernor(), []

    async def boom():
        calls.append(1)
        await asyncio.sleep(0.02)
        raise ValueError("x")
    results = await asyncio.gather(*(g.coalesce("k", boom) for _ in range(5)), return_exceptions=True)
    assert len(calls) == 1 and all(isinstance(r, ValueError) for r in results)

    async def ok(): return 1
    assert await g.coalesce("k2", ok, ttl=0.05) == 1
    await asyncio.sleep(0.1)
    assert not g._coalesce_map


async def test_jupiter_slots_are_shared_between_processes(tmp_path, monkeypatch):
    from config import jupiter_rate_limiter as jl
    monkeypatch.setattr(jl, "STATE_FILE", tmp_path / "s")
    waits = []

    async def fake_sleep(s): waits.append(s)
    monkeypatch.setattr(jl.asyncio, "sleep", fake_sleep)
    a, b = object.__new__(jl.GlobalJupiterRateLimiter), object.__new__(jl.GlobalJupiterRateLimiter)
    a._setup(); b._setup()
    await a.acquire(); await b.acquire(); await a.acquire()
    assert waits == [pytest.approx(1.25, abs=0.1), pytest.approx(2.5, abs=0.1)]
    waits.clear()
    await b.acquire(urgent=True)
    assert waits == []
    a.record_429()
    await b.acquire()
    assert waits[-1] >= 1.9


@pytest.mark.parametrize("provider,method", [
    ("SOLANA_RPC", "getHealth"), ("HELIUS_API", "getHealth"), ("ETHEREUM_RPC", "eth_blockNumber")])
async def test_health_probe_fits_the_provider_without_a_chain(pool, monkeypatch, provider, method):
    asked = []

    class Session:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False

        def post(self, url, json, timeout, allow_redirects):
            asked.append(json["method"])
            raise OSError("no network")
    monkeypatch.setattr(pe.aiohttp, "ClientSession", Session)
    assert not await pool._check_rpc_health(add(pool, 1, provider))
    assert asked == [method]
