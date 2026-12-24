"""
RPC/API Pool Engine for Claudedex Trading Bot

Centralized management of RPC and API endpoints with:
- Smart endpoint selection based on health and priority
- Rate limit tracking and automatic rotation
- Periodic health checks
- .env fallback for initial startup
- Load balancing with weighted distribution

Usage:
    from config.pool_engine import PoolEngine

    pool = PoolEngine.get_instance()
    await pool.initialize(db_pool)

    # Get an endpoint
    rpc_url = await pool.get_endpoint('ETHEREUM_RPC')

    # Report rate limit
    await pool.report_rate_limit('ETHEREUM_RPC', rpc_url, duration_seconds=60)

    # Report success/failure
    await pool.report_success('ETHEREUM_RPC', rpc_url, latency_ms=150)
    await pool.report_failure('ETHEREUM_RPC', rpc_url, error='timeout')
"""

import os
import sys
import asyncio
import logging
from logging.handlers import RotatingFileHandler
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

from core.heartbeat import start_heartbeat

# Wave-F7 — smart per-(module, provider) governor (AIMD backoff, spam clamp,
# execution priority, coalescing). Pure/self-tested core in
# config/rpc_governor.py; imported fail-soft so a governor problem can never
# take the pool down — every hook below degrades to legacy behaviour.
try:
    from config.rpc_governor import get_governor as _get_governor
except Exception:  # pragma: no cover — governor missing == legacy behaviour
    _get_governor = None

# One set of files per process: two processes rotating the same file destroy
# each other's logs.
def _process_log_dir() -> Path:
    script = Path(sys.argv[0] or '').resolve()
    name = script.parent.name if script.parent.parent.name == 'modules' else 'other'
    return Path("logs/pool_engine") / name


log_dir = _process_log_dir()
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')


def _file_handler(filename: str, max_mb: int) -> logging.Handler:
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(log_dir / filename, maxBytes=max_mb * 1024 * 1024,
                                      backupCount=2, delay=True)
    except OSError:
        handler = logging.NullHandler()  # read-only filesystem: console only
    handler.setFormatter(log_formatter)
    return handler


logger = logging.getLogger("PoolEngine")
logger.setLevel(logging.INFO)
logger.addHandler(_file_handler('pool_engine.log', 5))
_console = logging.StreamHandler()
_console.setFormatter(log_formatter)
logger.addHandler(_console)

rate_limit_logger = logging.getLogger("PoolEngine.RateLimit")
rate_limit_logger.setLevel(logging.INFO)
rate_limit_logger.addHandler(_file_handler('rate_limits.log', 5))
rate_limit_logger.propagate = False

health_logger = logging.getLogger("PoolEngine.Health")
health_logger.setLevel(logging.INFO)
health_logger.addHandler(_file_handler('health.log', 2))
health_logger.propagate = False


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_datetime(dt: Optional[datetime]) -> Optional[datetime]:
    """Aware UTC. Naive values are taken as UTC, never as local time."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


# Wave-F5 multi-key support: numbered env/secret variants (KEY, KEY_2 .. KEY_9)
# each become their OWN Endpoint row at equal priority so the round-robin
# selection in ProviderEndpoints.get_next_endpoint rotates across accounts.
MAX_NUMBERED_KEYS = 9


def _clean_env_value(value: Optional[str]) -> Optional[str]:
    """Strip quotes/placeholders. Returns None for unset/placeholder values."""
    if not value:
        return None
    value = value.strip().strip('"').strip("'")
    if not value or value in ('null', 'None') or value.startswith('your_'):
        return None
    return value


def _numbered_env_values(env_var: str) -> List[Tuple[str, str]]:
    """[(name, value)] for VAR, VAR_2 .. VAR_9 — skips unset/placeholder slots.

    Lets the operator provision several accounts per provider (e.g. 3-4
    Helius keys) without touching the DB: HELIUS_API_KEY=..., HELIUS_API_KEY_2=...
    Fail-soft: zero extra vars set == exactly today's single-key behaviour.
    """
    out: List[Tuple[str, str]] = []
    for i in range(1, MAX_NUMBERED_KEYS + 1):
        name = env_var if i == 1 else f"{env_var}_{i}"
        value = _clean_env_value(os.getenv(name))
        if value:
            out.append((name, value))
    return out


class EndpointStatus(Enum):
    """Endpoint status enumeration"""
    ACTIVE = 'active'
    RATE_LIMITED = 'rate_limited'
    UNHEALTHY = 'unhealthy'
    DISABLED = 'disabled'


@dataclass
class Endpoint:
    """Represents a single RPC/API endpoint"""
    id: int
    provider_type: str
    name: str
    url: str
    api_key: Optional[str] = None
    status: EndpointStatus = EndpointStatus.ACTIVE
    is_enabled: bool = True
    priority: int = 100
    weight: int = 100
    rate_limit_until: Optional[datetime] = None
    rate_limit_count: int = 0
    last_rate_limit_at: Optional[datetime] = None
    last_success_at: Optional[datetime] = None
    last_failure_at: Optional[datetime] = None
    last_health_check_at: Optional[datetime] = None
    success_count: int = 0
    failure_count: int = 0
    avg_latency_ms: float = 0
    health_score: float = 100
    consecutive_failures: int = 0
    chain: Optional[str] = None
    supports_ws: bool = False
    ws_url: Optional[str] = None
    # Runtime demotion after errors. Kept apart from `priority`, which belongs
    # to the operator, and never persisted. It fades by itself, because an
    # endpoint that is no longer selected cannot earn it back by succeeding.
    _penalty: float = 0.0
    _penalty_at: float = 0.0

    PENALTY_DECAY_PER_MINUTE = 10.0
    MAX_PENALTY = 500.0
    # A dead endpoint gets one trial request after this long.
    UNHEALTHY_RETRY_SECONDS = 300.0

    @property
    def penalty(self) -> float:
        minutes = (time.monotonic() - self._penalty_at) / 60.0
        return max(0.0, self._penalty - minutes * self.PENALTY_DECAY_PER_MINUTE)

    def adjust_penalty(self, delta: float) -> None:
        self._penalty = min(self.MAX_PENALTY, max(0.0, self.penalty + delta))
        self._penalty_at = time.monotonic()

    @property
    def effective_priority(self) -> float:
        return self.priority + self.penalty

    @property
    def is_available(self) -> bool:
        return self.is_soft_usable and self.seconds_until_available <= 0

    @property
    def is_soft_usable(self) -> bool:
        """Enabled by the operator, whatever its current health."""
        return self.is_enabled and self.status != EndpointStatus.DISABLED

    @property
    def seconds_until_available(self) -> float:
        """Seconds left of a rate-limit cooldown or of a dead endpoint's rest."""
        now = _utcnow()
        until = None
        if self.status == EndpointStatus.RATE_LIMITED:
            until = _normalize_datetime(self.rate_limit_until)
        elif self.status == EndpointStatus.UNHEALTHY and self.consecutive_failures >= 10:
            last = _normalize_datetime(self.last_failure_at)
            until = last + timedelta(seconds=self.UNHEALTHY_RETRY_SECONDS) if last else None
        return max(0.0, (until - now).total_seconds()) if until else 0.0

    def get_effective_url(self) -> str:
        """URL to call. Helius wants its key in the query string, also when it is
        registered as a plain SOLANA_RPC. The other keyed APIs take theirs in a
        header, so their URL is left alone."""
        is_helius = (self.provider_type == 'HELIUS_API'
                     or 'helius' in (urlsplit(self.url).hostname or ''))
        if not is_helius or not self.api_key or 'api-key=' in self.url:
            return self.url
        sep = '&' if '?' in self.url else '?'
        return f"{self.url}{sep}api-key={self.api_key}"


@dataclass
class ProviderEndpoints:
    """Container for all endpoints of a specific provider type"""
    provider_type: str
    endpoints: List[Endpoint] = field(default_factory=list)
    last_selected_index: int = 0

    def get_available_endpoints(self) -> List[Endpoint]:
        """Get all available endpoints sorted by priority and health"""
        available = [e for e in self.endpoints if e.is_available]
        # Sort by priority (lower is better), then by health_score (higher is better)
        return sorted(available, key=lambda e: (e.effective_priority, -e.health_score))

    def get_next_endpoint(self) -> Optional[Endpoint]:
        """
        Get next available endpoint using weighted round-robin.

        If no endpoint is fully available (all are rate-limited / transiently
        unhealthy), fall back to the least-penalized soft-usable endpoint so
        callers never receive None when at least one recoverable endpoint exists.
        """
        available = self.get_available_endpoints()
        if not available:
            # Last-resort: pick the soft-usable endpoint with the soonest
            # rate-limit expiry rather than returning None and starving callers.
            return self._get_least_penalized_fallback()

        # Rotate through endpoints of equal configured priority. Ten points of
        # slack keep a small leftover penalty from splitting equals apart.
        best = available[0].effective_priority
        base = min(e.priority for e in available if e.effective_priority - best < 10)
        top_tier = [e for e in available
                    if e.effective_priority - best < 10 and e.priority == base]

        if len(top_tier) == 1:
            return top_tier[0]

        # Stable order within the tier: higher weight first, then by id so the
        # rotation is deterministic across calls.
        top_tier.sort(key=lambda e: (-e.weight, e.id))

        # Round-robin cursor advances every call; modulo the live tier size.
        idx = self.last_selected_index % len(top_tier)
        self.last_selected_index = (self.last_selected_index + 1) % max(1, len(top_tier))
        return top_tier[idx]

    def _get_least_penalized_fallback(self) -> Optional[Endpoint]:
        """
        When all endpoints are temporarily unavailable, return the one closest
        to recovery (smallest `seconds_until_available`).  Hard-disabled and
        permanently-unhealthy endpoints are excluded via `is_soft_usable`.
        """
        candidates = [e for e in self.endpoints if e.is_soft_usable]
        if not candidates:
            return None
        return min(candidates, key=lambda e: e.seconds_until_available)


class TokenBucket:
    """
    Async token-bucket rate limiter (FEATURE 2/3).

    Reusable, fail-soft pacing primitive shared via the PoolEngine so any
    module can space its outbound bursts instead of stampeding a single
    free-tier key. ``rate`` tokens are added per second up to ``capacity``;
    ``acquire()`` waits until a token is available, spreading an N-call burst
    over time rather than firing it all at once.

    Design notes:
    - Monotonic clock; immune to wall-clock jumps.
    - A single asyncio.Lock serialises refill+take so concurrent callers are
      naturally spaced (each waits its slice).
    - Conservative: never raises. A misuse (rate<=0) degrades to a no-op so a
      bad config can never wedge a module.
    """

    def __init__(self, rate: float, capacity: float):
        self.rate = max(0.0, float(rate))
        self.capacity = max(1.0, float(capacity))
        self._tokens = self.capacity
        self._last = time.monotonic()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last = now

    async def acquire(self, tokens: float = 1.0) -> None:
        """Block until ``tokens`` are available, then consume them."""
        if self.rate <= 0:
            return  # no-op limiter (disabled by config)
        tokens = min(tokens, self.capacity)
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                deficit = tokens - self._tokens
                wait = deficit / self.rate if self.rate > 0 else 0.05
            # Sleep OUTSIDE the lock so other callers can refill-check too;
            # the lock-reacquire on the next loop re-serialises the take.
            await asyncio.sleep(max(0.001, wait))


class PoolEngine:
    """
    Centralized RPC/API Pool Engine

    Manages all RPC and API endpoints with health tracking,
    rate limit handling, and smart selection.
    """

    _instance: Optional['PoolEngine'] = None
    _lock = asyncio.Lock()

    def __init__(self):
        self.db_pool = None
        self.providers: Dict[str, ProviderEndpoints] = {}
        self.initialized = False
        self._health_check_task: Optional[asyncio.Task] = None
        self._health_check_interval = 3600  # 1 hour
        self._env_fallback_used = False
        self._last_db_sync = None
        self._reload_interval = 120  # picks up dashboard edits made in another process

        self._endpoint_cache: Dict[str, Endpoint] = {}  # url -> endpoint
        self._last_success_persist: Dict[int, datetime] = {}
        # (endpoint id, module, success, error type) -> [count, latency sum,
        # latency samples, last error message]; written out every flush.
        self._usage: Dict[tuple, list] = {}
        # Rate limit backoff settings
        self._default_rate_limit_duration = 300  # 5 minutes
        self._max_consecutive_failures = 10

        # BUG 1 — rate-limit log-storm control.
        # Track which endpoints are CURRENTLY in the logged rate-limited state
        # so we emit exactly ONE concise WARNING per state transition (entered
        # rate-limit / recovered) instead of one line per 429 from three
        # loggers. Repeats within the window are demoted to DEBUG.
        # key = endpoint id; value = monotonic ts of last WARNING emitted.
        self._rl_logged_state: Dict[int, bool] = {}
        self._rl_last_warn_ts: Dict[int, float] = {}
        self._rl_suppressed_count: Dict[int, int] = {}
        self._starved_warned: Dict[str, float] = {}
        self._hourly_warned: Dict[str, float] = {}
        self._rl_warn_throttle_s = 60.0  # re-WARN at most once per endpoint/min

        # FEATURE 2/3 — per-provider outbound pacing (token bucket).
        # Reusable async rate limiters keyed by provider_type so any module
        # can space its bursts instead of stampeding a free-tier key. Lazily
        # created on first acquire(); conservative Helius-free-tier defaults.
        self._rate_limiters: Dict[str, 'TokenBucket'] = {}
        self._default_rps = 8.0   # ~8 req/s — under Helius free ~10 req/s
        self._default_burst = 8

        # Wave-F5 — env-fallback rotation cursors for get_api_key() so even
        # a DB-less bootstrap round-robins through numbered env keys.
        self._env_key_cursors: Dict[str, int] = {}

        # Wave-F7 — governor status flush (per-module consumption rows for
        # the dashboard, since each module is its own process).
        self._governor_flush_task: Optional[asyncio.Task] = None
        self._governor_flush_interval = 30  # seconds

        logger.info("PoolEngine initialized (not yet connected)")

    @classmethod
    async def get_instance(cls) -> 'PoolEngine':
        """Get singleton instance of PoolEngine"""
        if cls._instance is None:
            async with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def get_instance_sync(cls) -> 'PoolEngine':
        """Get singleton instance synchronously (for startup)"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    async def initialize(self, db_pool=None) -> bool:
        """
        Initialize the pool engine

        Args:
            db_pool: Database connection pool (optional, will use .env fallback if None)

        Returns:
            bool: True if initialization successful
        """
        try:
            self.db_pool = db_pool
            start_heartbeat()

            if db_pool:
                # Try to load from database
                success = await self._load_from_database()
                if success and self._has_endpoints():
                    logger.info(f"Loaded {self._count_endpoints()} endpoints from database")
                    # Multi-key bootstrap: register any numbered API keys the
                    # operator added to secrets/.env since the pool was seeded.
                    try:
                        await self._load_keys_from_secrets()
                    except Exception as e:
                        logger.debug(f"secrets key probe skipped: {e}")
                    self.initialized = True
                    self._start_health_check_task()
                    return True

            # Fall back to .env
            logger.info("Database empty or unavailable, loading from .env")
            await self._load_from_env()
            self._env_fallback_used = True
            self.initialized = True

            # Seed database if pool is available
            if db_pool and self._has_endpoints():
                await self._seed_database()

            # Multi-key bootstrap: DB-stored encrypted keys (fail-soft).
            try:
                await self._load_keys_from_secrets()
            except Exception as e:
                logger.debug(f"secrets key probe skipped: {e}")

            self._start_health_check_task()
            return True

        except Exception as e:
            logger.error(f"Failed to initialize PoolEngine: {e}", exc_info=True)
            # Try .env fallback as last resort
            try:
                await self._load_from_env()
                self._env_fallback_used = True
                self.initialized = True
                return True
            except Exception as fallback_error:
                logger.error(f"Even .env fallback failed: {fallback_error}")
                return False

    async def _load_from_database(self) -> bool:
        """Load endpoints from database"""
        if not self.db_pool:
            return False

        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT id, endpoint_type, provider_type, name, url, api_key,
                           status, is_enabled, priority, weight,
                           rate_limit_until, last_success_at, last_failure_at,
                           success_count, failure_count, avg_latency_ms,
                           health_score, consecutive_failures, chain,
                           supports_ws, ws_url
                    FROM rpc_api_pool
                    WHERE is_enabled = TRUE
                    ORDER BY provider_type, priority
                """)

        except Exception as e:
            logger.error(f"Failed to load from database: {e}")
            return False

        # Build the new tables aside and swap them in, so that a reload drops
        # deleted rows, never duplicates, and is invisible to other tasks.
        old = {e.id: e for p in self.providers.values() for e in p.endpoints}
        providers: Dict[str, ProviderEndpoints] = {}
        cache: Dict[str, Endpoint] = {}
        for row in rows:
            try:
                endpoint = self._endpoint_from_row(row, old.get(row['id']))
            except Exception as e:
                logger.error("Skipping unusable rpc_api_pool row %s: %s", row['id'], e)
                continue
            group = providers.setdefault(
                endpoint.provider_type, ProviderEndpoints(provider_type=endpoint.provider_type))
            group.endpoints.append(endpoint)
            cache[endpoint.url] = endpoint
        for name, group in providers.items():
            if name in self.providers:
                group.last_selected_index = self.providers[name].last_selected_index
        self.providers, self._endpoint_cache = providers, cache
        self._dedup_endpoints_by_key()
        self._last_db_sync = _utcnow()
        return bool(rows)

    @staticmethod
    def _endpoint_from_row(row, known: Optional[Endpoint]) -> Endpoint:
        """Endpoint for a DB row. `known` is the same endpoint already held by
        this process; its health is fresher than the shared row, but the
        identity and priority always come from the row."""
        endpoint = Endpoint(
            id=row['id'], provider_type=row['provider_type'], name=row['name'],
            url=row['url'], api_key=row['api_key'], is_enabled=row['is_enabled'],
            priority=100 if row['priority'] is None else row['priority'], weight=row['weight'] or 100,
            chain=row['chain'], supports_ws=bool(row['supports_ws']), ws_url=row['ws_url'],
            status=EndpointStatus(row['status'] or 'active'),
            rate_limit_until=_normalize_datetime(row['rate_limit_until']),
            last_success_at=_normalize_datetime(row['last_success_at']),
            last_failure_at=_normalize_datetime(row['last_failure_at']),
            success_count=row['success_count'] or 0,
            failure_count=row['failure_count'] or 0,
            avg_latency_ms=float(row['avg_latency_ms'] or 0),
            health_score=float(row['health_score'] if row['health_score'] is not None else 100),
            consecutive_failures=row['consecutive_failures'] or 0,
        )
        if known is not None and (known.url, known.api_key) == (endpoint.url, endpoint.api_key):
            for attr in ('_penalty', '_penalty_at', 'rate_limit_count', 'last_rate_limit_at',
                         'last_success_at', 'last_failure_at', 'success_count', 'failure_count',
                         'avg_latency_ms', 'health_score', 'consecutive_failures'):
                setattr(endpoint, attr, getattr(known, attr))
            if endpoint.status != EndpointStatus.DISABLED:
                endpoint.status = known.status
                endpoint.rate_limit_until = known.rate_limit_until
                # A sibling process may have hit the account limit more recently.
                shared = _normalize_datetime(row['rate_limit_until'])
                if row['status'] == 'rate_limited' and shared and shared > _utcnow() and (
                        known.rate_limit_until is None or shared > known.rate_limit_until):
                    endpoint.status = EndpointStatus.RATE_LIMITED
                    endpoint.rate_limit_until = shared
        return endpoint

    async def _load_from_env(self) -> None:
        """Load endpoints from environment variables as fallback"""
        logger.info("Loading RPC/API endpoints from .env")

        # Mapping of env vars to provider types
        env_mappings = {
            # EVM RPC URLs (comma-separated)
            'ETHEREUM_RPC_URLS': ('ETHEREUM_RPC', 'ethereum'),
            'BSC_RPC_URLS': ('BSC_RPC', 'bsc'),
            'POLYGON_RPC_URLS': ('POLYGON_RPC', 'polygon'),
            'ARBITRUM_RPC_URLS': ('ARBITRUM_RPC', 'arbitrum'),
            'BASE_RPC_URLS': ('BASE_RPC', 'base'),
            'MONAD_RPC_URLS': ('MONAD_RPC', 'monad'),
            'PULSECHAIN_RPC_URLS': ('PULSECHAIN_RPC', 'pulsechain'),
            'FANTOM_RPC_URLS': ('FANTOM_RPC', 'fantom'),
            'CRONOS_RPC_URLS': ('CRONOS_RPC', 'cronos'),
            'AVALANCHE_RPC_URLS': ('AVALANCHE_RPC', 'avalanche'),
            # Solana RPC URLs
            'SOLANA_RPC_URLS': ('SOLANA_RPC', 'solana'),
            'SOLANA_BACKUP_RPCS': ('SOLANA_RPC', 'solana'),
        }

        # Single RPC URL mappings
        single_rpc_mappings = {
            'ETHEREUM_RPC_URL': ('ETHEREUM_RPC', 'ethereum'),
            'WEB3_PROVIDER_URL': ('ETHEREUM_RPC', 'ethereum'),
            'WEB3_BACKUP_PROVIDER_1': ('ETHEREUM_RPC', 'ethereum'),
            'WEB3_BACKUP_PROVIDER_2': ('ETHEREUM_RPC', 'ethereum'),
            'BSC_RPC_URL': ('BSC_RPC', 'bsc'),
            'POLYGON_RPC_URL': ('POLYGON_RPC', 'polygon'),
            'ARBITRUM_RPC_URL': ('ARBITRUM_RPC', 'arbitrum'),
            'BASE_RPC_URL': ('BASE_RPC', 'base'),
            'MONAD_RPC_URL': ('MONAD_RPC', 'monad'),
            'PULSECHAIN_RPC_URL': ('PULSECHAIN_RPC', 'pulsechain'),
            'FANTOM_RPC_URL': ('FANTOM_RPC', 'fantom'),
            'CRONOS_RPC_URL': ('CRONOS_RPC', 'cronos'),
            'AVALANCHE_RPC_URL': ('AVALANCHE_RPC', 'avalanche'),
            'SOLANA_RPC_URL': ('SOLANA_RPC', 'solana'),
        }

        # WebSocket mappings
        ws_mappings = {
            'SOLANA_WS_URL': ('SOLANA_WS', 'solana'),
        }

        # API mappings — every var also supports numbered _2.._9 variants,
        # one Endpoint per key at EQUAL priority (round-robin rotation).
        api_mappings = {
            'GOPLUS_API_KEY': ('GOPLUS_API', None, 'https://api.gopluslabs.io'),
            '1INCH_API_KEY': ('1INCH_API', None, 'https://api.1inch.io'),
            'HELIUS_API_KEY': ('HELIUS_API', 'solana', None),  # URL built from key
            'ETHERSCAN_API_KEY': ('ETHERSCAN_API', 'ethereum', 'https://api.etherscan.io'),
            'JUPITER_API_KEY': ('JUPITER_API', 'solana', None),  # Uses JUPITER_API_URL
            'BIRDEYE_API_KEY': ('BIRDEYE_API', 'solana', 'https://public-api.birdeye.so'),
        }

        endpoint_id = 0

        # Load comma-separated RPC URLs
        for env_var, (provider_type, chain) in env_mappings.items():
            value = os.getenv(env_var, '')
            if value:
                urls = [url.strip().strip('"').strip("'") for url in value.split(',') if url.strip()]
                for i, url in enumerate(urls):
                    if url and url not in ('null', 'None', ''):
                        endpoint_id += 1
                        endpoint = Endpoint(
                            id=endpoint_id,
                            provider_type=provider_type,
                            name=f"{provider_type} #{i+1}",
                            url=url,
                            chain=chain,
                            priority=100 + i  # Later URLs have lower priority
                        )
                        self._add_endpoint(endpoint)
                        self._endpoint_cache[url] = endpoint

        # Load single RPC URLs (numbered variants: ETHEREUM_RPC_URL_2 .. _9
        # register as equal-priority siblings so rotation spreads load).
        for env_var, (provider_type, chain) in single_rpc_mappings.items():
            base_priority = 50 if 'PROVIDER' in env_var or 'BACKUP' not in env_var else 150
            for name, value in _numbered_env_values(env_var):
                # Check if already added
                if value not in self._endpoint_cache:
                    endpoint_id += 1
                    endpoint = Endpoint(
                        id=endpoint_id,
                        provider_type=provider_type,
                        name=name,
                        url=value,
                        chain=chain,
                        priority=base_priority
                    )
                    self._add_endpoint(endpoint)
                    self._endpoint_cache[value] = endpoint

        # Load WebSocket URLs (numbered variants supported: SOLANA_WS_URL_2 ...)
        for env_var, (provider_type, chain) in ws_mappings.items():
            for name, value in _numbered_env_values(env_var):
                if value in self._endpoint_cache:
                    continue
                endpoint_id += 1
                endpoint = Endpoint(
                    id=endpoint_id,
                    provider_type=provider_type,
                    name=name,
                    url=value,
                    chain=chain,
                    supports_ws=True
                )
                self._add_endpoint(endpoint)
                self._endpoint_cache[value] = endpoint

        # Load APIs — numbered variants (HELIUS_API_KEY_2 ...) each become
        # their own Endpoint at equal priority so get_next_endpoint round-robins
        # across accounts instead of pinning one key for the process lifetime.
        for env_var, (provider_type, chain, base_url) in api_mappings.items():
            for slot, (name, api_key) in enumerate(_numbered_env_values(env_var), start=1):
                if self._has_api_key(provider_type, api_key):
                    continue  # same key pasted into two slots
                endpoint_id += 1
                url = self._api_url_for_key(provider_type, api_key, slot, base_url)
                endpoint = Endpoint(
                    id=endpoint_id,
                    provider_type=provider_type,
                    name=name,
                    url=url,
                    api_key=api_key,
                    chain=chain
                )
                self._add_endpoint(endpoint)
                if url:
                    self._endpoint_cache[url] = endpoint

        # Wave-F6 RC-1: same-account dedup + distinct-key visibility for the
        # .env bootstrap path (numbered vars can repeat one key too).
        self._dedup_endpoints_by_key()

        logger.info(f"Loaded {self._count_endpoints()} endpoints from .env")

    async def _seed_database(self) -> None:
        """Seed database with endpoints loaded from .env"""
        if not self.db_pool:
            return

        try:
            async with self.db_pool.acquire() as conn:
                for provider_type, provider_endpoints in self.providers.items():
                    for endpoint in provider_endpoints.endpoints:
                        await conn.execute("""
                            INSERT INTO rpc_api_pool (
                                endpoint_type, provider_type, name, url, api_key,
                                status, is_enabled, priority, weight, chain,
                                supports_ws, ws_url
                            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                            ON CONFLICT (provider_type, url) DO NOTHING
                        """,
                            'rpc' if 'RPC' in provider_type else ('ws' if 'WS' in provider_type else 'api'),
                            endpoint.provider_type,
                            endpoint.name,
                            endpoint.url,
                            endpoint.api_key,
                            endpoint.status.value,
                            endpoint.is_enabled,
                            endpoint.priority,
                            endpoint.weight,
                            endpoint.chain,
                            endpoint.supports_ws,
                            endpoint.ws_url
                        )

            logger.info("Seeded database with endpoints from .env")

        except Exception as e:
            logger.error(f"Failed to seed database: {e}")

    def _add_endpoint(self, endpoint: Endpoint) -> None:
        """Add endpoint to internal storage"""
        if endpoint.provider_type not in self.providers:
            self.providers[endpoint.provider_type] = ProviderEndpoints(
                provider_type=endpoint.provider_type
            )
        self.providers[endpoint.provider_type].endpoints.append(endpoint)

    def _has_api_key(self, provider_type: str, api_key: str) -> bool:
        """True if this key is already registered for provider_type — either
        in the api_key column OR embedded in the endpoint URL (?api-key=...).

        Wave-F6 RC-1: the URL check matters for DB-seeded rows (e.g. Helius
        'SOL #1..#3' Solana-RPC rows registered under HELIUS_API) whose key
        lives only in the URL with api_key=NULL. Without it the SAME account
        registered again under a new name and masqueraded as extra quota —
        five endpoint names round-robining one free-tier bucket."""
        provider = self.providers.get(provider_type)
        if not provider:
            return False
        return any(
            e.api_key == api_key or self._extract_api_key(e) == api_key
            for e in provider.endpoints
        )

    # Providers whose endpoints embed a per-ACCOUNT api key (api_key column
    # or key-in-URL). N endpoint names over 1 key share ONE upstream quota
    # bucket, so duplicates are collapsed to a single logical endpoint.
    _KEY_DEDUP_PROVIDERS = ('HELIUS_API',)

    def _dedup_endpoints_by_key(self) -> None:
        """Collapse same-account duplicate endpoints and log the DISTINCT
        account count per provider (Wave-F6 RC-1, docs/agents/wave-f6/
        01_rate_limiting.md).

        Root cause this closes: five 'HELIUS_API' endpoint names (env key,
        secrets key, DB-seeded 'SOL #1..#3' / 'Helius API #5' rows) all
        embedded the SAME account key, so round-robin 'rotation' spread one
        free-tier quota across five names — no extra capacity, and the
        starved-fallback path fired on every name in turn. This pass keeps
        the FIRST endpoint per distinct key (list order = DB priority order),
        drops the rest from rotation (in-memory only — DB rows are never
        deleted or disabled), and re-points the dropped URLs in the endpoint
        cache at the kept sibling so report_success / report_rate_limit
        consolidate onto one logical endpoint.

        The startup log line makes the account count impossible to miss:
        'HELIUS_API: 1 distinct key across 5 endpoint name(s)' — until the
        operator adds real HELIUS_API_KEY_2..N accounts, that number staying
        at 1 is the whole story. Honesty fix only: it does NOT reduce load
        by itself.
        """
        for provider_type in self._KEY_DEDUP_PROVIDERS:
            provider = self.providers.get(provider_type)
            if not provider or not provider.endpoints:
                continue
            seen: Dict[str, Endpoint] = {}
            kept: List[Endpoint] = []
            dropped: List[Endpoint] = []
            keyed_names = 0
            for ep in provider.endpoints:
                fp = self._extract_api_key(ep)
                if not fp:
                    # Keyless endpoint — nothing to dedup on; keep as-is.
                    kept.append(ep)
                    continue
                keyed_names += 1
                if fp in seen:
                    dropped.append(ep)
                    if ep.url:
                        self._endpoint_cache[ep.url] = seen[fp]
                else:
                    seen[fp] = ep
                    kept.append(ep)
            n_keys = len(seen)
            if dropped:
                provider.endpoints = kept
                provider.last_selected_index = 0
                dropped_names = ', '.join(e.name for e in dropped)
                logger.warning(
                    f"{provider_type}: {n_keys} distinct key(s) across "
                    f"{keyed_names} endpoint name(s) — collapsed "
                    f"{len(dropped)} duplicate name(s) sharing the same "
                    f"account ({dropped_names}). Rotation across one key is "
                    f"a no-op; add DISTINCT accounts (HELIUS_API_KEY_2..) "
                    f"for real quota headroom."
                )
            elif keyed_names:
                logger.info(
                    f"{provider_type}: {n_keys} distinct key(s) across "
                    f"{keyed_names} endpoint name(s)"
                )

    @staticmethod
    def _api_url_for_key(provider_type: str, api_key: str, slot: int,
                         base_url: Optional[str]) -> str:
        """Endpoint URL for an API key. rpc_api_pool has UNIQUE(provider_type,
        url), so keys sharing one base URL (Etherscan/Birdeye slot 2+) get a
        harmless ?key_slot=N tag the upstream API ignores. Helius URLs embed
        the key and are naturally unique; slot 1 keeps today's bare URL so
        existing DB rows/seeds keep matching."""
        if provider_type == 'HELIUS_API':
            return f"https://mainnet.helius-rpc.com/?api-key={api_key}"
        if provider_type == 'JUPITER_API':
            url = os.getenv('JUPITER_API_URL', 'https://lite-api.jup.ag')
        else:
            url = base_url or ''
        if slot > 1 and url:
            sep = '&' if '?' in url else '?'
            url = f"{url}{sep}key_slot={slot}"
        return url

    def _next_local_id(self) -> int:
        """Next synthetic endpoint id for DB-less operation."""
        ids = [e.id for p in self.providers.values() for e in p.endpoints]
        return (max(ids) + 1) if ids else 1

    # API-key secrets probed at initialize(): base name + _2.._9 variants.
    # Keys can live Fernet-encrypted in the secure_credentials DB table
    # instead of .env (secrets_manager get_async also falls back to env).
    _SECRET_API_KEY_MAP = {
        'HELIUS_API_KEY': ('HELIUS_API', 'solana', None),
        'ETHERSCAN_API_KEY': ('ETHERSCAN_API', 'ethereum', 'https://api.etherscan.io'),
        'BIRDEYE_API_KEY': ('BIRDEYE_API', 'solana', 'https://public-api.birdeye.so'),
        'GOPLUS_API_KEY': ('GOPLUS_API', None, 'https://api.gopluslabs.io'),
        '1INCH_API_KEY': ('1INCH_API', None, 'https://api.1inch.io'),
    }

    async def _load_keys_from_secrets(self) -> int:
        """Probe the secrets manager for numbered API keys and register any
        endpoint not already known (from DB or env). Idempotent + fail-soft:
        import failure, no DB, decryption failure or zero keys == no-op, so
        behaviour without extra keys is exactly today's.

        Returns the number of endpoints added.
        """
        try:
            from security.secrets_manager import secrets
        except Exception:
            return 0
        try:
            # Idempotent re-init is safe (Wave-13); ensures the DB-backed
            # encrypted-credentials path is available before we probe.
            if self.db_pool is not None and getattr(secrets, '_db_pool', None) is None:
                secrets.initialize(self.db_pool)
        except Exception as e:
            logger.debug(f"secrets re-init skipped: {e}")

        added = 0
        for env_var, (provider_type, chain, base_url) in self._SECRET_API_KEY_MAP.items():
            for slot in range(1, MAX_NUMBERED_KEYS + 1):
                name = env_var if slot == 1 else f"{env_var}_{slot}"
                try:
                    value = _clean_env_value(
                        await secrets.get_async(name, log_access=False)
                    )
                except Exception:
                    value = None
                if not value or self._has_api_key(provider_type, value):
                    continue
                url = self._api_url_for_key(provider_type, value, slot, base_url)
                if url and url in self._endpoint_cache:
                    continue
                endpoint_id = await self._insert_endpoint_row(
                    provider_type, name, url, value, chain
                )
                if endpoint_id is None:
                    continue
                endpoint = Endpoint(
                    id=endpoint_id,
                    provider_type=provider_type,
                    name=name,
                    url=url,
                    api_key=value,
                    chain=chain
                )
                self._add_endpoint(endpoint)
                if url:
                    self._endpoint_cache[url] = endpoint
                added += 1
        if added:
            logger.info(f"Registered {added} API-key endpoint(s) from secrets manager")
            # Wave-F6 RC-1: re-run same-account dedup — a secrets key equal
            # to one already embedded in a DB-row URL must not register as a
            # second name over the same quota bucket. (The improved
            # _has_api_key already skips these; this is belt-and-braces and
            # refreshes the distinct-key startup log.)
            self._dedup_endpoints_by_key()
        return added

    async def _insert_endpoint_row(
        self, provider_type: str, name: str, url: str,
        api_key: Optional[str], chain: Optional[str]
    ) -> Optional[int]:
        """Idempotent insert into rpc_api_pool; returns the new row id.
        Returns None when the row already exists (e.g. operator-disabled —
        we respect that and do NOT resurrect it in memory). Without a DB
        pool, hands back a synthetic in-memory id."""
        if not self.db_pool:
            return self._next_local_id()
        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow("""
                    INSERT INTO rpc_api_pool (
                        endpoint_type, provider_type, name, url, api_key,
                        status, is_enabled, priority, weight, chain
                    ) VALUES ($1, $2, $3, $4, $5, 'active', TRUE, 100, 100, $6)
                    ON CONFLICT (provider_type, url) DO NOTHING
                    RETURNING id
                """,
                    'rpc' if 'RPC' in provider_type else ('ws' if 'WS' in provider_type else 'api'),
                    provider_type, name, url, api_key, chain
                )
                return row['id'] if row else None
        except Exception as e:
            logger.debug(f"secret-key endpoint insert failed ({name}): {e}")
            return self._next_local_id()

    def _has_endpoints(self) -> bool:
        """Check if any endpoints are loaded"""
        return any(len(p.endpoints) > 0 for p in self.providers.values())

    def _count_endpoints(self) -> int:
        """Count total endpoints"""
        return sum(len(p.endpoints) for p in self.providers.values())

    # --- Public API - Endpoint Selection

    async def get_endpoint(self, provider_type: str, module: str = None,
                           priority: str = None, method: str = None) -> Optional[str]:
        """
        Get the best available endpoint URL for a provider type

        Wave-F7: the call is attributed to the calling module (contextvar /
        process inference / ``module=``) and paced by that module's OWN
        adaptive governor rate — a module that re-resolves per request is
        automatically slowed when it spams, without touching anyone else.
        Modules that resolve once and reuse the URL are still attributed via
        report_success/report_rate_limit. Pacing waits are capped; fail-soft.

        Args:
            provider_type: Type of provider (e.g., 'ETHEREUM_RPC', 'SOLANA_RPC')
            module: optional calling-module override (defaults to contextvar)
            priority: 'execution'/'quote' for the reserved execution share
            method: upstream method name (selects governor credit cost)

        Returns:
            str: Best available endpoint URL, or None if none available
        """
        await self._governor_pace(provider_type, module, priority, method)
        if not self.initialized:
            logger.warning("PoolEngine not initialized, using .env fallback")
            return self._get_env_fallback(provider_type)

        provider = self.providers.get(provider_type)
        if not provider:
            self._warn_hourly(f"No endpoints for provider type: {provider_type}")
            return self._get_env_fallback(provider_type)

        endpoint = provider.get_next_endpoint()
        if not endpoint:
            self._warn_hourly(f"Every endpoint for {provider_type} is disabled")
            return self._get_env_fallback(provider_type)

        if not endpoint.is_available:
            secs = endpoint.seconds_until_available
            if self._is_execution(priority, method):
                alternative = self._execution_alternative(provider_type)
                if alternative:
                    return alternative
                # Nothing else exists. Handing this out can fail with a 429,
                # but refusing would block an exit from an open position.
                logger.error(
                    f"EXECUTION call on {provider_type}: every endpoint is cooling down, "
                    f"trying '{endpoint.name}' anyway ({secs:.0f}s left)")
            else:
                self._warn_starved(provider_type, endpoint, secs)

        return endpoint.get_effective_url()

    @staticmethod
    def _is_execution(priority: Optional[str], method: Optional[str]) -> bool:
        gov = _get_governor() if _get_governor else None
        if gov is not None:
            return gov._is_execution(priority, method)
        return str(priority or '').lower() in ('execution', 'quote')

    # Provider types that serve the same chain's JSON-RPC.
    _EXECUTION_SIBLINGS = {'SOLANA_RPC': 'HELIUS_API', 'HELIUS_API': 'SOLANA_RPC'}

    def _execution_alternative(self, provider_type: str) -> Optional[str]:
        """An endpoint for the same chain that is not cooling down, or None."""
        sibling = self.providers.get(self._EXECUTION_SIBLINGS.get(provider_type, ''))
        if sibling:
            available = sibling.get_available_endpoints()
            if available:
                return available[0].get_effective_url()
        env_url = self._get_env_fallback(provider_type)
        if env_url and env_url.startswith('http') and self._find_endpoint(provider_type, env_url) is None:
            return env_url
        return None

    def _warn_hourly(self, message: str) -> None:
        now = time.monotonic()
        if now - self._hourly_warned.get(message, float('-inf')) >= 3600:
            self._hourly_warned[message] = now
            logger.warning(message)

    def _warn_starved(self, provider_type: str, endpoint: Endpoint, secs: float) -> None:
        now = time.monotonic()
        if now - self._starved_warned.get(provider_type, float('-inf')) < self._rl_warn_throttle_s:
            return
        self._starved_warned[provider_type] = now
        logger.warning(
            f"All {provider_type} endpoints are cooling down; using '{endpoint.name}' "
            f"({secs:.0f}s left). Add accounts or lower this module's request rate.")

    async def get_all_endpoints(self, provider_type: str) -> List[str]:
        """
        Get all available endpoint URLs for a provider type

        Args:
            provider_type: Type of provider

        Returns:
            List[str]: All available endpoint URLs
        """
        if not self.initialized:
            return []

        provider = self.providers.get(provider_type)
        if not provider:
            return []

        available = provider.get_available_endpoints()
        return [e.get_effective_url() for e in available]

    async def get_endpoint_with_fallbacks(self, provider_type: str, max_fallbacks: int = 3) -> List[str]:
        """
        Get endpoint with fallback options

        Args:
            provider_type: Type of provider
            max_fallbacks: Maximum number of fallback endpoints

        Returns:
            List[str]: List of endpoint URLs (primary + fallbacks)
        """
        endpoints = await self.get_all_endpoints(provider_type)
        return endpoints[:max_fallbacks] if endpoints else []

    # --- Public API - Rotated API keys (Wave-F5 multi-key)

    def _select_endpoint(self, provider_type: str) -> Optional[Endpoint]:
        """Rotated healthy endpoint (same policy as get_endpoint, object form)."""
        provider = self.providers.get(provider_type)
        if not provider:
            return None
        return provider.get_next_endpoint()

    @staticmethod
    def _extract_api_key(endpoint: Endpoint) -> Optional[str]:
        """API key for an endpoint: the api_key column, else parsed from a
        key-in-URL style endpoint (Helius ?api-key=...)."""
        if endpoint.api_key:
            return endpoint.api_key
        if endpoint.url and 'api-key=' in endpoint.url:
            try:
                import urllib.parse as _up
                qs = _up.parse_qs(_up.urlparse(endpoint.url).query)
                return (qs.get('api-key') or qs.get('apikey') or [None])[0]
            except Exception:
                return None
        return None

    async def get_api_key(self, provider_type: str, module: str = None,
                          priority: str = None, method: str = None) -> Optional[Tuple[str, int]]:
        """
        CURRENT rotated healthy API key for a provider type.

        Consumers should call this per call-batch (not once at init) so a
        429-cooled key rotates out and sibling accounts share the load, then
        report the outcome via report_key_success / report_key_rate_limit /
        report_key_failure using the returned endpoint id.

        Wave-F7: paced + attributed per (module, provider) via the governor —
        same contract as get_endpoint (capped wait, fail-soft).

        Returns:
            (api_key, endpoint_id) or None. endpoint_id -1 means the key came
            from the .env fallback (reports against it are no-ops).
        """
        await self._governor_pace(provider_type, module, priority, method)
        if self.initialized:
            endpoint = self._select_endpoint(provider_type)
            if endpoint:
                key = self._extract_api_key(endpoint)
                if key:
                    return (key, endpoint.id)
        # .env fallback — rotate through numbered vars so even DB-less
        # bootstrap spreads load across configured keys.
        env_var = {
            'HELIUS_API': 'HELIUS_API_KEY',
            'ETHERSCAN_API': 'ETHERSCAN_API_KEY',
            'BIRDEYE_API': 'BIRDEYE_API_KEY',
            'GOPLUS_API': 'GOPLUS_API_KEY',
            '1INCH_API': '1INCH_API_KEY',
            'JUPITER_API': 'JUPITER_API_KEY',
        }.get(provider_type)
        if not env_var:
            return None
        values = [v for _, v in _numbered_env_values(env_var)]
        if not values:
            return None
        cursor = self._env_key_cursors.get(provider_type, 0)
        self._env_key_cursors[provider_type] = (cursor + 1) % len(values)
        return (values[cursor % len(values)], -1)

    def _find_endpoint_by_ref(self, ref) -> Optional[Endpoint]:
        """Resolve an endpoint by id (int), api key or URL (str)."""
        if ref is None:
            return None
        if isinstance(ref, int):
            if ref < 0:
                return None  # env-fallback sentinel
            for provider in self.providers.values():
                for ep in provider.endpoints:
                    if ep.id == ref:
                        return ep
            return None
        if isinstance(ref, str):
            ep = self._endpoint_cache.get(ref)
            if ep:
                return ep
            for provider in self.providers.values():
                for ep in provider.endpoints:
                    if ep.api_key == ref or ep.url == ref or self._extract_api_key(ep) == ref:
                        return ep
        return None

    async def report_key_success(self, ref, latency_ms: int = None) -> None:
        """report_success by endpoint id / api key (from get_api_key)."""
        endpoint = self._find_endpoint_by_ref(ref)
        if endpoint:
            await self.report_success(endpoint.provider_type, endpoint.url, latency_ms)

    async def report_key_rate_limit(self, ref, duration_seconds: int = None,
                                    error_message: str = None) -> None:
        """report_rate_limit by endpoint id / api key. Cools THIS key so the
        next get_api_key returns a sibling account. No-op for env-fallback
        sentinel (-1) or unknown refs — fail-soft."""
        endpoint = self._find_endpoint_by_ref(ref)
        if endpoint:
            await self.report_rate_limit(
                endpoint.provider_type, endpoint.url, duration_seconds, error_message
            )

    async def report_key_failure(self, ref, error_type: str = None,
                                 error_message: str = None) -> None:
        """report_failure by endpoint id / api key."""
        endpoint = self._find_endpoint_by_ref(ref)
        if endpoint:
            await self.report_failure(
                endpoint.provider_type, endpoint.url, error_type, error_message
            )

    # --- Public API - Outbound Pacing (FEATURE 2/3)

    def configure_rate_limiter(
        self, provider_type: str, rps: float, burst: Optional[float] = None
    ) -> None:
        """
        Configure (or reconfigure) the per-provider token-bucket limiter.

        Any module that fans out many calls to one provider (e.g. COPY polling
        33 Solana wallets through HELIUS_API) should call this once with a
        rate suited to that provider's free-tier ceiling, then await
        ``acquire_rate_limit(provider_type)`` before each outbound request.

        Fail-soft: invalid input is clamped, never raised.
        """
        try:
            rps = max(0.0, float(rps))
            cap = float(burst) if burst is not None else max(1.0, rps)
            existing = self._rate_limiters.get(provider_type)
            if existing is None:
                self._rate_limiters[provider_type] = TokenBucket(rps, cap)
            else:
                # Reconfigure in place so live tokens aren't reset to full.
                existing.rate = rps
                existing.capacity = max(1.0, cap)
            # Wave-F7 — the configured rate is also the governor's provider
            # CEILING: per-module AIMD rates recover up to (never beyond) it.
            gov = self._governor()
            if gov:
                gov.set_provider_ceiling(provider_type, rps, cap)
            logger.debug(
                f"Rate limiter configured: {provider_type} -> {rps:.1f} req/s (burst {cap:.0f})"
            )
        except Exception as e:
            logger.debug(f"configure_rate_limiter({provider_type}) ignored: {e}")

    async def acquire_rate_limit(
        self, provider_type: str, tokens: float = 1.0,
        module: str = None, priority: str = None, method: str = None,
    ) -> None:
        """
        Wait for outbound capacity on ``provider_type`` before a request.

        Wave-F7: routed through the per-(module, provider) GOVERNOR — the
        calling module (contextvar / process inference, or the optional
        ``module=`` kwarg) gets its OWN adaptive AIMD rate, so one spamming
        module no longer drains a shared bucket for everyone. ``priority=
        'execution'`` (or an execution-class ``method``) draws from the
        reserved execution share and is never starved by scans. ``method``
        also selects the credit cost (Helius enhanced-tx=100 vs getHealth=1).

        Fail-soft: any governor problem falls back to the legacy shared
        per-provider TokenBucket. Never raises.
        """
        gov = self._governor()
        if gov is not None and gov.enabled:
            try:
                await gov.acquire(
                    provider_type, module=module, priority=priority,
                    method=method, tokens=(tokens if tokens != 1.0 else None),
                )
                return
            except Exception as e:
                logger.debug(f"governor acquire({provider_type}) fell back: {e}")
        # Legacy shared limiter (governor disabled or unavailable).
        try:
            limiter = self._rate_limiters.get(provider_type)
            if limiter is None:
                limiter = TokenBucket(self._default_rps, self._default_burst)
                self._rate_limiters[provider_type] = limiter
            await limiter.acquire(tokens)
        except Exception as e:
            logger.debug(f"acquire_rate_limit({provider_type}) no-op: {e}")

    # --- Wave-F7 — RPC Governor plumbing

    def _governor(self):
        """Governor singleton, or None (fail-soft)."""
        if _get_governor is None:
            return None
        try:
            return _get_governor()
        except Exception:
            return None

    async def _governor_pace(
        self, provider_type: str, module: str = None,
        priority: str = None, method: str = None,
    ) -> None:
        """Attribution + pacing hook for get_endpoint/get_api_key. The wait
        is capped inside the governor (background 15s / execution 2s default)
        so selection can never hang; errors are swallowed."""
        gov = self._governor()
        if gov is None or not gov.enabled:
            return
        try:
            await gov.acquire(provider_type, module=module,
                              priority=priority, method=method)
        except Exception as e:
            logger.debug(f"governor pace({provider_type}) no-op: {e}")

    def _governor_outcome(self, provider_type: str, outcome: str) -> None:
        """Feed request outcomes into the AIMD loop (fail-soft, sync)."""
        gov = self._governor()
        if gov is None:
            return
        try:
            if outcome == 'rate_limit':
                gov.on_rate_limit(provider_type)
            elif outcome == 'success':
                gov.on_success(provider_type)
        except Exception as e:
            logger.debug(f"governor outcome({provider_type}) no-op: {e}")

    async def coalesce(self, key: str, factory, ttl: float = None):
        """Share one in-flight result among identical concurrent idempotent
        reads (see rpc_governor.coalesce). Falls back to calling ``factory``
        directly when the governor is unavailable."""
        gov = self._governor()
        if gov is not None:
            return await gov.coalesce(key, factory, ttl)
        return await factory()

    def _start_governor_tasks(self) -> None:
        """Load governor knobs from DB + start the status flush loop."""
        if self._governor_flush_task is None or self._governor_flush_task.done():
            self._governor_flush_task = asyncio.create_task(self._governor_flush_loop())

    async def _load_governor_config(self) -> None:
        """Read config_type='rpc_governor' knobs (mig 151). Fail-soft: no DB,
        no table, no rows == code defaults."""
        gov = self._governor()
        if gov is None or not self.db_pool:
            return
        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT key, value FROM config_settings "
                    "WHERE config_type = 'rpc_governor'"
                )
            if rows:
                gov.configure({r['key']: r['value'] for r in rows})
        except Exception as e:
            logger.debug(f"governor config load skipped: {e}")

    async def _governor_flush_loop(self) -> None:
        """Periodically upsert this process's per-(module, provider) rows to
        rpc_governor_status so the dashboard (a separate process) can show
        every module's consumption + throttle state. Fail-soft: no DB or no
        table (pre-mig-151) == silent no-op."""
        await self._load_governor_config()
        while True:
            try:
                await asyncio.sleep(self._governor_flush_interval)
                await self._flush_usage()
                if (self.db_pool and self._last_db_sync
                        and _utcnow() - self._last_db_sync > timedelta(seconds=self._reload_interval)):
                    await self._load_from_database()
                    await self._load_governor_config()
                gov = self._governor()
                if gov is None or not self.db_pool:
                    continue
                rows = [r for r in gov.snapshot()
                        if r.get('requests_per_min') or r.get('state') != 'OK']
                if not rows:
                    continue
                async with self.db_pool.acquire() as conn:
                    for r in rows:
                        await conn.execute("""
                            INSERT INTO rpc_governor_status (
                                module, provider_type, requests_per_min,
                                requests_per_hour, credits_per_min, rate429_pct,
                                current_rps, ceiling_rps, state, clamped,
                                throttle_events, updated_at
                            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,NOW())
                            ON CONFLICT (module, provider_type) DO UPDATE SET
                                requests_per_min = EXCLUDED.requests_per_min,
                                requests_per_hour = EXCLUDED.requests_per_hour,
                                credits_per_min = EXCLUDED.credits_per_min,
                                rate429_pct = EXCLUDED.rate429_pct,
                                current_rps = EXCLUDED.current_rps,
                                ceiling_rps = EXCLUDED.ceiling_rps,
                                state = EXCLUDED.state,
                                clamped = EXCLUDED.clamped,
                                throttle_events = EXCLUDED.throttle_events,
                                updated_at = NOW()
                        """,
                            r['module'], r['provider_type'],
                            r['requests_per_min'], r['requests_per_hour'],
                            r['credits_per_min'], r['rate429_pct'],
                            r['current_rps'], r['ceiling_rps'],
                            r['state'], r['clamped'], r['throttle_events'],
                        )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.debug(f"governor flush skipped: {e}")

    async def get_governor_status(self) -> List[Dict[str, Any]]:
        """Per-(module, provider) consumption + throttle rows for the
        dashboard: recent DB rows from ALL module processes, overlaid with
        this process's live snapshot. Fail-soft: returns what it can."""
        merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if self.db_pool:
            try:
                async with self.db_pool.acquire() as conn:
                    rows = await conn.fetch("""
                        SELECT module, provider_type, requests_per_min,
                               requests_per_hour, credits_per_min, rate429_pct,
                               current_rps, ceiling_rps, state, clamped,
                               throttle_events, updated_at
                        FROM rpc_governor_status
                        WHERE updated_at > NOW() - INTERVAL '15 minutes'
                        ORDER BY module, provider_type
                    """)
                for row in rows:
                    d = dict(row)
                    for k, v in list(d.items()):
                        if isinstance(v, datetime):
                            d[k] = v.isoformat()
                        elif v is not None and not isinstance(v, (str, bool, int, float)):
                            d[k] = float(v)
                    merged[(d['module'], d['provider_type'])] = d
            except Exception as e:
                logger.debug(f"governor status DB read skipped: {e}")
        gov = self._governor()
        if gov is not None:
            try:
                for r in gov.snapshot():
                    r['updated_at'] = _utcnow().isoformat()
                    merged[(r['module'], r['provider_type'])] = r
            except Exception:
                pass
        return sorted(merged.values(), key=lambda r: (r['module'], r['provider_type']))

    def _get_env_fallback(self, provider_type: str) -> Optional[str]:
        """Get fallback from environment variable"""
        env_var_mappings = {
            'ETHEREUM_RPC': 'ETHEREUM_RPC_URL',
            'BSC_RPC': 'BSC_RPC_URL',
            'POLYGON_RPC': 'POLYGON_RPC_URL',
            'ARBITRUM_RPC': 'ARBITRUM_RPC_URL',
            'BASE_RPC': 'BASE_RPC_URL',
            'SOLANA_RPC': 'SOLANA_RPC_URL',
            'MONAD_RPC': 'MONAD_RPC_URL',
            'PULSECHAIN_RPC': 'PULSECHAIN_RPC_URL',
            'FANTOM_RPC': 'FANTOM_RPC_URL',
            'CRONOS_RPC': 'CRONOS_RPC_URL',
            'AVALANCHE_RPC': 'AVALANCHE_RPC_URL',
            'SOLANA_WS': 'SOLANA_WS_URL',
            'GOPLUS_API': 'GOPLUS_API_KEY',
            '1INCH_API': '1INCH_API_KEY',
            'HELIUS_API': 'HELIUS_API_KEY',
            'ETHERSCAN_API': 'ETHERSCAN_API_KEY',
            'JUPITER_API': 'JUPITER_API_URL',
            'BIRDEYE_API': 'BIRDEYE_API_KEY',
        }

        env_var = env_var_mappings.get(provider_type)
        if env_var:
            value = os.getenv(env_var)
            if value and value not in ('null', 'None', ''):
                return value

        return None

    # --- Public API - Status Reporting

    async def report_rate_limit(
        self,
        provider_type: str,
        url: str,
        duration_seconds: int = None,
        error_message: str = None
    ) -> None:
        """
        Report that an endpoint has been rate limited

        Args:
            provider_type: Type of provider
            url: The endpoint URL that was rate limited
            duration_seconds: How long until rate limit resets (default: 5 min)
            error_message: Optional error message for logging
        """
        # Wave-F7 — feed the AIMD loop FIRST (even for unknown endpoints):
        # the 429 is attributed to the calling module (contextvar / process),
        # multiplicatively decreasing THAT module's rate on this provider.
        self._governor_outcome(provider_type, 'rate_limit')

        endpoint = self._find_endpoint(provider_type, url)
        if not endpoint:
            return

        now = _utcnow()
        cooling = not endpoint.is_available and endpoint.status == EndpointStatus.RATE_LIMITED
        last = _normalize_datetime(endpoint.last_rate_limit_at)
        if last and now - last > timedelta(hours=1):
            endpoint.rate_limit_count = 0
        if duration_seconds:
            duration = duration_seconds
        else:
            # Back off exponentially per rate-limit episode, capped at 30 min.
            # Other requests of the same burst do not count as new episodes.
            episodes = max(0, endpoint.rate_limit_count - (1 if cooling else 0))
            duration = min(self._default_rate_limit_duration * 2 ** episodes, 1800)

        until = now + timedelta(seconds=duration)
        if cooling:
            until = max(until, _normalize_datetime(endpoint.rate_limit_until) or until)
        else:
            endpoint.rate_limit_count += 1
            endpoint.health_score = max(0, endpoint.health_score - 10)
            endpoint.adjust_penalty(50)
        endpoint.status = EndpointStatus.RATE_LIMITED
        endpoint.rate_limit_until = until
        endpoint.last_rate_limit_at = now

        # BUG 1 — single concise log line per STATE TRANSITION, not per 429.
        # The previous code emitted the same WARNING from three loggers
        # (PoolEngine, PoolEngine.RateLimit, PoolEngine.Full) on EVERY hit,
        # flooding copy_trading/stderr.log under 33-wallet bursts. Now: one
        # WARNING when the endpoint ENTERS the rate-limited state (or once per
        # throttle window thereafter), and repeats are demoted to DEBUG with a
        # suppressed-count audited to the dedicated rate-limit log file.
        eid = endpoint.id
        now_mono = time.monotonic()
        was_logged = self._rl_logged_state.get(eid, False)
        last_warn = self._rl_last_warn_ts.get(eid, 0.0)
        rate_limit_msg = (
            f"Rate limited: {provider_type} - {endpoint.name} "
            f"(until {endpoint.rate_limit_until}, count={endpoint.rate_limit_count}, "
            f"duration={duration}s, penalty={endpoint.penalty:.0f})"
        )
        if not was_logged or (now_mono - last_warn) >= self._rl_warn_throttle_s:
            suppressed = self._rl_suppressed_count.pop(eid, 0)
            suffix = (
                f" [+{suppressed} further occurrences demoted to DEBUG]"
                if suppressed else
                f" (further occurrences demoted to DEBUG for {int(self._rl_warn_throttle_s)}s)"
            )
            logger.warning(rate_limit_msg + suffix)
            self._rl_logged_state[eid] = True
            self._rl_last_warn_ts[eid] = now_mono
        else:
            self._rl_suppressed_count[eid] = self._rl_suppressed_count.get(eid, 0) + 1
            logger.debug(rate_limit_msg + " (throttled)")
        # Audit trail (file-only; not console) keeps full forensic history.
        rate_limit_logger.info(rate_limit_msg)

        self._log_usage(endpoint, False, error_type='rate_limit', error_message=error_message)
        if not cooling:
            await self._update_endpoint_status(endpoint)

    def _note_rate_limit_recovery(self, endpoint: Endpoint) -> None:
        """
        BUG 1 — log exactly ONE recovery line per state transition and clear
        the storm-control bookkeeping so the NEXT rate-limit logs fresh.
        """
        eid = endpoint.id
        if self._rl_logged_state.get(eid):
            suppressed = self._rl_suppressed_count.pop(eid, 0)
            tail = f" ({suppressed} suppressed while limited)" if suppressed else ""
            logger.info(f"Recovered from rate limit: {endpoint.name}{tail}")
            health_logger.info(f"Endpoint recovered from rate limit: {endpoint.name}")
        self._rl_logged_state.pop(eid, None)
        self._rl_last_warn_ts.pop(eid, None)
        self._rl_suppressed_count.pop(eid, None)

    async def report_success(
        self,
        provider_type: str,
        url: str,
        latency_ms: int = None
    ) -> None:
        """
        Report successful request to an endpoint

        Args:
            provider_type: Type of provider
            url: The endpoint URL
            latency_ms: Request latency in milliseconds
        """
        # Wave-F7 — clean-window signal for the AIMD additive recovery.
        self._governor_outcome(provider_type, 'success')

        endpoint = self._find_endpoint(provider_type, url)
        if not endpoint:
            return

        prev_status = endpoint.status
        endpoint.success_count += 1
        endpoint.last_success_at = _utcnow()
        endpoint.consecutive_failures = 0

        # Reset status if it was rate limited and limit has passed
        if endpoint.status == EndpointStatus.RATE_LIMITED:
            if not endpoint.rate_limit_until or _utcnow() >= endpoint.rate_limit_until:
                endpoint.status = EndpointStatus.ACTIVE
                endpoint.rate_limit_until = None
                self._note_rate_limit_recovery(endpoint)

        # Reset status if it was unhealthy
        if endpoint.status == EndpointStatus.UNHEALTHY:
            endpoint.status = EndpointStatus.ACTIVE
            health_logger.info(f"Endpoint recovered from unhealthy: {endpoint.name}")

        # Update latency (rolling average)
        if latency_ms:
            if endpoint.avg_latency_ms == 0:
                endpoint.avg_latency_ms = latency_ms
            else:
                endpoint.avg_latency_ms = (endpoint.avg_latency_ms * 0.9) + (latency_ms * 0.1)

        # Update health score
        success_rate = endpoint.success_count / max(1, endpoint.success_count + endpoint.failure_count)
        latency_score = max(0, 100 - (endpoint.avg_latency_ms / 10))  # Lower latency = higher score
        endpoint.health_score = min(100, (success_rate * 70) + (latency_score * 0.3))

        endpoint.adjust_penalty(-5)
        self._log_usage(endpoint, True, latency_ms=latency_ms)

        # Persist to rpc_api_pool so the dashboard (which reads the DB, not
        # this process's memory) reflects recovery/latency/score. Only the
        # failure/rate-limit paths persisted before, so a 'rate_limited'
        # status stuck in the DB forever and the Test button never updated
        # ping or health. Throttled: always on a status change (recovery),
        # otherwise at most once per 60s per endpoint — report_success fires
        # on every RPC call and must not become a DB write storm.
        if endpoint.id is not None and self.db_pool:
            now = _utcnow()
            last = self._last_success_persist.get(endpoint.id)
            if (endpoint.status != prev_status or last is None
                    or (now - last).total_seconds() >= 300):
                self._last_success_persist[endpoint.id] = now
                await self._update_endpoint_status(endpoint)

    async def report_failure(
        self,
        provider_type: str,
        url: str,
        error_type: str = None,
        error_message: str = None
    ) -> None:
        """
        Report failed request to an endpoint

        Args:
            provider_type: Type of provider
            url: The endpoint URL
            error_type: Type of error (e.g., 'timeout', 'network_error')
            error_message: Error message for logging
        """
        endpoint = self._find_endpoint(provider_type, url)
        if not endpoint:
            return

        endpoint.failure_count += 1
        endpoint.last_failure_at = _utcnow()
        endpoint.consecutive_failures += 1

        # Decrease health score
        endpoint.health_score = max(0, endpoint.health_score - 5)

        endpoint.adjust_penalty(10)
        health_logger.info(
            f"FAILURE: {provider_type} - {endpoint.name} | error={error_type or 'unknown'} | "
            f"consecutive_failures={endpoint.consecutive_failures}"
        )

        # Mark as unhealthy if too many consecutive failures
        became_unhealthy = (endpoint.consecutive_failures >= self._max_consecutive_failures
                            and endpoint.status == EndpointStatus.ACTIVE)
        if became_unhealthy:
            endpoint.status = EndpointStatus.UNHEALTHY
            endpoint.adjust_penalty(100)
            logger.warning(
                f"Endpoint marked unhealthy: {provider_type} - {endpoint.name} "
                f"({endpoint.consecutive_failures} consecutive failures); "
                f"next trial in {endpoint.UNHEALTHY_RETRY_SECONDS:.0f}s")

        self._log_usage(endpoint, False, error_type=error_type, error_message=error_message)
        # The first failure and the transition are what others need to see.
        if became_unhealthy or endpoint.consecutive_failures == 1:
            await self._update_endpoint_status(endpoint)

    def _find_endpoint(self, provider_type: str, url: str) -> Optional[Endpoint]:
        """Find endpoint by provider type and URL"""
        # Try cache first
        endpoint = self._endpoint_cache.get(url)
        if endpoint and endpoint.provider_type == provider_type:
            return endpoint

        # Search in provider
        provider = self.providers.get(provider_type)
        if provider:
            for ep in provider.endpoints:
                if ep.url == url or ep.get_effective_url() == url:
                    return ep

        return None

    async def _update_endpoint_status(self, endpoint: Endpoint) -> None:
        """Update endpoint status in database"""
        if not self.db_pool:
            return

        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    UPDATE rpc_api_pool SET
                        status = $2,
                        rate_limit_until = $3,
                        rate_limit_count = $4,
                        last_rate_limit_at = $5,
                        health_score = $6,
                        consecutive_failures = $7,
                        last_success_at = $8,
                        last_failure_at = $9,
                        success_count = $10,
                        failure_count = $11,
                        avg_latency_ms = $12
                    WHERE id = $1
                """,
                    endpoint.id,
                    endpoint.status.value,
                    endpoint.rate_limit_until,
                    endpoint.rate_limit_count,
                    endpoint.last_rate_limit_at,
                    endpoint.health_score,
                    endpoint.consecutive_failures,
                    endpoint.last_success_at,
                    endpoint.last_failure_at,
                    endpoint.success_count,
                    endpoint.failure_count,
                    endpoint.avg_latency_ms
                )
        except Exception as e:
            logger.error(f"Failed to update endpoint status in DB: {e}")

    def _log_usage(self, endpoint: Endpoint, success: bool, latency_ms: int = None,
                   error_type: str = None, error_message: str = None) -> None:
        """Count one request in memory; _flush_usage writes the totals."""
        try:
            from config.rpc_governor import get_calling_module
            module = get_calling_module()
        except Exception:
            module = None
        row = self._usage.setdefault((endpoint.id, module, success, error_type), [0, 0, 0, None])
        row[0] += 1
        if latency_ms:
            row[1] += latency_ms
            row[2] += 1
        if error_message:
            row[3] = str(error_message)[:500]

    async def _flush_usage(self) -> None:
        """One row per (endpoint, module, outcome) and interval, not per request."""
        if not self.db_pool or not self._usage:
            return
        batch, self._usage = self._usage, {}
        rows = [(eid, (module or '')[:50] or None, ok, round(lat / n) if n else None,
                 (err or '')[:100] or None, msg, count)
                for (eid, module, ok, err), (count, lat, n, msg) in batch.items()]
        try:
            async with self.db_pool.acquire() as conn:
                # The join skips endpoints deleted since the request was made.
                await conn.executemany("""
                    INSERT INTO rpc_api_usage_history (
                        endpoint_id, module_name, success, latency_ms,
                        error_type, error_message, request_count)
                    SELECT p.id, $2, $3, $4, $5, $6, $7
                    FROM rpc_api_pool p WHERE p.id = $1
                """, rows)
        except Exception as e:
            logger.warning(f"Endpoint usage totals lost for one interval: {e}")

    # --- Health Check

    def _start_health_check_task(self) -> None:
        """Start background health check task"""
        if self._health_check_task is None or self._health_check_task.done():
            self._health_check_task = asyncio.create_task(self._health_check_loop())
            logger.info("Started health check background task")
        # Wave-F7 — governor: load DB knobs + start the status flush loop.
        self._start_governor_tasks()

    async def _health_check_loop(self) -> None:
        """Background loop for periodic health checks"""
        while True:
            try:
                await asyncio.sleep(self._health_check_interval)
                await self.run_health_checks(claim=True)
            except asyncio.CancelledError:
                logger.info("Health check task cancelled")
                break
            except Exception as e:
                logger.error(f"Error in health check loop: {e}")
                await asyncio.sleep(60)  # Wait before retry

    @staticmethod
    def _is_http_rpc(endpoint: Endpoint) -> bool:
        return (endpoint.provider_type.endswith('_RPC') or endpoint.provider_type == 'HELIUS_API') \
            and endpoint.url.startswith('http')

    async def _claim_health_checks(self) -> Optional[set]:
        """Ids this process should probe now. All module processes share one
        pool table; without the claim each would probe every endpoint hourly.
        None means no database, so probe everything."""
        if not self.db_pool:
            return None
        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    UPDATE rpc_api_pool SET last_health_check_at = NOW()
                    WHERE is_enabled AND (last_health_check_at IS NULL
                        OR last_health_check_at < NOW() - make_interval(secs => $1))
                    RETURNING id
                """, float(self._health_check_interval) * 0.9)
            return {r['id'] for r in rows}
        except Exception as e:
            logger.warning(f"Health check claim failed: {e}")
            return set()

    async def run_health_checks(self, claim: bool = False) -> Dict[str, Any]:
        """
        Probe every JSON-RPC endpoint. With claim=True only those that no other
        process has probed in the last interval.

        Returns:
            Dict with health check results
        """
        claimed = await self._claim_health_checks() if claim else None
        results = {
            'checked': 0,
            'healthy': 0,
            'unhealthy': 0,
            'rate_limited': 0,
            'recovered': 0
        }

        for provider_type, provider in self.providers.items():
            for endpoint in provider.endpoints:
                if claimed is not None and endpoint.id not in claimed:
                    continue
                results['checked'] += 1

                # Check if rate limit has expired
                if endpoint.status == EndpointStatus.RATE_LIMITED:
                    if endpoint.rate_limit_until and _utcnow() >= endpoint.rate_limit_until:
                        endpoint.status = EndpointStatus.ACTIVE
                        endpoint.rate_limit_until = None
                        results['recovered'] += 1
                        self._note_rate_limit_recovery(endpoint)

                # For RPC endpoints, try a simple health check
                if self._is_http_rpc(endpoint) and endpoint.is_enabled:
                    try:
                        is_healthy = await self._check_rpc_health(endpoint)
                        if is_healthy:
                            results['healthy'] += 1
                            if endpoint.status == EndpointStatus.UNHEALTHY:
                                endpoint.status = EndpointStatus.ACTIVE
                                endpoint.consecutive_failures = 0
                                results['recovered'] += 1
                                health_logger.info(f"Endpoint recovered: {endpoint.name}")
                        else:
                            results['unhealthy'] += 1
                            # Mark endpoint as unhealthy if check fails
                            endpoint.consecutive_failures += 1
                            endpoint.last_failure_at = _utcnow()
                            if endpoint.status != EndpointStatus.RATE_LIMITED:
                                endpoint.status = EndpointStatus.UNHEALTHY
                                endpoint.health_score = max(0, endpoint.health_score - 15)
                                health_logger.warning(f"Endpoint unhealthy: {endpoint.name} (consecutive failures: {endpoint.consecutive_failures})")
                    except Exception as e:
                        logger.debug(f"Health check failed for {endpoint.name}: {e}")
                        results['unhealthy'] += 1
                        endpoint.consecutive_failures += 1
                        if endpoint.status != EndpointStatus.RATE_LIMITED:
                            endpoint.status = EndpointStatus.UNHEALTHY
                else:
                    # Count non-RPC endpoints based on their current status
                    if endpoint.status == EndpointStatus.ACTIVE:
                        results['healthy'] += 1
                    elif endpoint.status == EndpointStatus.RATE_LIMITED:
                        results['rate_limited'] += 1
                    elif endpoint.status == EndpointStatus.UNHEALTHY:
                        results['unhealthy'] += 1

                endpoint.last_health_check_at = _utcnow()
                await self._update_endpoint_status(endpoint)

        health_check_msg = (
            f"Health check complete: {results['checked']} checked, "
            f"{results['healthy']} healthy, {results['unhealthy']} unhealthy, "
            f"{results['recovered']} recovered"
        )
        logger.info(health_check_msg)
        health_logger.info(health_check_msg)

        return results

    async def _check_rpc_health(self, endpoint: Endpoint) -> bool:
        """Check health of an RPC endpoint"""
        try:
            # Different health checks for different chains
            # `chain` is optional on the dashboard form; the provider type is not.
            if endpoint.chain == 'solana' or endpoint.provider_type in ('SOLANA_RPC', 'HELIUS_API'):
                payload = {"jsonrpc": "2.0", "id": 1, "method": "getHealth"}
            else:
                payload = {"jsonrpc": "2.0", "id": 1, "method": "eth_blockNumber", "params": []}

            start = time.time()
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    endpoint.get_effective_url(),
                    json=payload,
                    allow_redirects=False,  # the URL carries a key
                    timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    latency = int((time.time() - start) * 1000)
                    if response.status == 200:
                        data = await response.json(content_type=None)
                        if isinstance(data, dict) and 'result' in data:
                            await self.report_success(endpoint.provider_type, endpoint.url, latency)
                            return True
                    return False

        except Exception as e:
            logger.debug(f"RPC health check failed for {endpoint.name}: {e}")
            return False

    async def _sync_to_database(self) -> None:
        """Sync current state to database"""
        if not self.db_pool:
            return

        try:
            for provider in self.providers.values():
                for endpoint in provider.endpoints:
                    await self._update_endpoint_status(endpoint)

            self._last_db_sync = _utcnow()
            logger.debug("Synced endpoint status to database")

        except Exception as e:
            logger.error(f"Failed to sync to database: {e}")

    # --- CRUD Operations for Dashboard

    @staticmethod
    def _valid_url(url: Any) -> bool:
        if str(url or '').lower().startswith(('http://', 'https://', 'ws://', 'wss://')):
            return True
        logger.error("Rejected endpoint: the URL must start with http(s):// or ws(s)://")
        return False

    async def add_endpoint(
        self,
        provider_type: str,
        name: str,
        url: str,
        api_key: str = None,
        chain: str = None,
        priority: int = 100
    ) -> Optional[int]:
        """Add a new endpoint"""
        if not self.db_pool or not self._valid_url(url):
            return None

        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow("""
                    INSERT INTO rpc_api_pool (
                        endpoint_type, provider_type, name, url, api_key,
                        chain, priority, status, is_enabled
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, 'active', TRUE)
                    RETURNING id
                """,
                    'rpc' if 'RPC' in provider_type else ('ws' if 'WS' in provider_type else 'api'),
                    provider_type,
                    name,
                    url,
                    api_key,
                    chain,
                    priority
                )

                endpoint_id = row['id']

                # Add to in-memory cache
                endpoint = Endpoint(
                    id=endpoint_id,
                    provider_type=provider_type,
                    name=name,
                    url=url,
                    api_key=api_key,
                    chain=chain,
                    priority=priority
                )
                self._add_endpoint(endpoint)
                self._endpoint_cache[url] = endpoint

                logger.info(f"Added endpoint: {name} ({provider_type})")
                return endpoint_id

        except Exception as e:
            logger.error(f"Failed to add endpoint: {e}")
            return None

    async def update_endpoint(
        self,
        endpoint_id: int,
        updates: Dict[str, Any]
    ) -> bool:
        """Update an existing endpoint"""
        if not self.db_pool:
            return False

        try:
            # Build update query
            set_clauses = []
            values = [endpoint_id]
            param_num = 2

            allowed_fields = ['name', 'url', 'api_key', 'priority', 'weight', 'is_enabled', 'chain']
            for column in allowed_fields:
                if column in updates:
                    set_clauses.append(f"{column} = ${param_num}")
                    values.append(updates[column])
                    param_num += 1
            if 'url' in updates and not self._valid_url(updates['url']):
                return False
            if {'url', 'api_key', 'is_enabled'} & updates.keys():
                # The old health verdict says nothing about the new settings.
                set_clauses.append("status = 'active', consecutive_failures = 0, rate_limit_until = NULL")

            if not set_clauses:
                return False

            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    f"UPDATE rpc_api_pool SET {', '.join(set_clauses)} WHERE id = $1",
                    *values
                )

            # Reload from database to sync
            await self._load_from_database()

            logger.info(f"Updated endpoint ID {endpoint_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to update endpoint: {e}")
            return False

    async def delete_endpoint(self, endpoint_id: int) -> bool:
        """Delete an endpoint"""
        if not self.db_pool:
            return False

        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute("DELETE FROM rpc_api_pool WHERE id = $1", endpoint_id)

            # Reload from database
            await self._load_from_database()

            logger.info(f"Deleted endpoint ID {endpoint_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete endpoint: {e}")
            return False

    async def get_all_endpoints_data(self) -> List[Dict[str, Any]]:
        """Get all endpoints for dashboard display"""
        if not self.db_pool:
            # Return from memory
            result = []
            for provider in self.providers.values():
                for ep in provider.endpoints:
                    result.append({
                        'id': ep.id,
                        'provider_type': ep.provider_type,
                        'name': ep.name,
                        'url': ep.url,
                        'status': ep.status.value,
                        'is_enabled': ep.is_enabled,
                        'priority': ep.priority,
                        'health_score': ep.health_score,
                        'success_count': ep.success_count,
                        'failure_count': ep.failure_count,
                        'chain': ep.chain
                    })
            return result

        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT id, endpoint_type, provider_type, name, url,
                           status, is_enabled, priority, weight,
                           rate_limit_until, health_score,
                           success_count, failure_count, avg_latency_ms,
                           consecutive_failures, chain, last_success_at,
                           last_failure_at, last_health_check_at
                    FROM rpc_api_pool
                    ORDER BY provider_type, priority
                """)

                # Convert to list of dicts with datetime serialization
                result = []
                for row in rows:
                    d = dict(row)
                    # Serialize datetime objects to ISO strings
                    for key, val in d.items():
                        if isinstance(val, datetime):
                            d[key] = val.isoformat() if val else None
                    result.append(d)
                return result

        except Exception as e:
            logger.error(f"Failed to get endpoints: {e}")
            return []

    async def get_provider_types(self) -> List[Dict[str, Any]]:
        """Get all provider types for dashboard"""
        if not self.db_pool:
            return []

        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch("""
                    SELECT provider_type, endpoint_type, chain, description,
                           default_priority, is_required
                    FROM rpc_api_provider_types
                    ORDER BY provider_type
                """)
                return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Failed to get provider types: {e}")
            return []

    async def get_usage_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get usage statistics for dashboard"""
        from decimal import Decimal

        def serialize_value(val):
            """Convert Decimal and other non-JSON types to serializable values"""
            if isinstance(val, Decimal):
                return float(val)
            return val

        def serialize_dict(d):
            """Serialize all values in a dict"""
            return {k: serialize_value(v) for k, v in d.items()}

        if not self.db_pool:
            return {}

        try:
            async with self.db_pool.acquire() as conn:
                # Overall stats
                overall = await conn.fetchrow("""
                    SELECT
                        COALESCE(SUM(request_count), 0) as total_requests,
                        COALESCE(SUM(request_count) FILTER (WHERE success), 0) as successful,
                        COALESCE(SUM(request_count) FILTER (WHERE NOT success), 0) as failed,
                        SUM(latency_ms::numeric * request_count) / NULLIF(SUM(request_count)
                            FILTER (WHERE latency_ms IS NOT NULL), 0) as avg_latency,
                        COUNT(DISTINCT endpoint_id) as endpoints_used
                    FROM rpc_api_usage_history
                    WHERE created_at > NOW() - make_interval(hours => $1)
                """, int(hours))

                # Per provider stats
                per_provider = await conn.fetch("""
                    SELECT
                        p.provider_type,
                        SUM(h.request_count) as requests,
                        COALESCE(SUM(h.request_count) FILTER (WHERE h.success), 0) as successful,
                        SUM(h.latency_ms::numeric * h.request_count) / NULLIF(SUM(h.request_count)
                            FILTER (WHERE h.latency_ms IS NOT NULL), 0) as avg_latency
                    FROM rpc_api_usage_history h
                    JOIN rpc_api_pool p ON p.id = h.endpoint_id
                    WHERE h.created_at > NOW() - make_interval(hours => $1)
                    GROUP BY p.provider_type
                    ORDER BY requests DESC
                """, int(hours))

                return {
                    'overall': serialize_dict(dict(overall)) if overall else {},
                    'per_provider': [serialize_dict(dict(row)) for row in per_provider],
                    'period_hours': hours
                }

        except Exception as e:
            logger.error(f"Failed to get usage stats: {e}")
            return {}

    # --- Cleanup

    async def shutdown(self) -> None:
        """Shutdown the pool engine"""
        logger.info("Shutting down PoolEngine...")

        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass

        if self._governor_flush_task:
            self._governor_flush_task.cancel()
            try:
                await self._governor_flush_task
            except asyncio.CancelledError:
                pass

        await self._flush_usage()
        await self._sync_to_database()

        self.initialized = False
        logger.info("PoolEngine shutdown complete")


# Convenience function for getting the pool instance
async def get_pool() -> PoolEngine:
    """Get the PoolEngine singleton instance"""
    return await PoolEngine.get_instance()
