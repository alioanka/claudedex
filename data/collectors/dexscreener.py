"""
Chain-scoped DEX pair discovery and pricing.

DexScreener's public API has no "list pairs on chain X" endpoint: its boost and
profile lists are global and almost entirely Solana. Candidates are therefore
collected per chain from GeckoTerminal (trending + new pools) together with the
matching DexScreener boosts/profiles/search hits, then enriched in one batched
DexScreener call so every pair carries the same fields and is priced by the
same source that later monitors it.
"""

import asyncio
import logging
import re
import time
from collections import OrderedDict, deque
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

DEXSCREENER_URL = "https://api.dexscreener.com"
GECKOTERMINAL_URL = "https://api.geckoterminal.com/api/v2"

BATCH_SIZE = 30  # DexScreener's documented per-call address limit
_ADDRESS_RE = re.compile(r"^[A-Za-z0-9]{20,66}$")

# Assets that are quote currencies or pegs, never a trade target.
_MAJOR_SYMBOLS = {
    'ETH', 'WETH', 'BNB', 'WBNB', 'SOL', 'WSOL', 'POL', 'WPOL', 'MATIC', 'WMATIC',
    'AVAX', 'WAVAX', 'PLS', 'WPLS', 'MON', 'WMON', 'FTM', 'WFTM', 'CRO', 'WCRO',
    'BTC', 'WBTC', 'CBBTC', 'BTCB', 'TBTC',
    'USDC', 'USDT', 'USDC.E', 'USDT0', 'USDBC', 'DAI', 'BUSD', 'FDUSD', 'USDE', 'SUSDE',
    'USDS', 'USD1', 'PYUSD', 'FRAX', 'LUSD', 'CRVUSD', 'GHO', 'TUSD', 'EURC',
    'STETH', 'WSTETH', 'CBETH', 'RETH', 'WEETH', 'EZETH', 'METH',
}


def _num(value: Any, default: float = 0.0) -> float:
    """API numbers arrive as strings, numbers or null."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out and abs(out) != float('inf') else default


class _RateLimiter:
    """Sliding 60s window, safe for concurrent callers, with a 429 cool-down."""

    def __init__(self, per_minute: int):
        self.per_minute = max(1, int(per_minute))
        self._times: deque = deque()
        self._lock = asyncio.Lock()
        self._blocked_until = 0.0

    def penalise(self, seconds: float) -> None:
        self._blocked_until = max(self._blocked_until, time.monotonic() + seconds)

    async def acquire(self) -> None:
        async with self._lock:
            while True:
                now = time.monotonic()
                while self._times and self._times[0] <= now - 60:
                    self._times.popleft()
                wait = self._blocked_until - now
                if wait <= 0 and len(self._times) < self.per_minute:
                    self._times.append(now)
                    return
                if wait <= 0:
                    wait = self._times[0] + 60 - now
                await asyncio.sleep(max(wait, 0.01))


class _TTLCache:
    def __init__(self, max_entries: int = 2000):
        self._data: OrderedDict = OrderedDict()
        self._max = max_entries

    def get(self, key, ttl: float):
        hit = self._data.get(key)
        if hit is None or time.monotonic() - hit[1] >= ttl:
            return None
        return hit[0]

    def put(self, key, value) -> None:
        self._data[key] = (value, time.monotonic())
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)

    def __len__(self):
        return len(self._data)


class DexScreenerCollector:
    """Pair discovery (per chain) and pair/token pricing."""

    CHAIN_MAPPING = {
        'eth': 'ethereum', 'bnb': 'bsc', 'matic': 'polygon', 'arb': 'arbitrum',
        'op': 'optimism', 'avax': 'avalanche', 'pls': 'pulsechain',
        'ftm': 'fantom', 'cro': 'cronos', 'sol': 'solana',
    }

    GECKO_NETWORKS = {
        'ethereum': 'eth', 'bsc': 'bsc', 'polygon': 'polygon_pos',
        'arbitrum': 'arbitrum', 'base': 'base', 'optimism': 'optimism',
        'avalanche': 'avax', 'solana': 'solana', 'pulsechain': 'pulsechain',
        'monad': 'monad', 'fantom': 'ftm', 'cronos': 'cro',
    }

    # Wrapped-native symbol used for the search fallback.
    _SEARCH_QUOTES = {
        'ethereum': 'WETH', 'base': 'WETH', 'arbitrum': 'WETH', 'optimism': 'WETH',
        'bsc': 'WBNB', 'polygon': 'WPOL', 'avalanche': 'WAVAX', 'solana': 'SOL',
        'pulsechain': 'WPLS', 'monad': 'WMON', 'fantom': 'WFTM', 'cronos': 'WCRO',
    }

    # (liquidity USD, 24h volume USD) floors below which a pair is not worth enriching.
    _CHAIN_FLOORS = {
        'ethereum': (10_000, 5_000), 'arbitrum': (10_000, 5_000),
        'base': (5_000, 2_000), 'solana': (5_000, 2_000), 'monad': (5_000, 2_000),
        'pulsechain': (2_000, 1_000), 'bsc': (1_000, 1_000), 'polygon': (1_000, 1_000),
        'fantom': (1_000, 1_000), 'cronos': (1_000, 1_000),
    }

    PRICE_TTL_S = 3.0  # stop-loss polling runs every 3-5s; older quotes are stale

    def __init__(self, config: Optional[Dict] = None):
        config = config or {}
        self.config = config
        self.discovery_ttl = _num(config.get('cache_duration'), 60)
        self.min_liquidity = _num(config.get('min_liquidity'), 10_000)
        self.min_volume = _num(config.get('min_volume'), 5_000)
        # 0 disables the age ceiling.
        self.max_age_hours = _num(config.get('max_age_hours'), 24)

        self._cache = _TTLCache()
        self._limits = {
            DEXSCREENER_URL: _RateLimiter(min(int(_num(config.get('rate_limit'), 240)), 280)),
            GECKOTERMINAL_URL: _RateLimiter(int(_num(config.get('gecko_rate_limit'), 25))),
        }
        self.session: Optional[aiohttp.ClientSession] = None
        self._last_ok: Dict[str, float] = {}
        self._last_warn = 0.0
        self.stats = {
            'total_requests': 0, 'successful_requests': 0, 'failed_requests': 0,
            'rate_limited': 0, 'pairs_found': 0, 'pairs_filtered': 0,
        }

    # ---- lifecycle ------------------------------------------------------

    async def initialize(self):
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=15, connect=5),
                headers={'Accept': 'application/json'},
            )

    async def close(self):
        if self.session is not None and not self.session.closed:
            await self.session.close()
        self.session = None

    def get_stats(self) -> Dict:
        return dict(self.stats)

    def price_feed_up(self, within_s: float = 60.0) -> bool:
        """True when DexScreener answered recently. Lets a caller tell "this
        pair is gone" apart from "the API is unreachable"."""
        last = self._last_ok.get(DEXSCREENER_URL)
        return last is not None and time.monotonic() - last <= within_s

    async def test_connection(self) -> bool:
        """One cheap request against a pool that has existed since 2021."""
        pair = await self.get_pair_data(
            '0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640', 'ethereum')
        return pair is not None

    def _normalize_chain(self, chain: str) -> str:
        chain = (chain or '').strip().lower()
        return self.CHAIN_MAPPING.get(chain, chain)

    # ---- HTTP -----------------------------------------------------------

    async def _make_request(self, endpoint: str, params: Optional[Dict] = None,
                            base: str = DEXSCREENER_URL) -> Any:
        """GET JSON; None on any failure. One retry after a 429/5xx."""
        limiter = self._limits[base]
        url = f"{base}/{endpoint.lstrip('/')}"
        for attempt in range(2):
            await self.initialize()
            await limiter.acquire()
            self.stats['total_requests'] += 1
            try:
                async with self.session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json(content_type=None)
                        self.stats['successful_requests'] += 1
                        self._last_ok[base] = time.monotonic()
                        return data
                    self.stats['failed_requests'] += 1
                    if response.status == 404:
                        # The host is up; it just does not know this address.
                        self._last_ok[base] = time.monotonic()
                        return None
                    if response.status == 429:
                        self.stats['rate_limited'] += 1
                        limiter.penalise(min(max(
                            _num(response.headers.get('Retry-After'), 10), 1), 60))
                    elif response.status < 500:
                        self._warn(f"HTTP {response.status} for {url}")
                        return None
                    self._warn(f"HTTP {response.status} for {url}")
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, OSError) as e:
                self.stats['failed_requests'] += 1
                self._warn(f"{type(e).__name__} for {url}: {e}")
            if attempt == 0:
                await asyncio.sleep(1)
        return None

    def _warn(self, message: str) -> None:
        """One warning a minute; an outage must not flood the log."""
        now = time.monotonic()
        if now - self._last_warn >= 60:
            self._last_warn = now
            logger.warning("DEX data request failed: %s", message)
        else:
            logger.debug("DEX data request failed: %s", message)

    # ---- discovery ------------------------------------------------------

    async def get_new_pairs(self, chain: str = 'ethereum', limit: int = 100) -> List[Dict]:
        """Tradeable pairs on `chain`, one (the deepest) per token, by volume."""
        chain = self._normalize_chain(chain)
        cached = self._cache.get(('discovery', chain), self.discovery_ttl)
        if cached is not None:
            return cached[:limit]

        sources = await asyncio.gather(
            self._gecko_tokens(chain),
            self._listed_tokens(chain),
            return_exceptions=True,
        )
        tokens: "OrderedDict[str, None]" = OrderedDict()
        for result in sources:
            if isinstance(result, BaseException):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                logger.warning("discovery source failed on %s: %s", chain, result)
                continue
            for address in result:
                tokens.setdefault(address, None)

        raw_pairs = await self._pairs_for_tokens(chain, list(tokens)[:BATCH_SIZE * 4])
        if len(tokens) < 5:
            raw_pairs += await self._search_raw(self._SEARCH_QUOTES.get(chain, 'USDC'))

        best: Dict[str, Dict] = {}
        for raw in raw_pairs:
            pair = self._parse_pair(raw)
            if pair is None or self._normalize_chain(pair['chain']) != chain:
                continue
            if not self._filter_pair(pair):
                self.stats['pairs_filtered'] += 1
                continue
            current = best.get(pair['token_address'])
            if current is None or pair['liquidity_usd'] > current['liquidity_usd']:
                best[pair['token_address']] = pair

        pairs = sorted(best.values(), key=lambda p: p['volume_24h'], reverse=True)
        self.stats['pairs_found'] += len(pairs)
        # An empty answer caused by an outage must not be cached as "no pairs".
        if pairs or self.price_feed_up():
            self._cache.put(('discovery', chain), pairs)
        logger.info("discovery %s: %d candidate tokens -> %d pairs",
                    chain, len(tokens), len(pairs))
        return pairs[:limit]

    async def _gecko_tokens(self, chain: str) -> List[str]:
        network = self.GECKO_NETWORKS.get(chain)
        if not network:
            return []
        found: List[str] = []
        for path, pages in (('trending_pools', 2), ('new_pools', 1), ('pools', 1)):
            for page in range(1, pages + 1):
                data = await self._make_request(
                    f"networks/{network}/{path}", params={'page': str(page)},
                    base=GECKOTERMINAL_URL)
                pools = data.get('data') if isinstance(data, dict) else None
                for pool in pools or []:
                    try:
                        token_id = pool['relationships']['base_token']['data']['id']
                    except (KeyError, TypeError):
                        continue
                    # ids look like "eth_0xabc" / "polygon_pos_0xabc"
                    found.append(token_id.rsplit('_', 1)[-1])
        return found

    async def _listed_tokens(self, chain: str) -> List[str]:
        """Boosted / newly profiled tokens. The lists are global, so they are
        cached once and filtered per chain."""
        found: List[str] = []
        for endpoint in ('token-boosts/latest/v1', 'token-boosts/top/v1',
                         'token-profiles/latest/v1'):
            rows = self._cache.get(('list', endpoint), 60)
            if rows is None:
                rows = await self._make_request(endpoint)
                if isinstance(rows, dict):
                    rows = [rows]
                if not isinstance(rows, list):
                    continue
                self._cache.put(('list', endpoint), rows)
            for row in rows:
                if (isinstance(row, dict) and row.get('tokenAddress')
                        and self._normalize_chain(row.get('chainId')) == chain):
                    found.append(row['tokenAddress'])
        return found

    async def _pairs_for_tokens(self, chain: str, tokens: Iterable[str]) -> List[Dict]:
        """Raw pairs for up to N tokens via the batched endpoint."""
        valid = [t for t in tokens if _ADDRESS_RE.match(t or '')]
        out: List[Dict] = []
        for i in range(0, len(valid), BATCH_SIZE):
            batch = ','.join(valid[i:i + BATCH_SIZE])
            data = await self._make_request(f"tokens/v1/{chain}/{batch}")
            out.extend(self._pair_list(data))
        return out

    @staticmethod
    def _pair_list(data: Any) -> List[Dict]:
        """v1 endpoints answer with a list, /latest/dex ones with {pairs, pair}."""
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = data.get('pairs') or ([data['pair']] if data.get('pair') else [])
        else:
            rows = []
        return [r for r in rows if isinstance(r, dict)]

    async def _search_raw(self, query: str) -> List[Dict]:
        return self._pair_list(
            await self._make_request('latest/dex/search', params={'q': query}))

    async def search_pairs(self, query: str) -> List[Dict]:
        pairs = (self._parse_pair(r) for r in await self._search_raw(query))
        return [p for p in pairs if p]

    # ---- pricing --------------------------------------------------------

    async def get_pair_data(self, pair_address: str, chain: str) -> Optional[Dict]:
        return (await self.get_pairs_data([pair_address], chain)).get((pair_address or '').lower())

    async def get_pairs_data(self, pair_addresses: Iterable[str], chain: str) -> Dict[str, Dict]:
        """Fresh data for many pairs of one chain, keyed by lower-case address."""
        chain = self._normalize_chain(chain)
        out: Dict[str, Dict] = {}
        missing = []
        for address in dict.fromkeys(pair_addresses):
            if not _ADDRESS_RE.match(address or ''):
                continue
            cached = self._cache.get(('pair', chain, address.lower()), self.PRICE_TTL_S)
            if cached is not None:
                out[address.lower()] = cached
            else:
                missing.append(address)
        for i in range(0, len(missing), BATCH_SIZE):
            data = await self._make_request(
                f"latest/dex/pairs/{chain}/{','.join(missing[i:i + BATCH_SIZE])}")
            for raw in self._pair_list(data):
                pair = self._parse_pair(raw)
                if pair:
                    key = pair['pair_address'].lower()
                    out[key] = pair
                    self._cache.put(('pair', chain, key), pair)
        return out

    async def get_token_pairs(self, token_address: str, chain: str = 'ethereum',
                              strict: bool = False) -> List[Dict]:
        """All pairs of a token on one chain, deepest first. With `strict` a
        request that got no answer raises instead of looking like "no pairs"."""
        chain = self._normalize_chain(chain)
        if not _ADDRESS_RE.match(token_address or ''):
            return []
        key = ('token_pairs', chain, token_address.lower())
        cached = self._cache.get(key, self.PRICE_TTL_S)
        if cached is not None:
            return cached
        asked_at = time.monotonic()
        data = await self._make_request(f"token-pairs/v1/{chain}/{token_address}")
        if data is None:
            # A 404 counts as an answer.
            if strict and self._last_ok.get(DEXSCREENER_URL, -1.0) < asked_at:
                raise ConnectionError("DexScreener did not answer")
            return []
        pairs = [p for p in (self._parse_pair(r) for r in self._pair_list(data)) if p]
        pairs.sort(key=lambda p: p['liquidity_usd'], reverse=True)
        self._cache.put(key, pairs)
        return pairs

    async def get_token_price(self, token_address: str, chain: str = 'ethereum') -> Optional[float]:
        """USD price from the token's deepest pair in which it is the base."""
        for pair in await self.get_token_pairs(token_address, chain):
            if (pair['token_address'].lower() == token_address.lower()
                    and pair['price_usd'] > 0):
                return pair['price_usd']
        return None

    async def get_token_info(self, address: str, chain: str = 'ethereum') -> Dict:
        """Summary of the token's main pair; {} when unknown."""
        pairs = await self.get_token_pairs(address, chain)
        if not pairs:
            return {}
        main = pairs[0]
        return {
            'address': address, 'chain': self._normalize_chain(chain),
            'name': main['token_name'], 'symbol': main['token_symbol'],
            'price': main['price_usd'], 'liquidity': main['liquidity_usd'],
            'volume_24h': main['volume_24h'], 'price_change_24h': main['price_change_24h'],
            'market_cap': main['market_cap'], 'pairs_count': len(pairs),
            'main_pair': main['pair_address'], 'created_at': main['created_at'],
        }

    # ---- parsing --------------------------------------------------------

    def _parse_pair(self, data: Dict) -> Optional[Dict]:
        base = data.get('baseToken') or {}
        quote = data.get('quoteToken') or {}
        if not base.get('address') or not data.get('pairAddress'):
            return None
        liquidity = data.get('liquidity') or {}
        volume = data.get('volume') or {}
        change = data.get('priceChange') or {}
        day = (data.get('txns') or {}).get('h24') or {}
        info = data.get('info') or {}
        buys, sells = int(_num(day.get('buys'))), int(_num(day.get('sells')))
        created_ms = _num(data.get('pairCreatedAt'))
        # Unknown age stays None: calling it "just created" or "old" are both lies.
        age_hours = ((datetime.now(timezone.utc).timestamp() - created_ms / 1000) / 3600
                     if created_ms > 0 else None)
        price = _num(data.get('priceUsd'))
        liquidity_usd = _num(liquidity.get('usd'))
        return {
            'chain': data.get('chainId') or '',
            'dex': data.get('dexId') or '',
            'labels': [str(x).lower() for x in data.get('labels') or []],
            'pair_address': data['pairAddress'],
            'token_address': base['address'],
            'token_name': base.get('name') or '',
            'token_symbol': base.get('symbol') or 'UNKNOWN',
            'quote_address': quote.get('address') or '',
            'quote_symbol': quote.get('symbol') or '',
            'price': price,
            'price_usd': price,
            'price_native': _num(data.get('priceNative')),
            'liquidity': liquidity_usd,
            'liquidity_usd': liquidity_usd,
            'liquidity_base': _num(liquidity.get('base')),
            'liquidity_quote': _num(liquidity.get('quote')),
            'market_cap': _num(data.get('marketCap') or data.get('fdv')),
            'volume_24h': _num(volume.get('h24')),
            'volume_1h': _num(volume.get('h1')),
            'price_change_24h': _num(change.get('h24')),
            'price_change_1h': _num(change.get('h1')),
            'price_change_5m': _num(change.get('m5')),
            'trades_24h': buys + sells,
            'buyers_24h': buys,
            'sellers_24h': sells,
            'buy_sell_ratio': buys / (buys + sells) if buys + sells else 0.5,
            'created_at': int(created_ms),
            'age_hours': age_hours,
            'age_minutes': age_hours * 60 if age_hours is not None else None,
            'has_socials': bool(info.get('socials') or info.get('websites')),
        }

    def _filter_pair(self, pair: Dict) -> bool:
        if pair['price_usd'] <= 0 or pair['token_symbol'].upper() in _MAJOR_SYMBOLS:
            return False
        floor_liq, floor_vol = self._CHAIN_FLOORS.get(
            self._normalize_chain(pair['chain']), (self.min_liquidity, self.min_volume))
        if pair['liquidity_usd'] < floor_liq or pair['volume_24h'] < floor_vol:
            return False
        if (self.max_age_hours > 0 and pair['age_hours'] is not None
                and pair['age_hours'] > self.max_age_hours):
            return False
        # Nobody selling (or nobody buying) with real volume is a honeypot tell.
        return pair['buyers_24h'] > 0 and pair['sellers_24h'] > 0


async def test_api_connection() -> bool:
    """Pre-flight probe used by main_dex."""
    collector = DexScreenerCollector({})
    try:
        return await collector.test_connection()
    finally:
        await collector.close()
