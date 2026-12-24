"""Token prices and pump.fun candidates from DexScreener, CoinGecko and Jupiter."""
import asyncio
import logging
import time
from typing import Dict, Iterable, List, Optional, Tuple

import aiohttp

from modules.solana_strategies.jupiter_helper import JUPITER_PRICE_URL, jupiter_endpoint
from modules.solana_strategies.solana_rpc import SOL_MINT

logger = logging.getLogger("SolanaTradingEngine")

DEXSCREENER_BATCH = 30


def _num(value) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


async def dexscreener_pairs(session: aiohttp.ClientSession, mints: Iterable[str]) -> Dict[str, Dict]:
    """Deepest DexScreener pair per mint, one request per 30 mints.

    Only pairs with the mint as BASE token count: priceUsd is the base token's
    price, so a quote-side match would be another token's price.
    """
    mints = list(dict.fromkeys(mints))
    best: Dict[str, Dict] = {}
    for i in range(0, len(mints), DEXSCREENER_BATCH):
        chunk = mints[i:i + DEXSCREENER_BATCH]
        url = "https://api.dexscreener.com/tokens/v1/solana/" + ",".join(chunk)
        try:
            async with session.get(url) as resp:
                if resp.status != 200:
                    logger.warning("DexScreener HTTP %s", resp.status)
                    continue
                pairs = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.debug("DexScreener: %s", type(exc).__name__)
            continue
        for pair in pairs if isinstance(pairs, list) else []:
            mint = (pair.get("baseToken") or {}).get("address")
            if mint not in chunk or _num(pair.get("priceUsd")) <= 0:
                continue
            liquidity = _num((pair.get("liquidity") or {}).get("usd"))
            if mint not in best or liquidity > _num((best[mint].get("liquidity") or {}).get("usd")):
                best[mint] = pair
    return best


class PriceClient:
    """Raw USD prices with a short cache. Validation happens in the engine."""

    COINGECKO_IDS = {
        SOL_MINT: "solana",
        "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263": "bonk",
        "jtojtomepa8beP8AuQc6eXt5FriJwfFMwQx2v2f9mCL": "jito-governance-token",
        "EKpQGSJtjMFqKZ9KQanSqYXRcF8fBopzLHYxdM65zcjm": "dogwifcoin",
    }
    CACHE_TTL_S = 5.0

    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None
        self._cache: Dict[str, Tuple[float, str, float]] = {}  # mint -> (price, source, at)

    async def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    def _store(self, mint: str, price: float, source: str) -> None:
        self._cache[mint] = (price, source, time.monotonic())

    def forget(self, mint: str) -> None:
        self._cache.pop(mint, None)

    async def refresh(self, mints: Iterable[str]) -> None:
        """Fill the cache for many mints with as few requests as possible."""
        now = time.monotonic()
        self._cache = {m: c for m, c in self._cache.items() if now - c[2] < self.CACHE_TTL_S}
        missing = [m for m in mints if m not in self._cache]
        if missing:
            for mint, pair in (await dexscreener_pairs(await self.session(), missing)).items():
                self._store(mint, _num(pair["priceUsd"]), "dexscreener")

    async def get_price(self, mint: str) -> Optional[Tuple[float, str]]:
        """(price, source) or None."""
        cached = self._cache.get(mint)
        if cached and time.monotonic() - cached[2] < self.CACHE_TTL_S:
            return cached[0], cached[1]
        await self.refresh([mint])
        cached = self._cache.get(mint)
        if cached:
            return cached[0], cached[1]
        return await self.alternative(mint, exclude="dexscreener")

    async def alternative(self, mint: str, exclude: str) -> Optional[Tuple[float, str]]:
        """A price from any provider other than `exclude`."""
        for source, fetch in (("coingecko", self._coingecko), ("jupiter", self._jupiter),
                              ("dexscreener", self._dexscreener)):
            if source != exclude:
                price = await fetch(mint)
                if price and price > 0:
                    return price, source
        return None

    async def _get_json(self, url: str, **kwargs):
        try:
            async with (await self.session()).get(url, **kwargs) as resp:
                if resp.status == 200:
                    return await resp.json(content_type=None)
                logger.debug("%s -> HTTP %s", url.split("?")[0], resp.status)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.debug("%s: %s", url.split("?")[0], type(exc).__name__)
        return None

    async def _dexscreener(self, mint: str) -> Optional[float]:
        pair = (await dexscreener_pairs(await self.session(), [mint])).get(mint)
        return _num(pair["priceUsd"]) if pair else None

    async def _coingecko(self, mint: str) -> Optional[float]:
        coin = self.COINGECKO_IDS.get(mint)
        if not coin:
            return None
        data = await self._get_json("https://api.coingecko.com/api/v3/simple/price",
                                    params={"ids": coin, "vs_currencies": "usd"})
        return _num((data or {}).get(coin, {}).get("usd")) or None

    async def _jupiter(self, mint: str) -> Optional[float]:
        data = await self._get_json(JUPITER_PRICE_URL, params={"ids": mint}, headers=jupiter_endpoint()[1])
        return _num(((data or {}).get(mint) or {}).get("usdPrice")) or None


class PumpFunMonitor:
    """Newly promoted Solana tokens (DexScreener token profiles) that pass the entry filters."""

    FETCH_INTERVAL_S = 30.0
    SEEN_TTL_S = 3600.0
    MIN_LIQUIDITY_USD = 3000.0

    def __init__(self, prices: PriceClient, min_liquidity_usd: float = 1000.0, min_volume_24h: float = 5000.0):
        self._prices = prices
        self.min_liquidity_usd = min_liquidity_usd
        self.min_volume_24h = min_volume_24h
        self._seen: Dict[str, float] = {}
        self._last_fetch = 0.0

    async def get_new_tokens(self) -> List[Dict]:
        now = time.monotonic()
        if self._last_fetch and now - self._last_fetch < self.FETCH_INTERVAL_S:
            return []
        self._last_fetch = now
        self._seen = {m: t for m, t in self._seen.items() if now - t < self.SEEN_TTL_S}
        session = await self._prices.session()
        try:
            async with session.get("https://api.dexscreener.com/token-profiles/latest/v1") as resp:
                if resp.status != 200:
                    logger.warning("DexScreener token profiles: HTTP %s", resp.status)
                    return []
                profiles = await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.warning("DexScreener token profiles: %s", type(exc).__name__)
            return []
        mints = [p["tokenAddress"] for p in profiles if isinstance(p, dict)
                 and p.get("chainId") == "solana" and p.get("tokenAddress")
                 and p["tokenAddress"] not in self._seen] if isinstance(profiles, list) else []
        rejected: Dict[str, int] = {}
        qualified = []
        for mint, pair in (await dexscreener_pairs(session, mints)).items():
            token = self._describe(mint, pair)
            reason = self.reject_reason(token)
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
                continue
            self._seen[mint] = now
            qualified.append(token)
        if mints:
            logger.info("Pump.fun scan: %d candidates, %d qualify, rejected %s", len(mints), len(qualified), rejected)
        return qualified

    @staticmethod
    def _describe(mint: str, pair: Dict) -> Dict:
        base, txns, change = pair.get("baseToken") or {}, pair.get("txns") or {}, pair.get("priceChange") or {}
        m5, h1 = txns.get("m5") or {}, txns.get("h1") or {}
        return {
            "mint": mint,
            "symbol": base.get("symbol") or "UNKNOWN",
            "name": base.get("name") or "",
            "price_usd": _num(pair.get("priceUsd")),
            "liquidity_usd": _num((pair.get("liquidity") or {}).get("usd")),
            "volume_24h": _num((pair.get("volume") or {}).get("h24")),
            "price_change_24h": _num(change.get("h24")),
            "price_change_5m": _num(change.get("m5")),
            "buys_5m": int(_num(m5.get("buys"))), "sells_5m": int(_num(m5.get("sells"))),
            "buys_1h": int(_num(h1.get("buys"))), "sells_1h": int(_num(h1.get("sells"))),
            "market_cap": _num(pair.get("marketCap") or pair.get("fdv")),
            "pair_created_at": pair.get("pairCreatedAt"),
            "dex": pair.get("dexId"),
        }

    def reject_reason(self, t: Dict) -> Optional[str]:
        liq, vol = t["liquidity_usd"], t["volume_24h"]
        if t["price_usd"] <= 0:
            return "no price"
        if liq < max(self.min_liquidity_usd, self.MIN_LIQUIDITY_USD):
            return "liquidity"
        if vol < self.min_volume_24h or vol < 0.5 * liq or (vol < 10_000 and liq < 20_000):
            return "volume"
        if vol > 50 * liq:
            return "wash volume"
        if t["price_change_24h"] < -10 or t["price_change_5m"] < -5:
            return "falling"
        if t["price_change_24h"] > 500:
            return "already pumped"
        if t["buys_5m"] < 3 or t["sells_5m"] > 2 * t["buys_5m"] or t["sells_1h"] > 1.5 * t["buys_1h"]:
            return "sell pressure"
        if t["market_cap"] and not 5_000 <= t["market_cap"] <= 10_000_000:
            return "market cap"
        return None
