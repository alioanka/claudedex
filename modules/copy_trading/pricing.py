"""USD prices for copy trading. An unknown price is None, never a guess."""
import logging
import time
from typing import Dict, Iterable, Optional, Tuple

import aiohttp

from modules.copy_trading.chains import WRAPPED_NATIVE, WSOL_MINT

logger = logging.getLogger("CopyTradingEngine")

COINGECKO_URL = "https://api.coingecko.com/api/v3/simple/price"
DEXSCREENER_URL = "https://api.dexscreener.com/tokens/v1/{chain}/{tokens}"
DEXSCREENER_BATCH = 30
COINGECKO_IDS = {
    'solana': 'solana', 'ethereum': 'ethereum', 'base': 'ethereum',
    'arbitrum': 'ethereum', 'optimism': 'ethereum', 'bsc': 'binancecoin',
    'polygon': 'polygon-ecosystem-token', 'avalanche': 'avalanche-2',
}
# Below this a quoted price is one trade away from anything.
MIN_LIQUIDITY_USD = 1000.0


class PriceFetcher:
    TTL_S = 60.0
    # A native coin rarely moves enough in ten minutes to matter for sizing; an
    # older price is treated as unknown.
    MAX_STALE_S = 600.0

    def __init__(self):
        self._native: Dict[str, Tuple[float, float]] = {}
        self._timeout = aiohttp.ClientTimeout(total=8)

    async def native_usd(self, chain: str) -> Optional[float]:
        """USD price of the chain's gas coin."""
        coin = COINGECKO_IDS.get(chain)
        if not coin:
            return None
        now = time.monotonic()
        cached = self._native.get(coin)
        if cached and now - cached[1] < self.TTL_S:
            return cached[0]
        price = await self._coingecko(coin)
        if price is None:
            token = WSOL_MINT if chain == 'solana' else WRAPPED_NATIVE.get(chain)
            if token:
                price = (await self.token_prices(chain, [token])).get(token)
        if price:
            self._native[coin] = (price, now)
            return price
        if cached and now - cached[1] < self.MAX_STALE_S:
            return cached[0]
        return None

    async def _coingecko(self, coin: str) -> Optional[float]:
        try:
            async with aiohttp.ClientSession(timeout=self._timeout) as session:
                async with session.get(COINGECKO_URL, params={
                        'ids': coin, 'vs_currencies': 'usd'}) as resp:
                    if resp.status != 200:
                        return None
                    data = await resp.json(content_type=None)
            return float(data[coin]['usd']) or None
        except Exception as e:
            logger.debug("CoinGecko price for %s unavailable: %s", coin, type(e).__name__)
            return None

    async def token_prices(self, chain: str, tokens: Iterable[str]) -> Dict[str, float]:
        """Price in each token's deepest pool; tokens without a real pool are absent."""
        prices, _ = await self.token_markets(chain, tokens)
        return prices

    async def token_markets(
        self, chain: str, tokens: Iterable[str]
    ) -> Tuple[Dict[str, float], bool]:
        """(prices, complete). ``complete`` is False when the source failed, so a
        missing token cannot be read as "has no market"."""
        wanted = list(dict.fromkeys(tokens))
        prices: Dict[str, float] = {}
        complete = True
        async with aiohttp.ClientSession(timeout=self._timeout) as session:
            for i in range(0, len(wanted), DEXSCREENER_BATCH):
                batch = wanted[i:i + DEXSCREENER_BATCH]
                try:
                    async with session.get(DEXSCREENER_URL.format(
                            chain=chain, tokens=','.join(batch))) as resp:
                        pairs = await resp.json(content_type=None) if resp.status == 200 else None
                except Exception as e:
                    logger.debug("DexScreener prices unavailable: %s", type(e).__name__)
                    pairs = None
                if not isinstance(pairs, list):
                    complete = False
                    continue
                prices.update(_deepest_prices(pairs, batch))
        return prices, complete


def _deepest_prices(pairs: list, tokens: Iterable[str]) -> Dict[str, float]:
    by_key = {t.lower(): t for t in tokens}
    best: Dict[str, Tuple[float, float]] = {}
    for pair in pairs:
        try:
            token = by_key.get(pair['baseToken']['address'].lower())
            price = float(pair.get('priceUsd') or 0)
            liquidity = float((pair.get('liquidity') or {}).get('usd') or 0)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        if not token or price <= 0 or liquidity < MIN_LIQUIDITY_USD:
            continue
        if liquidity > best.get(token, (0.0, 0.0))[0]:
            best[token] = (liquidity, price)
    return {token: price for token, (_, price) in best.items()}
