"""Free, read-only pool data for CLMM candidates. Fail-soft everywhere.

Primary source: DexScreener public REST (no key) — price, 24h volume, TVL,
for both EVM (Uniswap v3 pool address == pair address) and Solana (Orca).
Optional: one-time on-chain fee-tier verification for EVM pools via
config.pool_engine.PoolEngine endpoints (READ-ONLY eth_call, never sends).
"""
import logging
from typing import Any, Dict, Optional

import aiohttp

from security.redaction import redact_secrets

logger = logging.getLogger("ClmmLpModule.PoolData")

DEFAULT_DEXSCREENER_BASE = "https://api.dexscreener.com"

# DexScreener chain slug -> pool_engine provider type (EVM only).
_EVM_PROVIDER_TYPES = {
    'ethereum': 'ETHEREUM_RPC',
    'base': 'BASE_RPC',
    'arbitrum': 'ARBITRUM_RPC',
    'polygon': 'POLYGON_RPC',
    'bsc': 'BSC_RPC',
    'optimism': 'OPTIMISM_RPC',
}
# Function selectors of a Uniswap v3 pool and of ERC-20.
_FEE, _LIQUIDITY = "0xddca3f43", "0x1a686502"
_TOKEN0, _TOKEN1, _DECIMALS = "0x0dfe1681", "0xd21220a7", "0x313ce567"


class PoolDataClient:
    def __init__(self, base_url: str = DEFAULT_DEXSCREENER_BASE, timeout_s: float = 15.0):
        self.base_url = base_url.rstrip('/')
        self.timeout_s = timeout_s
        self.last_error: Optional[str] = None
        self._fee_verified: Dict[str, int] = {}  # pool -> on-chain bps
        self._decimals: Dict[str, int] = {}      # pool -> token0 + token1 decimals

    async def fetch_pool_snapshot(self, chain: str, pool_address: str) -> Optional[Dict[str, Any]]:
        """{'price','volume_24h_usd','tvl_usd'} from DexScreener, or None."""
        url = f"{self.base_url}/latest/dex/pairs/{chain}/{pool_address}"
        try:
            timeout = aiohttp.ClientTimeout(total=self.timeout_s)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url) as resp:
                    if resp.status != 200:
                        self.last_error = f"dexscreener http {resp.status}"
                        return None
                    data = await resp.json()
        except Exception as e:
            self.last_error = f"dexscreener: {type(e).__name__}: {e}"
            return None
        pairs = data.get('pairs') or ([data['pair']] if data.get('pair') else [])
        if not pairs:
            self.last_error = "dexscreener: no pair data"
            return None
        pair = pairs[0]
        try:
            price = float(pair.get('priceUsd') or 0)
            volume = float((pair.get('volume') or {}).get('h24') or 0)
            tvl = float((pair.get('liquidity') or {}).get('usd') or 0)
        except (TypeError, ValueError) as e:
            self.last_error = f"dexscreener parse: {e}"
            return None
        if price <= 0 or tvl <= 0:
            self.last_error = f"dexscreener: degenerate snapshot price={price} tvl={tvl}"
            return None
        self.last_error = None
        return {'price': price, 'volume_24h_usd': volume, 'tvl_usd': tvl,
                'base_symbol': (pair.get('baseToken') or {}).get('symbol', '?'),
                'quote_symbol': (pair.get('quoteToken') or {}).get('symbol', '?')}

    async def _eth_call(self, chain: str, to: str, data: str) -> Optional[str]:
        """Hex result of a read-only contract call, or None. Failures are logged."""
        provider_type = _EVM_PROVIDER_TYPES.get(chain.lower())
        if provider_type is None:
            return None
        from config.pool_engine import PoolEngine
        pool_engine = await PoolEngine.get_instance()
        endpoint = await pool_engine.get_endpoint(provider_type)
        if not endpoint:
            return None
        payload = {"jsonrpc": "2.0", "id": 1, "method": "eth_call",
                   "params": [{"to": to, "data": data}, "latest"]}
        try:
            timeout = aiohttp.ClientTimeout(total=self.timeout_s)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(endpoint, json=payload) as resp:
                    if resp.status == 429:
                        await pool_engine.report_rate_limit(provider_type, endpoint)
                        return None
                    resp.raise_for_status()
                    body = await resp.json()
        except Exception as e:
            # The error text carries the RPC URL, and the URL carries the API key.
            error = redact_secrets(f"{type(e).__name__}: {e}")[:200]
            await pool_engine.report_failure(provider_type, endpoint,
                                             error_type=type(e).__name__, error_message=error)
            logger.warning("eth_call on %s failed: %s", chain, error)
            return None
        await pool_engine.report_success(provider_type, endpoint)
        result = body.get("result")
        return result if result and result != "0x" else None

    async def verify_evm_fee_bps(self, chain: str, pool_address: str) -> Optional[int]:
        """On-chain fee() in bps, cached. None means unverified, not a mismatch."""
        key = f"{chain}:{pool_address.lower()}"
        if key not in self._fee_verified:
            raw = await self._eth_call(chain, pool_address, _FEE)
            if raw is None:
                return None
            self._fee_verified[key] = int(raw, 16) // 100  # hundredths of a bp
        return self._fee_verified[key]

    async def _decimals_sum(self, chain: str, pool_address: str) -> Optional[int]:
        key = f"{chain}:{pool_address.lower()}"
        if key not in self._decimals:
            total = 0
            for selector in (_TOKEN0, _TOKEN1):
                token = await self._eth_call(chain, pool_address, selector)
                raw = token and await self._eth_call(chain, "0x" + token[-40:], _DECIMALS)
                if not raw:
                    return None
                total += int(raw, 16)
            self._decimals[key] = total
        return self._decimals[key]

    async def active_liquidity(self, chain: str, pool_address: str) -> Optional[float]:
        """In-range liquidity of an EVM v3 pool in whole-token units, the units
        fee_il_math uses. None when it cannot be read."""
        if chain.lower() not in _EVM_PROVIDER_TYPES:
            return None
        decimals = await self._decimals_sum(chain, pool_address)
        raw = None if decimals is None else await self._eth_call(chain, pool_address, _LIQUIDITY)
        value = int(raw, 16) / 10 ** (decimals / 2) if raw else 0.0
        return value if value > 0 else None
