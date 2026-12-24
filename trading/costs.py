"""
Round-trip cost model for spot swaps on constant-product DEX pools.

One model for paper fills, exits and the pre-entry cost gate, so that a
paper result means what the same trade would have cost on-chain.
"""

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, Dict, Optional

logger = logging.getLogger(__name__)

DEFAULT_LP_FEE = 0.003
BUY_GAS_UNITS = 180_000
SELL_GAS_UNITS = 230_000   # swap 180k plus the one-off approval, 50k

# USD for one 200k-gas swap when neither the RPC nor a native price answers.
# Deliberately on the expensive side: under-costing makes losers look fine.
_FALLBACK_SWAP_USD = {
    'ethereum': 4.0, 'bsc': 0.25, 'base': 0.03, 'arbitrum': 0.05, 'optimism': 0.05,
    'polygon': 0.03, 'avalanche': 0.10, 'solana': 0.05, 'pulsechain': 0.05,
    'monad': 0.05, 'fantom': 0.05, 'cronos': 0.15,
}
_FALLBACK_UNITS = 200_000


def price_impact(size_usd: float, liquidity_usd: float) -> float:
    """Fraction lost to impact on x*y=k: size / (one side + size)."""
    if size_usd <= 0:
        return 0.0
    if liquidity_usd <= 0:
        return 1.0
    return size_usd / (liquidity_usd / 2 + size_usd)


@dataclass
class Fill:
    price: float      # effective USD per token after fee, impact and tax
    amount: float     # tokens received (buy) or sold (sell)
    value_usd: float  # USD paid (buy) or received (sell), before gas
    impact: float
    lp_fee: float
    tax: float
    gas_usd: float

    @property
    def slippage(self) -> float:
        return 1 - (1 - self.lp_fee) * (1 - self.impact) * (1 - self.tax)

    def as_metadata(self) -> Dict[str, float]:
        return {k: round(v, 10) for k, v in asdict(self).items() if k not in ('amount',)}


def buy_fill(market_price: float, usd: float, liquidity_usd: float, gas_usd: float,
             tax: float = 0.0, lp_fee: float = DEFAULT_LP_FEE) -> Fill:
    if market_price <= 0 or usd <= 0:
        raise ValueError("buy needs a positive price and size")
    impact = price_impact(usd, liquidity_usd)
    amount = usd / market_price * (1 - lp_fee) * (1 - impact) * (1 - tax)
    if amount <= 0:
        raise ValueError("pool cannot fill this buy")
    return Fill(usd / amount, amount, usd, impact, lp_fee, tax, gas_usd)


def sell_fill(market_price: float, amount: float, liquidity_usd: float, gas_usd: float,
              tax: float = 0.0, lp_fee: float = DEFAULT_LP_FEE) -> Fill:
    gross = max(market_price, 0.0) * amount
    impact = price_impact(gross, liquidity_usd)
    value = gross * (1 - lp_fee) * (1 - impact) * (1 - tax)
    return Fill(value / amount if amount > 0 else 0.0, amount, value, impact,
                lp_fee, tax, gas_usd)


def round_trip_cost(usd: float, liquidity_usd: float, buy_gas: float, sell_gas: float,
                    buy_tax: float = 0.0, sell_tax: float = 0.0,
                    lp_fee: float = DEFAULT_LP_FEE) -> float:
    """Fraction of `usd` lost if the price does not move at all."""
    entry = buy_fill(1.0, usd, liquidity_usd, buy_gas, buy_tax, lp_fee)
    exit_ = sell_fill(1.0, entry.amount, liquidity_usd, sell_gas, sell_tax, lp_fee)
    return (usd + buy_gas + sell_gas - exit_.value_usd) / usd


def net_pnl(cost_usd: float, proceeds_usd: float, gas_usd: float) -> Dict[str, float]:
    """PnL after gas, with the percentage taken on everything put in."""
    pnl = proceeds_usd - cost_usd - gas_usd
    return {'profit_loss': pnl,
            'profit_loss_percentage': pnl / cost_usd * 100 if cost_usd > 0 else 0.0}


class GasEstimator:
    """USD cost of a swap per chain, from live gas and native prices."""

    TTL_S = 300

    def __init__(self, gas_price_wei: Callable[[str], Awaitable[Optional[int]]],
                 native_usd: Callable[[str], Awaitable[Optional[float]]]):
        self._gas_price_wei = gas_price_wei
        self._native_usd = native_usd
        self._cache: Dict[str, Any] = {}

    async def usd(self, chain: str, units: int) -> float:
        chain = (chain or '').lower()
        hit = self._cache.get(chain)
        if hit is None or time.monotonic() - hit[1] > self.TTL_S:
            hit = (await self._per_unit(chain), time.monotonic())
            self._cache[chain] = hit
        return hit[0] * units

    async def _per_unit(self, chain: str) -> float:
        fallback = _FALLBACK_SWAP_USD.get(chain, 4.0) / _FALLBACK_UNITS
        if chain == 'solana':
            return fallback
        try:
            wei = await self._gas_price_wei(chain)
            native = await self._native_usd(chain)
        except Exception as e:
            logger.debug("gas estimate for %s failed: %s", chain, e)
            return fallback
        if not wei or not native:
            return fallback
        per_unit = wei / 1e18 * native
        # L2 execution gas excludes the L1 data fee, so never trust a quote
        # below a tenth of the fallback.
        return max(per_unit, fallback / 10)
