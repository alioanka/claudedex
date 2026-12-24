"""Public perp market data for stat_arb: Bybit first, Binance USD-M second, no keys.

One venue per symbol and per call. The bar still forming is never returned as a
close; its latest price is returned separately as the price to trade at.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import aiohttp

logger = logging.getLogger("StatArbModule.Data")

BYBIT = "https://api.bybit.com/v5/market"
BINANCE = "https://fapi.binance.com/fapi/v1"
_TIMEOUT = aiohttp.ClientTimeout(total=10)

# timeframe -> (bybit interval, binance interval, seconds per bar)
TIMEFRAMES = {
    "15m": ("15", "15m", 900),
    "30m": ("30", "30m", 1800),
    "1h": ("60", "1h", 3600),
    "4h": ("240", "4h", 14400),
    "1d": ("D", "1d", 86400),
}


@dataclass(frozen=True)
class Bars:
    closes: List[float]   # closed bars, oldest first
    last_ts: int          # start of the last closed bar, epoch seconds
    price: float          # latest traded price


def compact_symbol(symbol: str) -> str:
    """'BTC/USDT' -> 'BTCUSDT'."""
    return symbol.replace("/", "").replace("-", "").upper().strip()


def last_closed_bar(timeframe: str, now: float) -> int:
    """Start time of the newest bar that is complete at `now`."""
    sec = TIMEFRAMES[timeframe][2]
    return (int(now) // sec - 1) * sec


def parse_bars(rows: List[Tuple[int, float]], timeframe: str, limit: int, now: float) -> Optional[Bars]:
    """(start ms, close) rows, oldest first -> Bars, or None if stale, short or gapped."""
    sec = TIMEFRAMES[timeframe][2]
    expected = last_closed_bar(timeframe, now)
    closed = [(ts // 1000, px) for ts, px in rows if ts // 1000 <= expected][-limit:]
    if len(closed) < limit or closed[-1][0] != expected:
        return None
    if closed[-1][0] - closed[0][0] != (limit - 1) * sec or any(px <= 0 for _, px in closed):
        return None
    return Bars([px for _, px in closed], expected, float(rows[-1][1]))


class PriceFeed:
    def __init__(self, request_spacing_s: float = 0.25):
        self.request_spacing_s = max(0.0, float(request_spacing_s))
        self._session: Optional[aiohttp.ClientSession] = None

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _get(self, url: str, params: dict):
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=_TIMEOUT)
        await asyncio.sleep(self.request_spacing_s)
        try:
            async with self._session.get(url, params=params) as r:
                r.raise_for_status()
                return await r.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
            logger.debug("GET %s failed: %s", url, type(e).__name__)
            return None

    async def get_bars(self, symbol: str, timeframe: str, limit: int) -> Optional[Bars]:
        """Exactly `limit` closed bars ending with the newest complete one, or None."""
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"unsupported timeframe {timeframe!r}")
        bybit_tf, binance_tf, _ = TIMEFRAMES[timeframe]
        pair, count = compact_symbol(symbol), min(limit + 1, 1000)
        body = await self._get(f"{BYBIT}/kline", {"category": "linear", "symbol": pair,
                                                  "interval": bybit_tf, "limit": count})
        rows = ((body or {}).get("result") or {}).get("list") or []
        bars = parse_bars([(int(r[0]), float(r[4])) for r in reversed(rows)], timeframe, limit, time.time())
        if bars is None:
            rows = await self._get(f"{BINANCE}/klines", {"symbol": pair, "interval": binance_tf, "limit": count})
            rows = rows if isinstance(rows, list) else []
            bars = parse_bars([(int(r[0]), float(r[4])) for r in rows], timeframe, limit, time.time())
        return bars

    async def funding_sum(self, symbol: str, start_s: float, end_s: float) -> Optional[float]:
        """Sum of funding rates settled in (start, end], or None if unavailable."""
        window = {"symbol": compact_symbol(symbol), "limit": 200}
        lo, hi = int(start_s * 1000) + 1, int(end_s * 1000)
        body = await self._get(f"{BYBIT}/funding/history", {**window, "category": "linear",
                                                            "startTime": lo, "endTime": hi})
        rows = ((body or {}).get("result") or {}).get("list")
        if rows is not None:
            return sum(float(r["fundingRate"]) for r in rows)
        rows = await self._get(f"{BINANCE}/fundingRate", {**window, "startTime": lo, "endTime": hi})
        return sum(float(r["fundingRate"]) for r in rows) if isinstance(rows, list) else None
