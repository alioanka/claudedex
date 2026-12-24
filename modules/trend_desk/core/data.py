"""Public perp market data for the trend desk. Bybit first, Binance USD-M second, no keys.

Every call answers from ONE venue, so prices and funding are never mixed.
"""
import asyncio
import logging
from typing import Dict, List, Optional, Tuple

import aiohttp

logger = logging.getLogger("TrendDeskModule.Data")

DAY = 86_400
BYBIT = "https://api.bybit.com/v5/market"
BINANCE = "https://fapi.binance.com/fapi/v1"
Settlement = Tuple[int, float]      # epoch ms, rate


def daily_closes(rows: List[Tuple[int, float]], today: int, days: int) -> Optional[List[float]]:
    """(start ms, close) candles -> closes of the `days` days before `today`, or None.

    `today` is a day number (epoch seconds // 86400); its candle is still forming.
    """
    by_day = {ts // 1000 // DAY: close for ts, close in rows}
    closes = [by_day.get(d) for d in range(today - days, today)]
    return None if any(c is None or c <= 0 for c in closes) else closes


def daily_funding(settlements: List[Settlement], today: int, days: int) -> List[float]:
    """Rates summed per UTC day; a settlement at 00:00 belongs to the day it starts."""
    out = [0.0] * days
    for ts, rate in settlements:
        i = ts // 1000 // DAY - (today - days)
        if 0 <= i < days:
            out[i] += rate
    return out


class MarketData:
    def __init__(self, spacing_s: float = 0.1):
        self.spacing_s = spacing_s
        self._session: Optional[aiohttp.ClientSession] = None

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _get(self, url: str, **params):
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        await asyncio.sleep(self.spacing_s)
        try:
            async with self._session.get(url, params=params) as r:
                r.raise_for_status()
                return await r.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
            logger.debug("GET %s failed: %s", url, type(e).__name__)
            return None

    async def _bybit(self, path: str, **params) -> Optional[list]:
        body = await self._get(f"{BYBIT}/{path}", category="linear", **params)
        if not isinstance(body, dict) or body.get("retCode") != 0:
            return None
        return (body.get("result") or {}).get("list")

    # ---- one venue ----------------------------------------------------------
    async def _prices(self, venue: str) -> Dict[str, float]:
        if venue == "bybit":
            rows, field = await self._bybit("tickers"), "lastPrice"
        else:
            rows, field = await self._get(f"{BINANCE}/ticker/price"), "price"
        return {r["symbol"]: float(r[field]) for r in rows or [] if r.get(field)}

    async def _candles(self, venue: str, symbol: str, days: int) -> Optional[List[Tuple[int, float]]]:
        if venue == "bybit":
            rows = await self._bybit("kline", symbol=symbol, interval="D", limit=days + 1)
        else:
            rows = await self._get(f"{BINANCE}/klines", symbol=symbol, interval="1d", limit=days + 1)
        return [(int(r[0]), float(r[4])) for r in rows] if isinstance(rows, list) else None

    async def _settlements(self, venue: str, symbol: str, after_ms: int, until_ms: int) -> Optional[List[Settlement]]:
        window = dict(symbol=symbol, startTime=after_ms + 1, endTime=until_ms, limit=200)
        if venue == "bybit":
            rows, field = await self._bybit("funding/history", **window), "fundingRateTimestamp"
        else:
            rows, field = await self._get(f"{BINANCE}/fundingRate", **window), "fundingTime"
        return [(int(r[field]), float(r["fundingRate"])) for r in rows] if isinstance(rows, list) else None

    # ---- public -------------------------------------------------------------
    async def prices(self, symbols: List[str]) -> Dict[str, float]:
        for venue in ("bybit", "binance"):
            found = await self._prices(venue)
            if any(s in found for s in symbols):
                return {s: found[s] for s in symbols if found.get(s, 0) > 0}
        return {}

    async def settlements(self, symbols: List[str], after_ms: int, until_ms: int) -> Optional[Dict[str, List[Settlement]]]:
        """Funding settled in (after, until] for every symbol, or None if any is missing."""
        for venue in ("bybit", "binance"):
            out = {}
            for s in symbols:
                rows = await self._settlements(venue, s, after_ms, until_ms)
                if rows is None:
                    break
                out[s] = rows
            else:
                return out
        return None

    async def history(self, symbols: List[str], today: int, days: int,
                      funding_days: int) -> Dict[str, Tuple[List[float], List[float]]]:
        """symbol -> (daily closes, daily funding sums), for symbols with complete data."""
        best: Dict[str, Tuple[List[float], List[float]]] = {}
        for venue in ("bybit", "binance"):
            out, failed = {}, 0
            for s in symbols:
                candles = await self._candles(venue, s, days)
                if candles is None:
                    failed += 1
                    if failed == 3 and not out:
                        break           # the venue is down, not one symbol delisted
                    continue
                closes = daily_closes(candles, today, days)
                if closes is None:
                    continue
                rates = await self._settlements(venue, s, (today - funding_days) * DAY * 1000 - 1, today * DAY * 1000 - 1)
                if rates:
                    out[s] = (closes, daily_funding(rates, today, funding_days))
            if len(out) > len(best):
                best = out
            if len(best) == len(symbols):
                break
        return best
