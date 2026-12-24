"""Daily OHLCV loaders shared by the analyzers. Synchronous: run in a thread."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

HISTORY_DAYS = 790  # longest horizon (2 years) plus indicator warm-up


def _ohlcv(df: Any) -> Any:
    if df is None or getattr(df, "empty", True):
        return None
    df = df.rename(columns=lambda c: str(c).lower())
    return df[[c for c in ("open", "high", "low", "close", "volume") if c in df.columns]]


def yfinance_daily(symbol: str) -> Any:
    """Bars up to and including the session in progress, or None."""
    import yfinance as yf

    # No `end`: yfinance treats it as exclusive, which would drop today.
    start = datetime.now(timezone.utc) - timedelta(days=HISTORY_DAYS)
    return _ohlcv(yf.Ticker(symbol).history(
        start=start.strftime("%Y-%m-%d"), interval="1d", auto_adjust=True, timeout=15))


def borsapy_daily(ticker: str, period: str = "2y") -> Any:
    """BIST bars from borsapy (TradingView feed), or None."""
    import borsapy

    return _ohlcv(borsapy.Ticker(ticker).history(period=period, interval="1d"))


def last_close(df: Any) -> Optional[float]:
    if df is None:
        return None
    close = df["close"].dropna()
    return float(close.iloc[-1]) if len(close) else None
