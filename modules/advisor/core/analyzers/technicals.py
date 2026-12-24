"""Daily-bar technicals shared by every price-based analyzer. Pure, no I/O."""

from __future__ import annotations

import math
from typing import Optional

from modules.advisor.core.models import Direction

MIN_BARS = 20


def rsi(close, period: int = 14):
    """0-100 series; 50 when the price did not move at all."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta).clip(lower=0).rolling(period).mean()
    return (100 * gain / (gain + loss)).where(gain + loss != 0, 50.0)


def rsi_vote(value: float) -> int:
    """Overbought votes down, oversold votes up."""
    return -1 if value > 70 else 1 if value < 30 else 0


def sma_vote(sma20, sma50) -> int:
    """0 when the averages are equal, which includes 'too little history'."""
    return int(sma20 > sma50) - int(sma20 < sma50)


def atr_pct(high, low, close, period: int = 14) -> Optional[float]:
    """ATR as a fraction of the last close, or None."""
    prev = close.shift(1)
    true_range = (high - low).combine((high - prev).abs(), max).combine((low - prev).abs(), max)
    value = float(true_range.rolling(period).mean().iloc[-1]) / float(close.iloc[-1])
    return value if math.isfinite(value) and value > 0 else None


def vote_direction(*votes: int) -> Direction:
    total = sum(votes)
    return Direction.LONG if total > 0 else Direction.SHORT if total < 0 else Direction.NEUTRAL


def compute_technicals(df, keep_bars: int) -> Optional[dict]:
    """SMA, RSI, Bollinger, relative volume and ATR from lowercase OHLCV bars.

    Returns None with fewer than MIN_BARS usable bars. `close` is always the
    newest price, even when the newest bar is too young to feed the indicators.
    """
    df = df.dropna(subset=["close"]).sort_index()
    df = df[df["close"] > 0]
    if len(df) < MIN_BARS:
        return None
    last_close = float(df["close"].iloc[-1])
    volume = df["volume"].fillna(0.0) if "volume" in df.columns else None
    if volume is not None and len(df) > MIN_BARS \
            and volume.iloc[-1] < 0.3 * volume.iloc[-6:-1].mean():
        df, volume = df.iloc[:-1], volume.iloc[:-1]  # session still in progress

    close = df["close"]
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50 if len(close) >= 50 else 20).mean()
    std = close.rolling(20).std().iloc[-1]
    mid = sma20.iloc[-1]
    upper, lower = mid + 2 * std, mid - 2 * std
    rsi_value = float(rsi(close).iloc[-1])
    if last_close > upper:
        bb_signal = -1  # overextended
    elif last_close < lower:
        bb_signal = 1
    else:
        bb_signal = int(last_close > mid) - int(last_close < mid)

    vol_ratio = 1.0
    if volume is not None:
        average = float(volume.rolling(20).mean().iloc[-1])
        if average > 0:
            vol_ratio = float(volume.iloc[-1]) / average
    columns = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    return {
        "close": last_close,
        "sma20": float(mid),
        "sma50": float(sma50.iloc[-1]),
        "rsi": rsi_value,
        "bb_upper": float(upper),
        "bb_lower": float(lower),
        "bb_mid": float(mid),
        "sma_signal": sma_vote(mid, sma50.iloc[-1]),
        "rsi_signal": rsi_vote(rsi_value),
        "bb_signal": bb_signal,
        "vol_ratio": vol_ratio,
        "atr_pct": atr_pct(df["high"], df["low"], close),
        "df": df[columns].tail(keep_bars),
    }
