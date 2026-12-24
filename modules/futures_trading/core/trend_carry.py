"""Daily trend + funding-carry score. Pure functions, no I/O.

score = 0.5 * mean(sign(return over each lookback)) + carry, in [-1.5, 1.5]

carry is +1 for the quarter of the universe with the lowest funding over the
last week (longs are paid most, or pay least), -1 for the highest quarter.
Positive score means long. Evidence and limits: modules/futures_trading/CLAUDE.md.
"""
from dataclasses import dataclass
from typing import Dict, List, Sequence

ATR_DAYS = 14


@dataclass(frozen=True)
class Signal:
    symbol: str
    score: float
    trend: float
    carry: int
    funding_sum: float
    atr_pct: float
    close: float


def trend_component(closes: Sequence[float], lookbacks: Sequence[int]) -> float:
    last = closes[-1]
    signs = [(last > closes[-1 - n]) - (last < closes[-1 - n]) for n in lookbacks]
    return sum(signs) / len(signs)


def atr_pct(candles: Sequence[Sequence[float]], days: int = ATR_DAYS) -> float:
    """Mean true range of the last `days` candles as a fraction of the last close."""
    ranges = []
    for prev, cur in zip(candles[-days - 1:-1], candles[-days:]):
        high, low, prev_close = cur[2], cur[3], prev[4]
        ranges.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    return sum(ranges) / len(ranges) / candles[-1][4]


def carry_components(funding: Dict[str, float]) -> Dict[str, int]:
    k = max(1, round(len(funding) / 4))
    ranked = sorted(funding, key=lambda s: (funding[s], s))
    low, high = set(ranked[:k]), set(ranked[-k:])
    return {s: (s in low) - (s in high) for s in ranked}


def score_universe(candles: Dict[str, List[list]], funding: Dict[str, float],
                   lookbacks: Sequence[int]) -> Dict[str, Signal]:
    """Signals for every symbol that has funding data and enough daily history."""
    need = max(max(lookbacks), ATR_DAYS) + 1
    usable = {s: c for s, c in candles.items() if len(c) >= need and s in funding}
    carry = carry_components({s: funding[s] for s in usable}) if usable else {}
    out = {}
    for s, c in usable.items():
        closes = [row[4] for row in c]
        t = trend_component(closes, lookbacks)
        out[s] = Signal(symbol=s, score=0.5 * t + carry[s], trend=t, carry=carry[s],
                        funding_sum=funding[s], atr_pct=atr_pct(c), close=closes[-1])
    return out
