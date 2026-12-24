"""Target weights for the trend desk. Pure functions, no I/O.

research/backtest.py and the running engine both call target_weights() with the
history available at the decision, so the tested strategy is the running one.

Inputs are (days x symbols) arrays, oldest row first, last row = last CLOSED
UTC day. `funding` holds the sum of funding rates settled within each day.
Weights are signed fractions of equity.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np

YEAR_DAYS = 365
SLEEVES = ("trend", "xsmom", "carry")


@dataclass(frozen=True)
class Params:
    sleeves: Tuple[str, ...] = SLEEVES
    trend_lookbacks: Tuple[int, ...] = (7, 28, 84)
    xsmom_lookback: int = 28
    carry_lookback: int = 7
    vol_days: int = 30
    portfolio_vol_days: int = 60
    target_vol: float = 0.15        # annualised, whole book
    max_gross: float = 2.0
    max_symbol_weight: float = 0.25
    min_universe: int = 8
    long_only: bool = False

    @property
    def history_days(self) -> int:
        """Rows of closes needed for a decision."""
        return max(*self.trend_lookbacks, self.xsmom_lookback, self.carry_lookback,
                   self.vol_days, self.portfolio_vol_days) + 1


def usable_symbols(closes: np.ndarray, funding: np.ndarray, p: Params) -> np.ndarray:
    """Mask of symbols with complete recent history."""
    if len(closes) < p.history_days:
        return np.zeros(closes.shape[1], dtype=bool)
    c, f = closes[-p.history_days:], funding[-p.carry_lookback:]
    moved = np.ptp(np.nan_to_num(c), axis=0) > 0
    return np.isfinite(c).all(0) & (np.nan_to_num(c) > 0).all(0) & np.isfinite(f).all(0) & moved


def _trend(c: np.ndarray, vol: np.ndarray, p: Params) -> np.ndarray:
    score = np.mean([np.sign(c[-1] / c[-1 - n] - 1.0) for n in p.trend_lookbacks], axis=0)
    return score / vol


def _rank_neutral(score: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Long high scores, short low ones, linearly by rank, equal money each side."""
    # Average ranks for ties: symbols often share the exact default funding rate.
    order = np.sort(score)
    rank = (np.searchsorted(order, score, "left") + np.searchsorted(order, score, "right")) / 2.0
    raw = (rank - len(score) / 2.0) / vol
    longs, shorts = raw[raw > 0].sum(), -raw[raw < 0].sum()
    if longs <= 0 or shorts <= 0:
        return np.zeros_like(raw)
    return np.where(raw > 0, raw / longs, raw / shorts)


def _scale_to_vol(w: np.ndarray, returns: np.ndarray, target: float) -> np.ndarray:
    """Scale by the volatility these exact weights would have had recently."""
    vol = float(np.std(returns @ w, ddof=1)) * YEAR_DAYS ** 0.5
    return w * (target / vol) if vol > 1e-9 else np.zeros_like(w)


def target_weights(closes: np.ndarray, funding: np.ndarray, p: Params = Params()) -> np.ndarray:
    out = np.zeros(closes.shape[1])
    ok = usable_symbols(closes, funding, p)
    if ok.sum() < p.min_universe:
        return out
    c, f = closes[-p.history_days:, ok], funding[-p.carry_lookback:, ok]
    returns = c[1:] / c[:-1] - 1.0
    vol = np.maximum(np.std(returns[-p.vol_days:], axis=0, ddof=1) * YEAR_DAYS ** 0.5, 0.10)
    recent = returns[-p.portfolio_vol_days:]

    parts = {
        "trend": lambda: _trend(c, vol, p),
        "xsmom": lambda: _rank_neutral(c[-1] / c[-1 - p.xsmom_lookback] - 1.0, vol),
        "carry": lambda: _rank_neutral(-f.sum(0), vol),
    }
    w = sum(_scale_to_vol(parts[s](), recent, p.target_vol) for s in p.sleeves)
    if p.long_only:
        w = np.maximum(w, 0.0)
    w = _scale_to_vol(w, recent, p.target_vol)
    w = np.clip(w, -p.max_symbol_weight, p.max_symbol_weight)
    gross = np.abs(w).sum()
    if gross > p.max_gross:
        w *= p.max_gross / gross
    out[ok] = w
    return out
