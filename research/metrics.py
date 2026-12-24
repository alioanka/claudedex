"""Performance statistics on daily returns, including the deflated Sharpe ratio."""
import math
from statistics import NormalDist
from typing import Dict

import numpy as np

_N = NormalDist()
EULER = 0.5772156649015329


def sharpe(r: np.ndarray) -> float:
    """Annualised."""
    r = np.asarray(r, float)
    sd = r.std(ddof=1) if len(r) > 2 else 0.0
    return float(r.mean() / sd * math.sqrt(365)) if sd > 0 else 0.0


def max_drawdown(r: np.ndarray) -> float:
    eq = np.concatenate([[1.0], np.cumprod(1.0 + np.asarray(r, float))])
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def probabilistic_sharpe(r: np.ndarray, benchmark_annual: float = 0.0) -> float:
    """P(true Sharpe > benchmark), allowing for skew, fat tails and sample length."""
    r = np.asarray(r, float)
    n, sd = len(r), r.std(ddof=1)
    if n < 30 or sd <= 0:
        return float("nan")
    sr, sr0 = r.mean() / sd, benchmark_annual / math.sqrt(365)
    z = (r - r.mean()) / r.std()
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    denom = math.sqrt(max(1e-12, 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2))
    return _N.cdf((sr - sr0) * math.sqrt(n - 1) / denom)


def expected_max_sharpe(dispersion: float, n_trials: int) -> float:
    """Annualised Sharpe the best of N skill-less trials would show by luck.

    `dispersion` is the standard deviation of annualised Sharpe across trials.
    """
    if n_trials < 2:
        return 0.0
    return dispersion * ((1 - EULER) * _N.inv_cdf(1 - 1 / n_trials)
                         + EULER * _N.inv_cdf(1 - 1 / (n_trials * math.e)))


def deflated_sharpe(r: np.ndarray, dispersion: float, n_trials: int) -> float:
    """Probabilistic Sharpe against the luck benchmark (Bailey & Lopez de Prado 2014)."""
    return probabilistic_sharpe(r, expected_max_sharpe(dispersion, n_trials))


def summary(r: np.ndarray) -> Dict[str, float]:
    r = np.asarray(r, float)
    years = len(r) / 365
    total = float(np.prod(1 + r) - 1)
    return {"days": len(r), "sharpe": sharpe(r), "total": total,
            "cagr": (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1.0,
            "vol": float(r.std(ddof=1) * math.sqrt(365)) if len(r) > 2 else 0.0,
            "maxdd": max_drawdown(r), "psr0": probabilistic_sharpe(r)}
