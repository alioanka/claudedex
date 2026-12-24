"""Does a module make money after costs? Statistics over closed trades, no I/O."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

import numpy as np

from modules.capital_guard.core.sources import Trade

PROVEN, INCONCLUSIVE, NEGATIVE = "PROVEN", "INCONCLUSIVE", "NEGATIVE"


@dataclass
class Evidence:
    verdict: str = INCONCLUSIVE
    basis: str = "all"  # 'live', or 'all' for paper and live together
    n: int = 0
    n_live: int = 0
    expectancy_usd: Optional[float] = None
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None
    profit_factor: Optional[float] = None  # None: no losing trade
    max_drawdown_usd: Optional[float] = None
    psr: Optional[float] = None
    first_at: Optional[datetime] = None
    last_at: Optional[datetime] = None
    reasons: List[str] = field(default_factory=list)


def block_bootstrap_ci(pnl: np.ndarray, resamples: int, seed: int = 7) -> tuple:
    """95% interval of the mean from a moving-block bootstrap.

    Trades cluster (same signal, same market move), so whole blocks of about
    n^(1/3) neighbours are resampled instead of single trades. The seed is
    fixed: the same trades always give the same verdict.
    """
    n = len(pnl)
    block = max(1, round(n ** (1 / 3)))
    prefix = np.concatenate(([0.0], np.cumsum(pnl)))
    block_means = (prefix[block:] - prefix[:-block]) / block
    blocks = math.ceil(n / block)
    picks = np.random.default_rng(seed).integers(0, len(block_means), size=(resamples, blocks))
    low, high = np.percentile(block_means[picks].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def probabilistic_sharpe(pnl: np.ndarray) -> Optional[float]:
    """Probability that the true Sharpe ratio is above 0, allowing for skew and
    fat tails (Bailey and Lopez de Prado)."""
    sd = pnl.std(ddof=1)
    if not sd > 0:
        return None
    z = (pnl - pnl.mean()) / pnl.std()
    sharpe = pnl.mean() / sd
    spread = 1 - (z ** 3).mean() * sharpe + ((z ** 4).mean() - 1) / 4 * sharpe ** 2
    if spread <= 0:
        return None
    return 0.5 * (1 + math.erf(sharpe * math.sqrt((len(pnl) - 1) / spread) / math.sqrt(2)))


def judge(trades: Sequence[Trade], cfg: Dict[str, float], basis: str) -> Evidence:
    pnl = np.array([t.pnl for t in trades], dtype=float)
    ev = Evidence(basis=basis, n=len(pnl), n_live=sum(t.live for t in trades))
    if not len(pnl):
        ev.reasons.append("no closed trades")
        return ev
    ev.first_at, ev.last_at = trades[0].closed_at, trades[-1].closed_at
    ev.expectancy_usd = float(pnl.mean())
    curve = np.concatenate(([0.0], np.cumsum(pnl)))
    ev.max_drawdown_usd = float((np.maximum.accumulate(curve) - curve).max())
    lost = float(-pnl[pnl < 0].sum())
    ev.profit_factor = float(pnl[pnl > 0].sum()) / lost if lost > 0 else None
    if len(pnl) >= 10:
        ev.ci_low, ev.ci_high = block_bootstrap_ci(pnl, int(cfg["bootstrap_resamples"]))
        ev.psr = probabilistic_sharpe(pnl)

    if len(pnl) >= cfg["edge_min_trades_negative"] and ev.ci_high is not None and ev.ci_high < 0:
        ev.verdict = NEGATIVE
        ev.reasons.append("the whole confidence interval is below zero")
        return ev

    days = (ev.last_at - ev.first_at).total_seconds() / 86400
    checks = (
        (len(pnl) >= cfg["edge_min_trades"],
         f"{len(pnl)} of {cfg['edge_min_trades']:.0f} trades"),
        (days >= cfg["edge_min_days"], f"{days:.1f} of {cfg['edge_min_days']:.0f} days"),
        (ev.ci_low is not None and ev.ci_low > 0, "the confidence interval includes zero"),
        # A record without one loss says more about the bookkeeping than the edge.
        (ev.profit_factor is not None, "not a single losing trade: check the accounting"),
        (ev.profit_factor is None or ev.profit_factor >= cfg["edge_min_profit_factor"],
         "profit factor too low"),
        (ev.psr is not None and ev.psr >= 0.95, "probabilistic Sharpe below 0.95"),
    )
    ev.reasons = [why for ok, why in checks if not ok]
    if not ev.reasons:
        ev.verdict = PROVEN
    return ev


def assess(trades: Sequence[Trade], cfg: Dict[str, float]) -> Evidence:
    """Real trades decide as soon as they say something; until then paper and
    real trades together."""
    live = [t for t in trades if t.live]
    if live:
        ev = judge(live, cfg, "live")
        if ev.verdict == NEGATIVE or ev.n >= cfg["edge_min_trades"]:
            return ev
    return judge(trades, cfg, "all")
