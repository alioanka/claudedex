"""Pure allocator: per-module evidence in, percentage of book out.

    raw_f_i = clamp(sharpe_i / max_sharpe, 0, 1)
    pct_i   = clamp(raw_f_i * risk_budget, floor, ceiling)

Weights are absolute. Capital that no module has earned stays in reserve; it is
never scaled up to fill the book. A module with a known loss gets 0%, one whose
edge is unproven gets the floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence


DEFAULT_MAX_SHARPE = 2.0            # annualised Sharpe at which a module gets full weight
DEFAULT_MODULE_FLOOR_PCT = 5.0      # an unproven module still gets a trial size
DEFAULT_MODULE_CEILING_PCT = 40.0   # concentration limit
DEFAULT_RESERVE_PCT = 10.0          # always uninvested
MIN_EVIDENCE_DAYS = 14
DAYS_PER_YEAR = 365                 # crypto trades every day


def conservative_sharpe(daily_pnls: Sequence[float]) -> Optional[float]:
    """Annualised Sharpe of daily P&L, one standard error below the estimate.

    The series needs one entry per calendar day, zero on idle days. None when
    it is too short or has no variance. SE of a Sharpe ratio: Lo (2002).
    """
    n = len(daily_pnls)
    if n < MIN_EVIDENCE_DAYS:
        return None
    mean = sum(daily_pnls) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in daily_pnls) / (n - 1))
    if sd == 0:
        return None
    daily = mean / sd
    error = math.sqrt((1 + daily * daily / 2) / n)
    return (daily - error) * math.sqrt(DAYS_PER_YEAR)


@dataclass
class AllocationInput:
    module: str
    enabled: bool
    sharpe: Optional[float]    # conservative_sharpe(); None = not enough evidence
    losing: bool = False       # enough evidence, and the total is negative
    evidence: str = ""         # shown to the operator


@dataclass
class AllocationProposal:
    module: str
    pct_of_book: float
    usd_amount: float
    reason: str
    raw_kelly_f: float
    components: dict = field(default_factory=dict)


@dataclass
class AllocationReport:
    proposals: List[AllocationProposal]
    reserve_pct: float
    total_book_usd: float
    notes: List[str] = field(default_factory=list)


def allocate(
    inputs: List[AllocationInput],
    total_book_usd: float,
    *,
    max_sharpe: float = DEFAULT_MAX_SHARPE,
    module_floor_pct: float = DEFAULT_MODULE_FLOOR_PCT,
    module_ceiling_pct: float = DEFAULT_MODULE_CEILING_PCT,
    reserve_pct: float = DEFAULT_RESERVE_PCT,
) -> AllocationReport:
    """One proposal per module; disabled modules get an explicit 0%."""
    risk_budget = 100.0 - reserve_pct
    raw_f: Dict[str, float] = {}
    pct: Dict[str, float] = {}
    for x in inputs:
        raw_f[x.module] = max(0.0, min(1.0, (x.sharpe or 0.0) / max_sharpe)) if x.enabled else 0.0
        pct[x.module] = 0.0 if (not x.enabled or x.losing) else max(
            module_floor_pct, min(module_ceiling_pct, raw_f[x.module] * risk_budget))

    notes: List[str] = []
    if not any(x.enabled for x in inputs):
        notes.append("no enabled module")
    total = sum(pct.values())
    if total > risk_budget:
        notes.append(f"scaled {total:.1f}% down to the {risk_budget:.1f}% risk budget")
        # Take the cut from what is above the floor, unless floors alone overflow.
        floors = sum(module_floor_pct for v in pct.values() if v)
        if floors < risk_budget:
            k = (risk_budget - floors) / (total - floors)
            pct = {m: module_floor_pct + (v - module_floor_pct) * k if v else 0.0
                   for m, v in pct.items()}
        else:
            pct = {m: v * risk_budget / total for m, v in pct.items()}

    proposals: List[AllocationProposal] = []
    for x in inputs:
        share = round(pct[x.module], 2)
        if not x.enabled:
            reason = "module disabled"
        elif x.losing:
            reason = f"0%: losing over the window. {x.evidence}"
        elif x.sharpe is None:
            reason = f"{share:.2f}% (floor): not enough evidence. {x.evidence}"
        else:
            reason = (f"{share:.2f}%: Sharpe {x.sharpe:.2f} after one standard error, "
                      f"weight {raw_f[x.module]:.2f}. {x.evidence}")
        proposals.append(AllocationProposal(
            module=x.module, pct_of_book=share,
            usd_amount=round(share / 100.0 * total_book_usd, 2),
            reason=reason.strip(), raw_kelly_f=round(raw_f[x.module], 4),
            components={
                "sharpe": x.sharpe, "raw_kelly_f": round(raw_f[x.module], 4),
                "module_floor_pct": module_floor_pct,
                "module_ceiling_pct": module_ceiling_pct,
            } if x.enabled else {},
        ))
    return AllocationReport(
        proposals=proposals,
        reserve_pct=round(100.0 - sum(p.pct_of_book for p in proposals), 2),
        total_book_usd=total_book_usd,
        notes=notes,
    )
