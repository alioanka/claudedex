"""Counterfactual replay engine.

Given trades + recommendations from trade_loader and a chosen
strategy from strategies, compute the per-module counterfactual P&L
that would have resulted if the strategy had been followed.

Pure compute. No DB writes. The output is a structured report the
dashboard can render directly.

Replay model:
  - Each module starts in DRY_RUN. An approved 'to_live' opens a live
    interval, an approved 'to_dry' closes it.
  - A paper trade that closes inside a live interval loses
    `live_haircut_usd_per_trade` (default 0.5 USD): a flat estimate of the
    slippage and failed transactions that paper fills do not pay. A trade
    that really was live already paid them.
  - Every other trade keeps its recorded P&L.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .strategies import get_strategy
from .trade_loader import RecRow, TradeRow


@dataclass
class ModuleReplayResult:
    module: str
    n_trades: int = 0
    n_recs_seen: int = 0
    n_recs_approved: int = 0
    actual_pnl_usd: float = 0.0           # what actually happened
    counterfactual_pnl_usd: float = 0.0   # what the strategy would have produced
    pnl_delta_usd: float = 0.0            # counterfactual - actual
    max_drawdown_pct: float = 0.0         # of the running P&L peak, 0-100
    max_drawdown_usd: float = 0.0
    sharpe: Optional[float] = None        # per trade, not annualised
    equity_curve: List[Tuple[str, float]] = field(default_factory=list)
    n_live_window_trades: int = 0
    live_haircut_usd: float = 0.0


@dataclass
class ReplayReport:
    start_ts: str
    end_ts: str
    strategy: str
    strategy_params: dict
    per_module: List[ModuleReplayResult]
    total_actual_pnl_usd: float = 0.0
    total_counterfactual_pnl_usd: float = 0.0
    total_pnl_delta_usd: float = 0.0


def _sharpe(pnls: List[float]) -> Optional[float]:
    if len(pnls) < 5:
        return None
    mean = sum(pnls) / len(pnls)
    var = sum((x - mean) ** 2 for x in pnls) / (len(pnls) - 1)
    stdev = math.sqrt(var)
    if stdev == 0:
        return None
    return mean / stdev


def _drawdown(equity: List[float]) -> Tuple[float, float]:
    """(worst drop in USD, worst drop in % of the running peak) of a cumulative
    P&L curve that starts at 0. The percentage is capped at 100: there is no
    capital base here, so giving back more than the peak has no percentage."""
    peak = worst_usd = worst_pct = 0.0
    for v in equity:
        peak = max(peak, v)
        drop = peak - v
        worst_usd = max(worst_usd, drop)
        if drop > 0:
            worst_pct = max(worst_pct, min(100.0, drop / peak * 100.0) if peak > 0 else 100.0)
    return worst_usd, worst_pct


def _live_intervals(recs: List[RecRow]) -> List[Tuple[datetime, Optional[datetime]]]:
    """Live periods from approved recommendations, oldest first."""
    out: List[Tuple[datetime, Optional[datetime]]] = []
    for rec in recs:
        live = bool(out) and out[-1][1] is None
        if rec.recommended == "to_live" and not live:
            out.append((rec.ts, None))
        elif rec.recommended == "to_dry" and live:
            out[-1] = (out[-1][0], rec.ts)
    return out


def run_replay(
    trades_by_module: Dict[str, List[TradeRow]],
    recs: List[RecRow],
    strategy: str,
    strategy_params: Optional[dict] = None,
    start_ts: Optional[datetime] = None,
    end_ts: Optional[datetime] = None,
) -> ReplayReport:
    """Run the simulation. Inputs are from trade_loader; output is
    a ReplayReport. Pure function — same inputs → same outputs."""
    strategy_fn = get_strategy(strategy)
    params = strategy_params or {}
    try:
        haircut = max(0.0, float(params.get("live_haircut_usd_per_trade", 0.5)))
    except (TypeError, ValueError):
        haircut = 0.5
    all_ts = [t.ts for trades in trades_by_module.values() for t in trades] + [r.ts for r in recs]
    start_ts = start_ts or min(all_ts, default=None)
    end_ts = end_ts or max(all_ts, default=None)

    per_module: List[ModuleReplayResult] = []
    total_actual = 0.0
    total_counter = 0.0
    for module, trades in trades_by_module.items():
        seen = [r for r in recs if r.module == module]
        approved = [r for r in seen if strategy_fn(r, params)]
        intervals = _live_intervals(approved)
        result = ModuleReplayResult(
            module=module, n_trades=len(trades),
            n_recs_seen=len(seen), n_recs_approved=len(approved))
        cum_actual = 0.0
        cum_counter = 0.0
        cum_counter_curve: List[float] = []
        per_trade_pnls: List[float] = []
        for t in trades:
            pnl = t.pnl_usd
            cum_actual += pnl
            if any(a <= t.ts and (b is None or t.ts < b) for a, b in intervals):
                result.n_live_window_trades += 1
                if t.is_simulated:
                    pnl -= haircut
                    result.live_haircut_usd += haircut
            cum_counter += pnl
            cum_counter_curve.append(cum_counter)
            per_trade_pnls.append(pnl)
        result.actual_pnl_usd = cum_actual
        result.counterfactual_pnl_usd = cum_counter
        result.pnl_delta_usd = cum_counter - cum_actual
        result.max_drawdown_usd, result.max_drawdown_pct = _drawdown(cum_counter_curve)
        result.sharpe = _sharpe(per_trade_pnls)
        # At most 200 points, always including the last one.
        n = len(trades)
        step = max(1, -(-n // 199))
        picks = sorted({*range(0, n, step), n - 1}) if n else []
        sampled = [(trades[i].ts, cum_counter_curve[i]) for i in picks]
        result.equity_curve = [(ts.isoformat(), v) for ts, v in sampled]
        per_module.append(result)
        total_actual += cum_actual
        total_counter += cum_counter

    return ReplayReport(
        start_ts=start_ts.isoformat() if start_ts else "",
        end_ts=end_ts.isoformat() if end_ts else "",
        strategy=strategy,
        strategy_params=params,
        per_module=per_module,
        total_actual_pnl_usd=total_actual,
        total_counterfactual_pnl_usd=total_counter,
        total_pnl_delta_usd=total_counter - total_actual,
    )
