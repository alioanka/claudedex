"""Rebalance engine: reads each module's daily P&L, calls allocate(), writes
proposals to portfolio_allocations.

Runs on a tick (default hourly). Operator approves proposals via
dashboard. We never auto-apply — the operator decides when to act
on a proposal.

Authority hierarchy
------------------------------
There are now TWO allocation authorities in the system:

  1. ORCHESTRATOR (policy brain, short-horizon):
       orchestrator_engine.run_tick writes `budget_usd` onto each
       orchestrator_recommendations row every 5 min (default). The
       AllocationGuard (core/allocation_guard.py) reads this as the
       LIVE enforced budget for that module. The orchestrator can only
       TIGHTEN or hold budgets within the operator-defined global caps;
       it cannot invent capital. Authority: ENFORCEMENT.

  2. PORTFOLIO ALLOCATOR (longer-horizon display):
       This engine runs hourly, produces fractional-Kelly proposals as
       % of total book, and writes them to portfolio_allocations for
       operator review. Proposals are ADVISORY only until the operator
       approves them via dashboard. They are NOT read by the
       AllocationGuard and do NOT block live entries.
       Authority: ADVISORY / LONGER-HORIZON.

When both produce a number for the same module:
  - Orchestrator budget_usd wins for LIVE enforcement (entry gating).
  - Allocator proposal is the operator-facing display and longer-term
    rebalancing suggestion. If the operator approves an allocator
    proposal it can update the static config_settings budget defaults,
    which the guard uses as fallback when orchestrator has no recent rec.

Why this split:
  - The orchestrator scores on 24h windows (reactive to current
    performance); the allocator uses 30 days of daily P&L.
  - They serve different latency regimes: the guard needs a sub-minute
    budget to gate entries; the allocator is for human review.
  - Keeping them separate avoids a single mis-calibration cascading
    into both systems simultaneously.

This module annotates its proposals with the current orchestrator
budget (if any) so the dashboard can show "allocator says $300 /
orchestrator has set $220" side-by-side.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from core.dry_run import is_module_paused
from modules.orchestrator_ai.core.orchestrator_engine import _MODULE_QUERIES, trade_filter

from .allocator import (
    MIN_EVIDENCE_DAYS, AllocationInput, AllocationReport, allocate, conservative_sharpe,
)

logger = logging.getLogger("portfolio_allocator")

LOG_DIR = Path("logs")
# A shorter window cannot separate edge from luck, so callers cannot ask for one.
MIN_WINDOW_DAYS = 30
STATUS: dict = {"module": "portfolio_allocator"}  # last tick, served on /status


# Module → env flag mapping. Used to determine enabled state.
_ENABLED_ENV = {
    "sniper": "SNIPER_MODULE_ENABLED",
    "arbitrage": "ARBITRAGE_MODULE_ENABLED",
    "copy_trading": "COPY_TRADING_MODULE_ENABLED",
    "futures": "FUTURES_MODULE_ENABLED",
    "solana": "SOLANA_MODULE_ENABLED",
    "dex": "DEX_MODULE_ENABLED",
    "ai": "AI_MODULE_ENABLED",
}


def _env_flag(key: str) -> bool:
    raw = os.getenv(key, "false").strip().lower()
    return raw in ("true", "1", "yes", "on")


async def _read_orchestrator_budgets(conn, ttl_minutes: int = 120) -> Dict[str, Optional[float]]:
    """Read the current orchestrator-recommended budget_usd per module.

    Returns a dict {module: budget_usd | None}. Used to annotate
    allocator proposals so the dashboard can surface both numbers.
    Fail-soft: returns {} on DB error (e.g. budget_usd column not yet
    added — the column is added by migration 046 but may be absent on
    older deployments).
    """
    result: Dict[str, Optional[float]] = {}
    try:
        rows = await conn.fetch(
            "SELECT module, budget_usd FROM orchestrator_recommendations "
            "WHERE budget_usd IS NOT NULL "
            "  AND approved IS NULL "
            "  AND superseded_at IS NULL "
            "  AND created_at > NOW() - INTERVAL '%d minutes' "
            "ORDER BY module, created_at DESC" % int(ttl_minutes)
        )
        seen = set()
        for row in rows:
            m = row["module"]
            if m not in seen:
                result[m] = float(row["budget_usd"]) if row["budget_usd"] is not None else None
                seen.add(m)
    except Exception as exc:
        logger.debug("_read_orchestrator_budgets fail-soft: %s", exc)
    return result


async def _read_latest_regime(conn, ttl_minutes: int = 180) -> Optional[dict]:
    """Read the most recent regime_snapshots row (regime_allocator module).

    Purely informational: the regime label + confidence are attached to each
    proposal's metrics so the operator sees the performance lens (this
    allocator) and the regime lens (regime_allocator) side-by-side. Does NOT
    change the allocation math. Fail-soft: returns None when the table is
    absent (migration 118 not applied) or the snapshot is stale."""
    try:
        row = await conn.fetchrow(
            "SELECT regime, confidence, created_at FROM regime_snapshots "
            "WHERE created_at > NOW() - INTERVAL '%d minutes' "
            "ORDER BY created_at DESC LIMIT 1" % int(ttl_minutes)
        )
        if not row:
            return None
        return {
            "regime": row["regime"],
            "confidence": (round(float(row["confidence"]), 3)
                           if row["confidence"] is not None else None),
            "as_of": row["created_at"].isoformat() if row["created_at"] else None,
        }
    except Exception as exc:
        logger.debug("_read_latest_regime fail-soft: %s", exc)
        return None


async def _module_input(conn, module: str, enabled: bool, days: int) -> AllocationInput:
    """Evidence from the module's own trades: live when there is enough, else paper."""
    schema = _MODULE_QUERIES[module]
    for simulated in (False, True):
        rows = await conn.fetch(
            f"SELECT date_trunc('day', {schema['time_col']})::date AS day, "
            f"  SUM({schema['pnl_col']}) AS pnl FROM {schema['table']} "
            f"WHERE {trade_filter(schema, simulated)} "
            f"  AND {schema['time_col']} > NOW() - make_interval(days => $1) "
            f"GROUP BY 1 ORDER BY 1", days)
        if not rows:
            continue
        # Idle days since the first trade count as zero, else rare traders look steady.
        today = datetime.now(timezone.utc).date()
        by_day = {r["day"]: float(r["pnl"]) for r in rows}
        span = (today - rows[0]["day"]).days + 1
        series = [by_day.get(rows[0]["day"] + timedelta(days=i), 0.0) for i in range(span)]
        if len(series) < MIN_EVIDENCE_DAYS and not simulated:
            continue
        total = sum(series)
        return AllocationInput(
            module=module, enabled=enabled, sharpe=conservative_sharpe(series),
            losing=total < 0 and len(series) >= MIN_EVIDENCE_DAYS,
            evidence=(f"{'Paper' if simulated else 'Live'} P&L ${total:.2f} over "
                      f"{len(series)} days, {len(rows)} active."))
    return AllocationInput(module=module, enabled=enabled, sharpe=None,
                           evidence="No closed trades in the window.")


async def collect_inputs(conn, lookback_hours: int = 720) -> List[AllocationInput]:
    days = max(MIN_WINDOW_DAYS, round(lookback_hours / 24))
    inputs: List[AllocationInput] = []
    for module, flag in _ENABLED_ENV.items():
        enabled = _env_flag(flag)
        try:
            inputs.append(await _module_input(conn, module, enabled, days))
        except Exception as e:
            logger.warning("cannot read %s trades: %s", module, e)
            inputs.append(AllocationInput(module=module, enabled=enabled, sharpe=None,
                                          evidence="Trades could not be read."))
    return inputs


async def write_proposals(
    conn,
    report: AllocationReport,
    orchestrator_budgets: Optional[Dict[str, Optional[float]]] = None,
    regime: Optional[dict] = None,
) -> int:
    """Insert one row per proposal with proposed_by='allocator'.
    Returns the number of rows inserted.

    Before inserting the new batch, SUPERSEDE any prior pending
    allocator proposals (one row per module). This is the missing
    invariant that the operator hit: each Recompute click was adding
    5 more pending rows on top of the previous 5, so a 3-click frenzy
    showed 15 duplicates and pollutied history. We mark old pending
    rows by setting effective_until = NOW(), which the UI/queries
    interpret as 'no longer the active proposal'. Approved rows are
    untouched.

    If orchestrator_budgets is provided, annotates each
    proposal's metrics with the orchestrator's current live budget for
    that module so the dashboard can surface both numbers side-by-side
    and the operator understands which authority is actively enforcing.
    """
    try:
        await conn.execute(
            "UPDATE portfolio_allocations "
            "SET effective_until = NOW() "
            "WHERE proposed_by = 'allocator' "
            "  AND approved_at IS NULL "
            "  AND effective_until IS NULL"
        )
    except Exception as e:
        logger.warning("supersede prior pending allocator proposals failed: %s", e)
    n = 0
    for p in report.proposals:
        try:
            components = dict(p.components)
            if orchestrator_budgets is not None:
                orch_budget = orchestrator_budgets.get(p.module)
                components["orchestrator_budget_usd"] = orch_budget
                components["authority_note"] = (
                    "orchestrator budget is active enforcement; "
                    "this allocator proposal is advisory / longer-horizon"
                    if orch_budget is not None
                    else "no orchestrator budget active; allocator proposal is advisory"
                )
            if regime is not None:
                # Informational only (regime_allocator's latest read) — the
                # allocation math above is untouched. Lets the operator see
                # "performance says X% / regime says style Y" side-by-side.
                components["market_regime"] = regime
            await conn.execute(
                "INSERT INTO portfolio_allocations "
                "(module, pct_of_book, usd_amount, proposed_by, reason, metrics) "
                "VALUES ($1, $2, $3, 'allocator', $4, $5::jsonb)",
                p.module, p.pct_of_book, p.usd_amount, p.reason,
                json.dumps(components),
            )
            n += 1
        except Exception as e:
            logger.warning("write_proposal(%s) failed: %s", p.module, e)
    return n


async def run_tick(
    db_pool, lookback_hours: int, total_book_usd: float,
) -> dict:
    """One tick = one proposal cycle. Returns a summary dict.

    Also reads the orchestrator's current live budgets and
    annotates each allocator proposal with them so the dashboard can
    surface both numbers. The orchestrator budget is the ENFORCEMENT
    authority; this allocator is the advisory / longer-horizon authority.
    """
    summary = {
        "modules": 0,
        "proposals_written": 0,
        "reserve_pct": 0.0,
        "orchestrator_budgets_found": 0,
        "errors": [],
    }
    async with db_pool.acquire() as conn:
        try:
            inputs = await collect_inputs(conn, lookback_hours)
            summary["modules"] = len(inputs)
            report = allocate(inputs, total_book_usd)
            summary["reserve_pct"] = report.reserve_pct

            # Read orchestrator live budgets to annotate proposals.
            # Fail-soft: empty dict if migration 046 not yet applied.
            orch_budgets = await _read_orchestrator_budgets(conn)
            summary["orchestrator_budgets_found"] = sum(
                1 for v in orch_budgets.values() if v is not None
            )

            # Latest regime read (regime_allocator, migration 118) — purely
            # informational annotation; fail-soft None when absent/stale.
            regime = await _read_latest_regime(conn)
            summary["market_regime"] = regime["regime"] if regime else None

            summary["proposals_written"] = await write_proposals(
                conn, report, orchestrator_budgets=orch_budgets, regime=regime
            )
            logger.info(
                "tick: reserve=%.2f%% proposals=%d (modules=%d, orch_budgets=%d)",
                report.reserve_pct, summary["proposals_written"],
                summary["modules"], summary["orchestrator_budgets_found"],
            )
        except Exception as e:
            logger.error("tick failed: %s", e, exc_info=True)
            summary["errors"].append(str(e))
    return summary


async def run_loop(
    db_pool,
    tick_interval_seconds: int = 3600,
    lookback_hours: int = 720,
    total_book_usd: float = 1000.0,
) -> None:
    """Forever loop. Caller cancels the task to stop."""
    logger.info(
        "rebalance engine starting: interval=%ds lookback=%dh book=$%.2f",
        tick_interval_seconds, lookback_hours, total_book_usd,
    )
    while True:
        if (LOG_DIR / ".killswitch").exists() or is_module_paused("portfolio_allocator"):
            logger.info("kill switch or pause is set: tick skipped")
            STATUS["state"] = "paused"
        else:
            try:
                STATUS.update(await run_tick(db_pool, lookback_hours, total_book_usd),
                              state="active",
                              last_tick_at=datetime.now(timezone.utc).isoformat())
            except Exception as e:
                logger.error("tick failed: %s", e, exc_info=True)
                STATUS["errors"] = [str(e)]
        await asyncio.sleep(tick_interval_seconds)
