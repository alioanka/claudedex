"""Orchestrator engine: collect per-module aggregates from DB, score
them, write recommendations.

Design:
- One tick = one scoring cycle (default 5 min). Configurable.
- Each tick:
    1. Read closed-trade aggregates from each *_trades table for the
       last `lookback_hours` window.
    2. Hand each module's row to the scorer.
    3. INSERT non-'hold' recommendations into orchestrator_recommendations.
    4. Expire pending rows older than `recommendation_ttl_minutes`.
- No live trading. No action on its own. The dashboard surfaces
  pending recommendations; operator approves manually.

Reuses asyncpg pool, no extra connection management. Logs to
logs/orchestrator_ai/.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .performance_scorer import ModuleScore, ModuleScoreInputs, score_module

from core.dry_run import is_module_paused

logger = logging.getLogger("orchestrator_ai")

LOG_DIR = Path("logs")
STATUS: dict = {"module": "orchestrator_ai"}  # last tick, served on /status


# Rows tagged metadata.excluded=true are fabricated or mispriced history kept
# for audit only. No statistic may count them.
EXCLUDED_ROW_FILTER = (
    "NOT COALESCE((metadata->>'excluded')::boolean, false) AND "
)

_EXIT = "COALESCE(exit_timestamp, entry_timestamp)"
_IS_SIMULATED = "COALESCE(is_simulated, TRUE)"

# The one description of each module's trade table, shared with
# meta_controller, sentinel, portfolio_allocator, param_tuner and execution_quality.
# time_col is the EXIT time: P&L belongs to the window in which it was realised.
# Its entry_timestamp fallback covers atomic trades and failed transactions.
# time_is_tz says whether the column is timestamptz; the others hold naive UTC.
# sim_expr is an SQL boolean, true for paper trades.
_MODULE_QUERIES = {
    "sniper": {
        "table": "sniper_trades", "time_col": _EXIT,
        "pnl_col": "profit_loss", "has_status": True, "time_is_tz": False, "sim_expr": _IS_SIMULATED,
    },
    "arbitrage": {
        "table": "arbitrage_trades", "time_col": _EXIT,
        "pnl_col": "profit_loss", "has_status": True, "time_is_tz": False, "sim_expr": _IS_SIMULATED,
    },
    "copy_trading": {
        "table": "copytrading_trades", "time_col": _EXIT,
        "pnl_col": "profit_loss", "has_status": True, "time_is_tz": False, "sim_expr": _IS_SIMULATED,
    },
    # futures_trades and solana_trades hold closed trades only: no status column.
    "futures": {
        "table": "futures_trades", "time_col": "exit_time",
        "pnl_col": "net_pnl", "has_status": False, "time_is_tz": False, "sim_expr": _IS_SIMULATED,
    },
    "solana": {
        "table": "solana_trades", "time_col": "exit_time",
        "pnl_col": "pnl_usd", "has_status": False, "time_is_tz": True, "sim_expr": _IS_SIMULATED,
    },
    "dex": {
        "table": "trades", "time_col": _EXIT,
        "pnl_col": "profit_loss", "has_status": True, "time_is_tz": True,
        "sim_expr": "(COALESCE(metadata->>'is_dry_run', 'true') <> 'false')",
    },
    "ai": {
        "table": "ai_trades", "time_col": _EXIT,
        "pnl_col": "profit_loss", "has_status": True, "time_is_tz": False, "sim_expr": _IS_SIMULATED,
    },
}
EVIDENCE_DAYS = 30


def trade_filter(schema: dict, simulated: Optional[bool] = None) -> str:
    """WHERE condition for countable trades of one track (None = both). A failed
    transaction that cost gas is a realised loss and counts."""
    condition = EXCLUDED_ROW_FILTER + f"{schema['pnl_col']} IS NOT NULL"
    if schema["has_status"]:
        condition += (f" AND (status = 'closed' OR (status = 'failed' "
                      f"AND {schema['pnl_col']} < 0))")
    if simulated is not None:
        condition += f" AND {'' if simulated else 'NOT '}{schema['sim_expr']}"
    return condition


async def daily_pnls(conn, schema: dict, days: int, simulated: bool) -> List[float]:
    """Realised P&L of each day that had at least one close, oldest first."""
    rows = await conn.fetch(
        f"SELECT SUM({schema['pnl_col']}) AS pnl FROM {schema['table']} "
        f"WHERE {trade_filter(schema, simulated)} "
        f"AND {schema['time_col']} > NOW() - make_interval(days => $1) "
        f"GROUP BY date_trunc('day', {schema['time_col']}) "
        f"ORDER BY date_trunc('day', {schema['time_col']})", int(days))
    return [float(r["pnl"]) for r in rows]


async def _collect_module_inputs(
    conn, module: str, schema: dict, lookback_hours: int,
    market_btc_24h: Optional[float],
) -> Optional[ModuleScoreInputs]:
    """Aggregates, per-trade P&L (latest 500) and daily paper P&L.
    None on a DB error, so the rest of the tick can continue."""
    pnl, table, when = schema["pnl_col"], schema["table"], schema["time_col"]
    where = (f"WHERE {trade_filter(schema)} "
             f"AND {when} > NOW() - make_interval(hours => $1)")
    live = f"NOT {schema['sim_expr']}"
    try:
        row = await conn.fetchrow(
            f"SELECT COUNT(*) AS closed, COUNT(*) FILTER (WHERE {pnl} > 0) AS wins, "
            f"  COALESCE(SUM({pnl}), 0) AS pnl, COUNT(*) FILTER (WHERE {live}) AS live, "
            f"  COALESCE(SUM({pnl}) FILTER (WHERE {live}), 0) AS live_pnl "
            f"FROM {table} {where}", int(lookback_hours))
        trades = await conn.fetch(
            f"SELECT {pnl} AS pnl FROM {table} {where} ORDER BY {when} DESC LIMIT 500",
            int(lookback_hours))
        return ModuleScoreInputs(
            module=module,
            closed_trades=int(row["closed"]),
            winning_trades=int(row["wins"]),
            total_pnl_usd=float(row["pnl"]),
            live_trades=int(row["live"]),
            live_pnl_usd=float(row["live_pnl"]),
            trade_pnls=[float(r["pnl"]) for r in trades],
            daily_paper_pnls=await daily_pnls(conn, schema, EVIDENCE_DAYS, simulated=True),
            btc_24h_change_pct=market_btc_24h,
        )
    except Exception as e:
        logger.warning("cannot read %s trades: %s", module, e)
        return None


async def _supersede_stale_pending(conn, ttl_minutes: int) -> int:
    """Mark pending recommendations older than ttl_minutes as superseded
    so the dashboard doesn't show stale calls to action. Returns the
    number of rows expired."""
    result = await conn.execute(
        "UPDATE orchestrator_recommendations "
        "SET superseded_at = NOW() "
        "WHERE approved IS NULL AND superseded_at IS NULL "
        "  AND created_at < NOW() - make_interval(mins => $1)",
        int(ttl_minutes),
    )
    # asyncpg returns "UPDATE <count>"
    try:
        return int(result.split()[-1])
    except Exception:
        return 0


async def _supersede_module_pending(conn, module: str) -> None:
    """Mark this module's currently-pending (un-acted, un-superseded) rows
    as superseded so the fresh per-tick recommendation becomes the single
    current row for the module. Keeps the table bounded to ~one live row
    per module while preserving full audit history."""
    await conn.execute(
        "UPDATE orchestrator_recommendations "
        "SET superseded_at = NOW() "
        "WHERE module = $1 AND approved IS NULL AND superseded_at IS NULL",
        module,
    )


async def _read_guard_budget_defaults(conn) -> dict:
    """Load allocation_guard_config budget defaults from config_settings.
    Returns a dict {module: budget_usd, 'global_total': cap, ...}.
    Fail-soft: returns empty dict on DB error."""
    try:
        rows = await conn.fetch(
            "SELECT key, value FROM config_settings "
            "WHERE config_type = 'allocation_guard_config' "
            "  AND (key LIKE 'budget_usd_%' OR key = 'global_total_cap_usd')"
        )
        result = {}
        for row in rows:
            key, val = row["key"], row["value"]
            try:
                result[key] = float(val)
            except (TypeError, ValueError):
                pass
        return result
    except Exception as exc:
        logger.debug("_read_guard_budget_defaults fail-soft: %s", exc)
        return {}


def _compute_budget_usd(
    module: str,
    score: float,
    confidence: float,
    recommended: str,
    guard_defaults: dict,
) -> Optional[float]:
    """Derive a recommended capital budget for the module from its score.

    Design:
    - Start from the static default (budget_usd_<module> or 0 = unlimited).
    - Scale by the score (0..1) to tighten budget for poor performers and
      expand it for strong ones.
    - Apply a confidence discount so a low-confidence recommendation does
      not aggressively cut a module's budget.
    - Never exceed the static default (orchestrator can tighten or hold,
      never invent capital beyond the operator-set default).
    - Return None when no meaningful budget can be derived (e.g. zero
      default means unlimited; not_ready modules get None so the guard
      falls back to its static default).
    - A 'disable' recommendation zeros the budget; 'to_dry' halves it;
      'to_live' / 'enable' leave it at the score-scaled value.

    The global caps in config_settings are enforced by the AllocationGuard
    itself; the orchestrator only sets per-module budgets.
    """
    key = f"budget_usd_{module}"
    base_budget = guard_defaults.get(key, 0.0)

    # 0 means "unlimited" — don't emit a budget recommendation that would
    # accidentally cap an operator-set unlimited module.
    if base_budget <= 0:
        return None

    # not_ready / insufficient data: emit None so guard keeps static default.
    if score == 0.0 and confidence == 0.0:
        return None

    # Score multiplier: clamp score to [0.2, 1.0] — never cut below 20% of
    # the base budget purely on score (extreme but recoverable drawdowns
    # shouldn't fully starve a module before the operator reviews).
    score_mult = max(0.2, min(1.0, score))

    # Confidence discount: blend toward the base at low confidence.
    # At confidence=1.0 → full score_mult.  At confidence=0.0 → no change.
    effective_mult = 1.0 + (score_mult - 1.0) * confidence

    recommended_budget = round(base_budget * effective_mult, 2)

    # Verdict overrides:
    if recommended == "disable":
        recommended_budget = 0.0
    elif recommended == "to_dry":
        # Halve the budget to signal caution while allowing some DRY_RUN exposure.
        recommended_budget = round(recommended_budget * 0.5, 2)

    # Never exceed the operator-set base budget.
    recommended_budget = min(recommended_budget, base_budget)

    return recommended_budget


async def _insert_recommendation(
    conn, score_result, module: str, inputs,
    budget_usd: Optional[float] = None,
) -> None:
    metrics = {
        "closed_trades": inputs.closed_trades,
        "winning_trades": inputs.winning_trades,
        "total_pnl_usd": round(inputs.total_pnl_usd, 4),
        "live_trades": inputs.live_trades,
        "live_pnl_usd": round(inputs.live_pnl_usd, 4),
        "btc_24h_change_pct": inputs.btc_24h_change_pct,
        "score": round(score_result.score, 4),
        "components": score_result.components,
    }
    if budget_usd is not None:
        metrics["recommended_budget_usd"] = round(budget_usd, 2)
    await conn.execute(
        "INSERT INTO orchestrator_recommendations "
        "(module, recommended, confidence, reason, metrics, budget_usd) "
        "VALUES ($1, $2, $3, $4, $5::jsonb, $6)",
        module,
        score_result.recommended,
        round(score_result.confidence, 3),
        score_result.reason,
        json.dumps(metrics),
        budget_usd,
    )


async def run_breaker(db_pool) -> dict:
    """Trip the daily-loss breaker where needed. Never raises."""
    from .circuit_breaker import check_all_modules
    try:
        results = await check_all_modules(db_pool)
    except Exception as e:
        logger.error("circuit breaker did not run: %s", e)
        return {"breaker_trips": 0, "breaker_errors": [str(e)]}
    return {
        "breaker_trips": sum(r["tripped"] for r in results),
        "breaker_errors": [f"{r['module']}: {r['error']}" for r in results if "error" in r],
    }


async def run_tick(
    db_pool,
    lookback_hours: int = 24,
    recommendation_ttl_minutes: int = 60,
    market_btc_24h: Optional[float] = None,
    min_trades_for_score: int = 5,
) -> dict:
    """Run a single scoring tick. Returns a summary dict.

    Caller (the subprocess loop) decides cadence. This function is
    re-entrant and self-contained; calling twice in parallel is safe
    but doubles DB load.

    EVERY scored module produces exactly one current
    recommendation row per tick — including modules with too little data
    (a 'hold' tagged not_ready) and modules whose verdict is plain 'hold'.
    Previously only sniper/solana surfaced because (a) the < min_trades
    gate dropped the other 5 silently and (b) 'hold' rows were de-duped to
    once per 24h, so a module that returned 'hold' went dark after its
    first row. The operator wants to SEE a per-module recommendation, not
    silence. To keep the table bounded we supersede the module's prior
    pending row before inserting the fresh one (one live row per module,
    full audit history retained).
    """
    summary = {
        "modules_scored": 0,
        "recommendations_inserted": 0,
        "stale_expired": 0,
        "errors": [],
    }
    async with db_pool.acquire() as conn:
        # 1. Expire stale pending rows first so the new pass starts clean.
        try:
            summary["stale_expired"] = await _supersede_stale_pending(
                conn, recommendation_ttl_minutes,
            )
        except Exception as e:
            summary["errors"].append(f"supersede: {e}")

        # Load guard budget defaults once per tick so each module
        # can derive a recommended budget_usd alongside its verdict.
        # Fail-soft: empty dict means no budgets emitted this tick.
        guard_defaults: dict = {}
        try:
            guard_defaults = await _read_guard_budget_defaults(conn)
        except Exception as e:
            logger.debug("guard budget defaults load fail-soft: %s", e)

        # 2. Score every module and emit ONE current recommendation per
        #    module (issue 20). Insufficient-data modules get a 'hold'
        #    tagged not_ready rather than being silently dropped.
        for module, schema in _MODULE_QUERIES.items():
            inputs = await _collect_module_inputs(
                conn, module, schema, lookback_hours, market_btc_24h,
            )
            if inputs is None:
                continue
            summary["modules_scored"] += 1
            if inputs.closed_trades < min_trades_for_score:
                # Not enough data to meaningfully score, but the operator
                # still wants a per-module row. Emit an explicit
                # not_ready 'hold' with zero confidence so the dashboard
                # shows "scored, staying DRY_RUN — insufficient data".
                result = ModuleScore(
                    score=0.0,
                    confidence=0.0,
                    recommended="hold",
                    reason=(
                        f"Not ready: {inputs.closed_trades} closed trades in "
                        f"the {lookback_hours}h window (need >= "
                        f"{min_trades_for_score}). Staying DRY_RUN."
                    ),
                    components={"not_ready": True, "closed_trades": inputs.closed_trades},
                )
            else:
                result = score_module(inputs)

            # Derive a budget recommendation alongside the verdict.
            # The AllocationGuard reads this to set the module's live budget.
            # _compute_budget_usd returns None for not_ready modules or when
            # no static default exists (0 = unlimited), so the guard falls
            # back to its own static defaults in those cases.
            budget_usd: Optional[float] = _compute_budget_usd(
                module=module,
                score=result.score,
                confidence=result.confidence,
                recommended=result.recommended,
                guard_defaults=guard_defaults,
            )

            # Supersede this module's prior pending row, then insert the
            # fresh one. This guarantees every scored module surfaces
            # exactly one current recommendation each tick (including
            # 'hold' / not_ready) while keeping the table bounded to one
            # live row per module. The audit history is preserved via
            # superseded_at on the old rows.
            try:
                await _supersede_module_pending(conn, module)
                await _insert_recommendation(conn, result, module, inputs,
                                             budget_usd=budget_usd)
                summary["recommendations_inserted"] += 1
                budget_log = (
                    f" budget=${budget_usd:.2f}" if budget_usd is not None else ""
                )
                logger.info(
                    "tick: %s -> %s (conf=%.2f)%s %s",
                    module, result.recommended, result.confidence,
                    budget_log, result.reason,
                )
            except Exception as e:
                summary["errors"].append(f"{module}: {e}")
    return summary


async def run_loop(
    db_pool,
    tick_interval_seconds: int = 300,
    lookback_hours: int = 24,
    recommendation_ttl_minutes: int = 60,
    market_state_getter=None,
    min_trades_for_score: int = 5,
) -> None:
    """Forever loop. Caller cancels the task to stop.

    market_state_getter: optional async callable that returns the
    BTC 24h change % for the current tick. If None, the scorer's
    market signal contributes a neutral 0.5.

    min_trades_for_score: closed-trade threshold below which a module
    gets a not_ready 'hold' recommendation instead of a full score.
    """
    logger.info(
        "orchestrator engine starting: interval=%ds lookback=%dh ttl=%dm",
        tick_interval_seconds, lookback_hours, recommendation_ttl_minutes,
    )
    while True:
        try:
            # The breaker protects real money, so it runs even when paused.
            breaker = await run_breaker(db_pool)
            if (LOG_DIR / ".killswitch").exists() or is_module_paused("orchestrator_ai"):
                logger.info("kill switch or pause is set: scoring skipped, breaker still runs")
                STATUS.update(scoring="paused", **breaker)
            else:
                btc_24h = None
                if market_state_getter is not None:
                    try:
                        btc_24h = await market_state_getter()
                    except Exception as e:
                        logger.debug("market_state fetch failed: %s", e)
                summary = await run_tick(
                    db_pool,
                    lookback_hours=lookback_hours,
                    recommendation_ttl_minutes=recommendation_ttl_minutes,
                    market_btc_24h=btc_24h,
                    min_trades_for_score=min_trades_for_score,
                )
                STATUS.update(scoring="active", **breaker, **summary)
                logger.info("tick: %s", {**breaker, **summary})
            STATUS["last_tick_at"] = datetime.now(timezone.utc).isoformat()
        except Exception as e:
            STATUS["errors"] = [str(e)]
            logger.error("tick failed: %s", e, exc_info=True)
        await asyncio.sleep(tick_interval_seconds)
