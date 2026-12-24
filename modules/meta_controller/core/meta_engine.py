"""META_CONTROLLER engine — collect → decide → persist → (optionally) actuate.

One tick:
  1. For every trading module, read DRY_RUN and LIVE closed-trade aggregates
     (reusing orchestrator_ai's single-sourced _MODULE_QUERIES schema map) into
     a health_scorer.ModulePerf (dry + live tracks).
  2. health_scorer.decide() -> a transparent ACTIVATE / KEEP / PAUSE decision
     with a per-module health score + readable reason.
  3. Persist one current row per module to meta_decisions (full audit history).
  4. ADVISORY BY DEFAULT. If meta_autopilot_enabled, actuate decisions by
     writing / clearing logs/.pause_<module> (the SAME short key the engines
     poll via core.dry_run.is_module_paused) — subject to a per-module dwell
     guard. NEVER touches logs/.killswitch, NEVER places a trade, NEVER edits a
     risk gate.
  5. Self-improvement: score the calibration of PAST decisions against the
     forward realized PnL that followed them, and record it to meta_calibration.

Everything is fail-soft: any per-module error is logged and skipped; the tick
continues. No paid LLM — every number is calculator-derivable by the operator.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional

from modules.meta_controller.core.health_scorer import (
    DECISION_ACTIVATE,
    DECISION_PAUSE,
    MetaThresholds,
    ModulePerf,
    TrackStats,
    decide,
)

from modules.orchestrator_ai.core.orchestrator_engine import _MODULE_QUERIES, trade_filter

logger = logging.getLogger("meta_controller")

# Pause flag dir — the SAME files the engines poll (core.dry_run.is_module_paused
# reads logs/.pause_<module>). Autopilot only ever writes/clears these.
_PAUSE_DIR = Path("logs")
_KILLSWITCH = _PAUSE_DIR / ".killswitch"
_PAUSE_MARKER = "meta_controller autopilot PAUSE"

# Modules the meta layer reasons about. Keys MUST match _MODULE_QUERIES (the
# pause-flag short key) so actuation hits the file the engine actually polls.
META_MODULES = list(_MODULE_QUERIES.keys())  # sniper arbitrage copy_trading futures solana dex ai


# ───────────────────────────── data collection ─────────────────────────────

async def _collect_track(conn, schema: dict, lookback_hours: int,
                         simulated: bool) -> TrackStats:
    """Aggregates of one track plus its latest 500 P&L values."""
    pnl, table, when = schema["pnl_col"], schema["table"], schema["time_col"]
    where = (f"WHERE {trade_filter(schema, simulated)} "
             f"AND {when} > NOW() - make_interval(hours => $1)")
    row = await conn.fetchrow(
        f"SELECT COUNT(*) AS closed, COUNT(*) FILTER (WHERE {pnl} > 0) AS wins, "
        f"COALESCE(SUM({pnl}), 0) AS pnl FROM {table} {where}", int(lookback_hours))
    if not row["closed"]:
        return TrackStats()
    pnl_rows = await conn.fetch(
        f"SELECT {pnl} AS pnl FROM {table} {where} ORDER BY {when} DESC LIMIT 500",
        int(lookback_hours))
    return TrackStats(
        closed_trades=int(row["closed"]),
        winning_trades=int(row["wins"]),
        total_pnl_usd=float(row["pnl"]),
        trade_pnls=[float(r["pnl"]) for r in pnl_rows],
    )


async def collect_module_perf(conn, module: str, lookback_hours: int) -> Optional[ModulePerf]:
    """Build ModulePerf (dry + live) for one module. Fail-soft -> None."""
    schema = _MODULE_QUERIES.get(module)
    if schema is None:
        return None
    try:
        dry = await _collect_track(conn, schema, lookback_hours, True)
        live = await _collect_track(conn, schema, lookback_hours, False)
        return ModulePerf(module=module, dry=dry, live=live)
    except Exception as exc:
        logger.warning("collect_module_perf(%s) fail-soft: %s", module, exc)
        return None


# ───────────────────────────── persistence ─────────────────────────────────

async def _persist_decision(conn, d, actuated: bool) -> None:
    try:
        await conn.execute(
            "INSERT INTO meta_decisions "
            "(module, decision, health_score, confidence, reason, components, "
            " actuated, created_at) "
            "VALUES ($1,$2,$3,$4,$5,$6,$7, NOW())",
            d.module, d.decision, float(d.health_score), float(d.confidence),
            d.reason, json.dumps(d.components, default=str), actuated,
        )
    except Exception as exc:
        logger.error("meta_decisions insert failed for %s: %s", d.module, exc)


async def _last_actuation_at(conn, module: str) -> Optional[datetime]:
    return await conn.fetchval(
        "SELECT MAX(created_at) FROM meta_decisions WHERE module=$1 AND actuated=TRUE", module)


# ───────────────────────────── actuation ───────────────────────────────────

def _pause_path(module: str) -> Path:
    return _PAUSE_DIR / f".pause_{module}"


def _is_paused(module: str) -> bool:
    return _pause_path(module).exists()


def _wrote_pause(module: str) -> bool:
    try:
        return _pause_path(module).read_text().startswith(_PAUSE_MARKER)
    except OSError:
        return False


def _actuate(module: str, decision: str) -> bool:
    """Write/clear the pause flag. Returns True if a change was made.
    NEVER touches the killswitch. Fail-soft."""
    try:
        p = _pause_path(module)
        if decision == DECISION_PAUSE and not p.exists():
            p.write_text(f"{_PAUSE_MARKER} {datetime.now(timezone.utc).isoformat()}\n")
            logger.warning("AUTOPILOT: paused %s (wrote %s)", module, p)
            return True
        # Only our own pause: the operator, sentinel and the circuit breaker
        # write the same file.
        if decision == DECISION_ACTIVATE and _wrote_pause(module):
            p.unlink()
            logger.warning("AUTOPILOT: activated %s (removed %s)", module, p)
            return True
    except Exception as exc:
        logger.error("actuate(%s,%s) fail-soft: %s", module, decision, exc)
    return False


# ───────────────────────────── self-improvement ────────────────────────────

async def _record_calibration(conn, lookback_hours: int, th: MetaThresholds) -> None:
    """Compare past decisions with the P&L of the window that followed them.

    PAUSE was right if that window did not make money, KEEP/ACTIVATE if it did
    not lose. Runs once per window: overlapping windows would count the same
    trades many times. Decisions made without enough data are not scored.
    """
    try:
        if await conn.fetchval(
                "SELECT EXISTS (SELECT 1 FROM meta_calibration "
                "WHERE created_at > NOW() - make_interval(hours => $1))", int(lookback_hours)):
            return
        rows = await conn.fetch(
            "SELECT DISTINCT ON (module) module, decision FROM meta_decisions "
            "WHERE created_at BETWEEN NOW() - make_interval(hours => $1 * 2) "
            "                     AND NOW() - make_interval(hours => $1) "
            "  AND confidence >= $2 ORDER BY module, created_at DESC",
            int(lookback_hours), float(th.min_confidence))
        detail: Dict[str, dict] = {}
        for r in rows:
            perf = await collect_module_perf(conn, r["module"], lookback_hours)
            if perf is None:
                continue
            track = perf.live if perf.live.closed_trades else perf.dry
            if track.closed_trades < th.min_trades:
                continue
            pnl = track.total_pnl_usd
            detail[r["module"]] = {
                "prior_decision": r["decision"],
                "forward_pnl_usd": round(pnl, 4),
                "forward_trades": track.closed_trades,
                "correct": pnl <= 0 if r["decision"] == DECISION_PAUSE else pnl >= 0,
            }
        if not detail:
            return
        hits = sum(d["correct"] for d in detail.values())
        await conn.execute(
            "INSERT INTO meta_calibration "
            "(window_hours, decisions_scored, hit_rate, detail, created_at) "
            "VALUES ($1,$2,$3,$4, NOW())",
            int(lookback_hours), len(detail), hits / len(detail), json.dumps(detail))
        logger.info("calibration: %d of %d past decisions matched the next window",
                    hits, len(detail))
    except Exception as exc:
        logger.error("calibration failed: %s", exc)


# ───────────────────────────── config ──────────────────────────────────────

async def load_meta_config(conn) -> dict:
    """config_type='meta_config' rows -> typed dict. Fail-soft to {}."""
    out: dict = {}
    try:
        rows = await conn.fetch(
            "SELECT key, value FROM config_settings WHERE config_type='meta_config'"
        )
        for r in rows:
            v = r["value"]
            if isinstance(v, str):
                low = v.lower()
                if low in ("true", "false"):
                    v = low == "true"
                else:
                    try:
                        v = float(v) if "." in v else int(v)
                    except ValueError:
                        pass
            out[r["key"]] = v
    except Exception as exc:
        logger.error("load_meta_config fail-soft: %s", exc)
    return out


def _thresholds_from_config(cfg: dict) -> MetaThresholds:
    th = MetaThresholds()
    for f in ("pause_score", "activate_score", "min_confidence",
              "pause_loss_usd", "live_weight"):
        if f in cfg:
            try:
                setattr(th, f, float(cfg[f]))
            except (TypeError, ValueError):
                pass
    for f in ("min_trades", "n_target"):
        if f in cfg:
            try:
                setattr(th, f, int(cfg[f]))
            except (TypeError, ValueError):
                pass
    return th


# ───────────────────────────── tick + loop ─────────────────────────────────

async def run_tick(pool, cfg: dict) -> dict:
    """One full meta cycle. Returns a small summary dict (for /status)."""
    th = _thresholds_from_config(cfg)
    lookback_hours = int(cfg.get("lookback_hours", 24))
    autopilot = bool(cfg.get("meta_autopilot_enabled", False))
    dwell_minutes = float(cfg.get("autopilot_dwell_minutes", 720))  # 12h default
    killswitch_blocks = _KILLSWITCH.exists()

    summary = {"scored": 0, "actuated": 0, "decisions": {}, "autopilot": autopilot}
    async with pool.acquire() as conn:
        for module in META_MODULES:
            perf = await collect_module_perf(conn, module, lookback_hours)
            if perf is None:
                continue
            d = decide(perf, currently_paused=_is_paused(module), th=th)
            summary["scored"] += 1
            summary["decisions"][module] = {
                "decision": d.decision,
                "health": round(d.health_score, 3),
                "confidence": round(d.confidence, 3),
            }

            actuated = False
            # Actuate ONLY when autopilot is on, the decision is a real state
            # change, the killswitch is NOT engaged, and the dwell guard allows.
            if (autopilot and not killswitch_blocks
                    and d.decision in (DECISION_PAUSE, DECISION_ACTIVATE)):
                last = await _last_actuation_at(conn, module)
                dwell_ok = (last is None or
                            datetime.now(timezone.utc) - last >= timedelta(minutes=dwell_minutes))
                if dwell_ok:
                    actuated = _actuate(module, d.decision)
                    if actuated:
                        summary["actuated"] += 1
            await _persist_decision(conn, d, actuated)

        # Self-improvement bookkeeping (advisory; actuates nothing).
        await _record_calibration(conn, lookback_hours, th)
    return summary


async def run_loop(pool, *, get_config=None) -> None:
    """Forever: load config, run a tick, sleep tick_interval_seconds."""
    cfg: dict = {}
    while True:
        try:
            if get_config:
                cfg = await get_config()
            if _KILLSWITCH.exists() or _pause_path("meta_controller").exists():
                logger.info("kill switch or pause is set: tick skipped")
            else:
                s = await run_tick(pool, cfg)
                logger.info("tick: scored=%d actuated=%d autopilot=%s",
                            s["scored"], s["actuated"], s["autopilot"])
        except Exception as exc:
            logger.error("tick failed: %s", exc)
        await asyncio.sleep(int(cfg.get("tick_interval_seconds", 900)))
