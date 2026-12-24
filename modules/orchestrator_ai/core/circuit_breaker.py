"""Per-module daily-loss circuit breaker for LIVE trading.

Runs at the start of every orchestrator tick. For each module that is live it
sums realised live P&L; past the threshold it writes logs/.pause_<module>,
which blocks new entries on the module's next loop.

It pauses instead of switching the module to DRY_RUN: a module restarted in
DRY_RUN stops managing the live positions it already holds, so they would have
no stop at all. A paused module keeps its exits.

Losses are counted from the last trip onwards (24h at most), so an operator who
resumes the module gets a fresh allowance and the breaker stays armed.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from core.dry_run import resolve_module_dry_run

logger = logging.getLogger("orchestrator_ai.circuit_breaker")

LOG_DIR = Path("logs")
PAUSE_MARKER = "circuit_breaker"
DEFAULT_THRESHOLD_PCT = 5.0
DEFAULT_CAPITAL_USD = 1000.0

_CONFIG_TYPE = {
    "sniper": "sniper_config",
    "arbitrage": "arbitrage_config",
    "copy_trading": "copytrading_config",
    "futures": "futures_config",
    "solana": "solana_config",
    "dex": "dex_config",
    "ai": "ai_config",
}


async def _config_value(conn, module: str, key: str) -> Optional[str]:
    return await conn.fetchval(
        "SELECT value FROM config_settings WHERE config_type = $1 AND key = $2",
        _CONFIG_TYPE[module], key,
    )


async def _threshold_pct(conn, module: str) -> float:
    try:
        value = float(await _config_value(conn, module, "daily_loss_breaker_pct"))
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD_PCT
    return value if value > 0 else DEFAULT_THRESHOLD_PCT


async def _capital_usd(conn, module: str) -> float:
    """Latest approved allocation. An approved 0% must not switch the breaker off."""
    value = await conn.fetchval(
        "SELECT usd_amount FROM portfolio_allocations "
        "WHERE module = $1 AND approved_at IS NOT NULL "
        "ORDER BY approved_at DESC LIMIT 1", module,
    )
    return float(value) if value and value > 0 else DEFAULT_CAPITAL_USD


async def _live_pnl_since_trip(conn, module: str) -> Optional[float]:
    """Realised live P&L since the later of 24h ago and the last trip.
    None when nothing live closed."""
    from .orchestrator_engine import _MODULE_QUERIES, trade_filter
    schema = _MODULE_QUERIES[module]
    value = await conn.fetchval(
        f"SELECT SUM({schema['pnl_col']}) FROM {schema['table']} "
        f"WHERE {trade_filter(schema, simulated=False)} "
        f"AND {schema['time_col']} > GREATEST(NOW() - INTERVAL '24 hours', "
        "  COALESCE((SELECT MAX(tripped_at)::timestamptz FROM circuit_breaker_events "
        "            WHERE module = $1), '-infinity'::timestamptz))",
        module,
    )
    return None if value is None else float(value)


def pause_module(module: str) -> bool:
    """Write the pause flag. An existing pause (operator or autopilot) is kept."""
    flag = LOG_DIR / f".pause_{module}"
    if flag.exists():
        return True
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        flag.write_text(f"{PAUSE_MARKER} {datetime.now(timezone.utc).isoformat()}\n")
        return True
    except OSError as e:
        logger.critical("CIRCUIT BREAKER could not pause %s: %s", module, e)
        return False


async def _check_module(conn, module: str) -> Dict:
    stored = await _config_value(conn, module, "dry_run")
    # Some modules start from the DB row and others from the environment, so a
    # module counts as paper only when both say so.
    is_dry = (resolve_module_dry_run(module, db_row_value=stored)
              and resolve_module_dry_run(module))
    result = {"module": module, "tripped": False, "is_dry": is_dry,
              "pnl_24h": 0.0, "pct_loss": 0.0}
    if is_dry:
        return result
    pnl = await _live_pnl_since_trip(conn, module)
    if pnl is None:
        return result
    threshold = await _threshold_pct(conn, module)
    result.update(threshold=threshold, pnl_24h=round(pnl, 4))
    capital = await _capital_usd(conn, module)
    pct = pnl / capital * 100.0
    result["pct_loss"] = round(pct, 4)
    if pct > -threshold or not pause_module(module):
        return result

    reason = (f"24h live P&L ${pnl:.2f} is {pct:.2f}% of ${capital:.2f} capital "
              f"(limit -{threshold:.2f}%). New entries paused; exits keep running.")
    await conn.execute(
        "INSERT INTO circuit_breaker_events (module, pnl_loss_usd, capital_usd, "
        " pct_loss, threshold_pct, action_taken, notes) "
        "VALUES ($1, $2, $3, $4, $5, 'paused_entries', $6)",
        module, pnl, capital, max(pct, -9999.0), min(threshold, 9999.0), reason,
    )
    logger.critical("CIRCUIT BREAKER %s: %s", module, reason)
    result["tripped"] = True
    return result


async def check_all_modules(pool) -> List[Dict]:
    """Check every module. One module's failure never hides another's."""
    results: List[Dict] = []
    async with pool.acquire() as conn:
        for module in _CONFIG_TYPE:
            try:
                results.append(await _check_module(conn, module))
            except Exception as e:
                logger.error("circuit breaker cannot check %s: %s", module, e)
                results.append({"module": module, "error": str(e), "tripped": False})
    return results
