"""Daily retention for telemetry tables, run by main.py.

Only machine telemetry is listed. Trades, positions, proposals, advice and
anything else a performance or tax record could be rebuilt from must never be
added here.
"""
import logging
import os
from pathlib import Path
from typing import Dict, Tuple

import asyncpg

logger = logging.getLogger("Orchestrator.Maintenance")

# table -> (timestamp column, days kept). A row whose column is NULL is kept.
RETENTION: Dict[str, Tuple[str, int]] = {
    'rpc_api_usage_history': ('created_at', 14),
    'execution_gateway_sends': ('created_at', 180),
    'intent_fill_opportunities': ('created_at', 60),
    'market_data': ('time', 90),
    'module_metrics': ('timestamp', 90),
    'options_vol_surface': ('snapshot_at', 90),
    'regime_snapshots': ('created_at', 180),
    'sentiment_logs': ('timestamp', 180),
    'stat_arb_spread_state': ('created_at', 60),
    'treasury_snapshots': ('created_at', 180),
    'sessions': ('expires_at', 30),
    'credential_access_log': ('accessed_at', 180),
    'ai_analysis_logs': ('created_at', 180),
    'audit_logs': ('timestamp', 730),
    'copy_slippage_observations': ('recorded_at', 90),
    'meta_decisions': ('created_at', 180),
    'meta_calibration': ('created_at', 180),
    'tca_scorecards': ('created_at', 180),
    'basis_carry_suggestions': ('created_at', 180),
    'sentinel_anomalies': ('resolved_at', 180),  # an open anomaly has none
}
BATCH_ROWS = 20_000
MAX_BATCHES_PER_TABLE = 200
# Session-level advisory lock id, so two orchestrators never prune together.
_LOCK_ID = 0x436C4478


async def run_retention(conn: asyncpg.Connection) -> Dict[str, int]:
    """Delete expired rows in small batches. Returns rows deleted per table."""
    if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", _LOCK_ID):
        return {}
    deleted: Dict[str, int] = {}
    try:
        for table, (column, days) in RETENTION.items():
            if await conn.fetchval("SELECT to_regclass($1)", f"public.{table}") is None:
                continue
            try:
                total = 0
                for _ in range(MAX_BATCHES_PER_TABLE):
                    status = await conn.execute(
                        f'DELETE FROM public."{table}" WHERE ctid = ANY(ARRAY('
                        f'SELECT ctid FROM public."{table}" '
                        f'WHERE "{column}" < NOW() - make_interval(days => $1) LIMIT $2))',
                        days, BATCH_ROWS,
                    )
                    count = int(status.rsplit(' ', 1)[-1])
                    total += count
                    if count < BATCH_ROWS:
                        break
                if total:
                    deleted[table] = total
            except asyncpg.PostgresError as e:
                logger.error("Retention failed for %s: %s", table, e)
    finally:
        await conn.execute("SELECT pg_advisory_unlock($1)", _LOCK_ID)
    return deleted


def db_connect_kwargs() -> dict:
    """asyncpg.connect arguments from docker secrets, then environment."""
    def secret(name: str) -> str:
        path = Path('/run/secrets') / name
        try:
            return path.read_text().strip()
        except OSError:
            return ''

    user = secret('db_user') or os.getenv('DB_USER')
    password = secret('db_password') or os.getenv('DB_PASSWORD')
    if not (user and password) and os.getenv('DATABASE_URL'):
        return {'dsn': os.environ['DATABASE_URL']}
    return {
        'host': os.getenv('DB_HOST', 'localhost'),
        'port': int(os.getenv('DB_PORT', '5432')),
        'database': os.getenv('DB_NAME', 'tradingbot'),
        'user': user, 'password': password,
    }


async def run_retention_from_env() -> Dict[str, int]:
    conn = await asyncpg.connect(**db_connect_kwargs(), timeout=30, command_timeout=300)
    try:
        deleted = await run_retention(conn)
    finally:
        await conn.close()
    logger.info("Retention run done, rows deleted: %s", deleted or "none")
    return deleted
