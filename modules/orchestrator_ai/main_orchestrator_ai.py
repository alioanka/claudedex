#!/usr/bin/env python3
"""Orchestrator AI module — entry point.

Reads per-module DRY_RUN performance + market state every
`tick_interval_seconds`, emits non-'hold' recommendations to the
`orchestrator_recommendations` table. Operator approves via dashboard.

No live trading. No automatic actions on its own.
"""
import asyncio
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

# Project root on path so `from core.dry_run import ...` works the
# same way every other module's main does.
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

load_dotenv()

log_dir = Path("logs/orchestrator_ai")
log_dir.mkdir(parents=True, exist_ok=True)

_fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("OrchestratorAIModule")
logger.setLevel(logging.INFO)

main_h = RotatingFileHandler(log_dir / 'orchestrator_ai.log',
                              maxBytes=5 * 1024 * 1024, backupCount=3)
main_h.setFormatter(_fmt)
logger.addHandler(main_h)

err_h = RotatingFileHandler(log_dir / 'orchestrator_ai_errors.log',
                             maxBytes=2 * 1024 * 1024, backupCount=3)
err_h.setFormatter(_fmt)
err_h.setLevel(logging.ERROR)
logger.addHandler(err_h)

console = logging.StreamHandler()
console.setFormatter(_fmt)
logger.addHandler(console)

# Propagate the orchestrator engine's own logger to the same handlers.
engine_logger = logging.getLogger("orchestrator_ai")
engine_logger.setLevel(logging.INFO)
for h in logger.handlers:
    engine_logger.addHandler(h)


async def _start_health_server(port: int, status: dict) -> None:
    """/health for liveness, /status for the last tick. A busy port is not fatal."""
    from aiohttp import web

    async def health(_req):
        return web.json_response({"status": "ok", "module": status["module"]})

    async def full_status(_req):
        return web.json_response({"status": "ok", **status})

    app = web.Application()
    app.add_routes([web.get('/health', health), web.get('/status', full_status)])
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, '0.0.0.0', port).start()
        logger.info("   Health server on :%d", port)
    except OSError as exc:
        logger.warning("health server cannot bind :%d: %s", port, exc)


async def main() -> None:
    logger.info("Orchestrator AI Module Starting...")
    logger.info(f"   Working dir: {Path.cwd()}")
    logger.info(f"   Log dir: {log_dir.absolute()}")
    # This module never trades — DRY_RUN is irrelevant. But honor the
    # kill-switch poll so the dashboard can stop it cleanly.
    from core.dry_run import start_killswitch_poller
    from core.heartbeat import start_heartbeat
    start_killswitch_poller()
    start_heartbeat()

    # DB pool reuse: connect via the same path every other module uses.
    import asyncpg
    db_host = os.getenv('DB_HOST', 'postgres')
    db_port = int(os.getenv('DB_PORT', '5432'))
    db_name = os.getenv('DB_NAME', 'tradingbot')
    db_user = (
        Path('/run/secrets/db_user').read_text().strip()
        if Path('/run/secrets/db_user').exists()
        else os.getenv('DB_USER', 'tradingbot')
    )
    db_pass = (
        Path('/run/secrets/db_password').read_text().strip()
        if Path('/run/secrets/db_password').exists()
        else os.getenv('DB_PASSWORD', '')
    )
    pool = await asyncpg.create_pool(
        host=db_host, port=db_port, database=db_name,
        user=db_user, password=db_pass,
        min_size=1, max_size=2,
    )
    logger.info(f"   DB pool connected to {db_host}:{db_port}/{db_name}")

    # Config — read from env with sane defaults; DB-config wiring is a
    # follow-up commit so this subprocess can start before the
    # orchestrator config_type exists in DB.
    tick_interval = int(os.getenv('ORCHESTRATOR_TICK_INTERVAL', '300'))
    lookback_hours = int(os.getenv('ORCHESTRATOR_LOOKBACK_HOURS', '24'))
    ttl_minutes = int(os.getenv('ORCHESTRATOR_REC_TTL_MINUTES', '60'))
    # Issue 20: below this closed-trade count a module gets a not_ready
    # 'hold' recommendation instead of being silently skipped, so the
    # operator sees one recommendation per module per tick. Default 5.
    min_trades_for_score = int(os.getenv('ORCHESTRATOR_MIN_TRADES_FOR_SCORE', '5'))

    from modules.orchestrator_ai.core.orchestrator_engine import STATUS, run_loop
    from modules.orchestrator_ai.core.market_state import MarketStateCache

    # 5-minute cache matches the default tick interval, so we hit
    # CoinGecko at most once per tick. The engine passes a getter
    # callable; we wrap the cache so the scorer always sees a fresh
    # snapshot via one indirection.
    market_cache = MarketStateCache(ttl_seconds=tick_interval)

    async def market_state_getter():
        state = await market_cache.get()
        return state.btc_24h_change_pct

    await _start_health_server(int(os.getenv('ORCHESTRATOR_AI_HEALTH_PORT', '8106')), STATUS)

    try:
        await run_loop(
            pool,
            tick_interval_seconds=tick_interval,
            lookback_hours=lookback_hours,
            recommendation_ttl_minutes=ttl_minutes,
            market_state_getter=market_state_getter,
            min_trades_for_score=min_trades_for_score,
        )
    finally:
        await pool.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:  # how main.py stops a module; main() has cleaned up
        pass
