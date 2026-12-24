#!/usr/bin/env python3
"""
Trend Desk module: volatility-targeted trend + momentum + funding carry on USDT perps, paper only.

Started by main.py when TREND_DESK_MODULE_ENABLED=true (default false).
Health: http://127.0.0.1:8108/health (TREND_DESK_HEALTH_PORT, TREND_DESK_HEALTH_HOST).
Config: config_settings, config_type 'trend_desk' (migration 166).
"""
import asyncio
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv  # noqa: E402
load_dotenv()

from aiohttp import web  # noqa: E402

from modules.trend_desk.core.data import MarketData  # noqa: E402
from modules.trend_desk.core.engine import TrendDeskEngine  # noqa: E402
from modules.trend_desk.core.store import Store  # noqa: E402

logger = logging.getLogger("TrendDeskModule")


def setup_logging(log_dir: Path = Path("logs/trend_desk")) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    errors = RotatingFileHandler(log_dir / "trend_desk_errors.log", maxBytes=5_000_000, backupCount=3)
    errors.setLevel(logging.ERROR)
    for handler in (RotatingFileHandler(log_dir / "trend_desk.log", maxBytes=10_000_000, backupCount=5),
                    errors, logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


async def start_health(engine: TrendDeskEngine, host: str, port: int) -> web.AppRunner:
    async def health(_request: web.Request) -> web.Response:
        return web.json_response(engine.status())

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/status", health)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, port).start()
        logger.info("Health server on http://%s:%d", host, port)
    except OSError as e:
        logger.warning("Health server failed to start (continuing): %s", e)
    return runner


async def main() -> int:
    setup_logging()
    logger.info("=== Trend Desk module starting (paper only) ===")
    from core.dry_run import start_killswitch_poller
    from core.heartbeat import start_heartbeat
    start_killswitch_poller()
    start_heartbeat()

    import asyncpg
    from security.docker_secrets import get_database_url
    try:
        pool = await asyncpg.create_pool(get_database_url(), min_size=1, max_size=3, command_timeout=30)
    except Exception as e:
        logger.error("Database connection failed: %s", type(e).__name__)
        return 1
    market = MarketData()
    engine = TrendDeskEngine(Store(pool), market)
    runner = await start_health(engine, os.getenv("TREND_DESK_HEALTH_HOST", "127.0.0.1"),
                                int(os.getenv("TREND_DESK_HEALTH_PORT", "8108")))
    try:
        await engine.run()
    finally:
        await runner.cleanup()
        await market.close()
        await pool.close()
        logger.info("Trend Desk module stopped")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        pass
