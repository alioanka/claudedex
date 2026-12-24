#!/usr/bin/env python3
"""CAPITAL GUARD: portfolio loss breaker and edge evidence.

Never trades. Its only actuator is logs/.entries_frozen, which stops LIVE
entries of every module (core/live_gate.py) and never an exit. Started by
main.py unless CAPITAL_GUARD_MODULE_ENABLED=false. Without it running, the live
gate refuses LIVE entries. Health server: 127.0.0.1:CAPITAL_GUARD_HEALTH_PORT
(default 8109), /health and /status.
"""
import asyncio
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
load_dotenv()

import asyncpg  # noqa: E402
from aiohttp import web  # noqa: E402

from core.db_maintenance import db_connect_kwargs  # noqa: E402
from core.heartbeat import start_heartbeat  # noqa: E402
from modules.arbitrage.arbitrage_alerts import send_alert  # noqa: E402
from modules.capital_guard.core.guard_engine import CapitalGuard  # noqa: E402

logger = logging.getLogger("capital_guard")


def setup_logging() -> None:
    log_dir = Path("logs/capital_guard")
    log_dir.mkdir(parents=True, exist_ok=True)
    errors = RotatingFileHandler(log_dir / "capital_guard_errors.log",
                                 maxBytes=2 * 1024 * 1024, backupCount=3)
    errors.setLevel(logging.ERROR)
    handlers = [RotatingFileHandler(log_dir / "capital_guard.log",
                                    maxBytes=5 * 1024 * 1024, backupCount=3),
                errors, logging.StreamHandler()]
    fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    for name in ("capital_guard", "ArbitrageModule"):  # the second one is send_alert's
        log = logging.getLogger(name)
        log.setLevel(logging.INFO)
        for handler in handlers:
            handler.setFormatter(fmt)
            log.addHandler(handler)


async def connect() -> asyncpg.Pool:
    delay = 2
    while True:
        try:
            return await asyncpg.create_pool(**db_connect_kwargs(), min_size=1, max_size=3,
                                             timeout=10, command_timeout=30)
        except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as e:
            logger.error("database not reachable, retry in %ds: %s", delay, type(e).__name__)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


async def alert(title: str, *lines: str) -> None:
    from security.secrets_manager import secrets
    try:  # send_alert reads these from the cache; only this call may query the database
        for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
            await secrets.get_async(name)
    except Exception as e:
        logger.warning("Telegram settings unreadable: %s", type(e).__name__)
    await send_alert(title, *lines)


async def start_health_server(guard: CapitalGuard) -> web.AppRunner:
    async def health(_request):
        return web.json_response({"status": "degraded" if guard.is_stale() else "ok",
                                  "module": "capital_guard"})

    async def status(_request):
        return web.json_response({"module": "capital_guard", **guard.status()})

    app = web.Application()
    app.add_routes([web.get("/health", health), web.get("/status", status)])
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    port = int(os.getenv("CAPITAL_GUARD_HEALTH_PORT", "8109"))
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
    except OSError as e:
        logger.warning("health server not started on port %d: %s", port, e)
    return runner


async def main() -> None:
    setup_logging()
    start_heartbeat()
    logger.info("capital guard starting")
    pool = await connect()
    try:
        from security.secrets_manager import secrets
        secrets.initialize(pool)
    except Exception as e:
        logger.warning("secrets unavailable, Telegram needs env variables: %s", type(e).__name__)
    guard = CapitalGuard(pool, alert)
    runner = await start_health_server(guard)
    try:
        await guard.run()
    finally:
        await runner.cleanup()
        await asyncio.wait_for(pool.close(), 10)
        logger.info("capital guard stopped")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
