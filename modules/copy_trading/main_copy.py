#!/usr/bin/env python3
"""Copy trading subprocess: logging, database, health server, clean shutdown."""
import asyncio
import logging
import os
import signal
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
load_dotenv()

from config.rpc_provider import RPCProvider  # noqa: E402
from modules.copy_trading.copy_engine import CopyTradingEngine  # noqa: E402

LOG_DIR = Path("logs/copy_trading")
LOGGERS = ("CopyTradingModule", "CopyTradingEngine", "CopyTradeExecutor", "CopyDiscoveryV3",
           "CopyShadowSim", "CopySlippageTracker", "WalletDiscovery")
STALE_CYCLE_S = 900

logger = logging.getLogger("CopyTradingModule")


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handlers = [
        logging.StreamHandler(),
        RotatingFileHandler(LOG_DIR / 'copy_trading.log', maxBytes=10 * 1024 * 1024, backupCount=5),
        RotatingFileHandler(LOG_DIR / 'copy_trading_errors.log', maxBytes=5 * 1024 * 1024,
                            backupCount=3),
    ]
    handlers[2].setLevel(logging.ERROR)
    for handler in handlers:
        handler.setFormatter(formatter)
    for name in LOGGERS:
        log = logging.getLogger(name)
        log.setLevel(logging.INFO)
        log.propagate = False
        log.handlers = list(handlers)


async def connect_database(stop: asyncio.Event):
    """Pool, retried until the database is up; None when asked to stop."""
    import asyncpg

    from security.docker_secrets import get_database_url
    delay = 5
    while not stop.is_set():
        try:
            return await asyncpg.create_pool(get_database_url(), min_size=1, max_size=4,
                                             command_timeout=30)
        except Exception as e:
            logger.error("Database not reachable (%s), retrying in %ds", type(e).__name__, delay)
        try:
            await asyncio.wait_for(stop.wait(), delay)
        except asyncio.TimeoutError:
            delay = min(60, delay * 2)
    return None


async def start_health_server(engine: CopyTradingEngine):
    """/health is 503 once the trading loop stops making progress."""
    from aiohttp import web

    async def health(_request):
        age = engine.status_snapshot()['last_cycle_age_s']
        stuck = age is not None and age > STALE_CYCLE_S
        return web.json_response({'status': 'stale' if stuck else 'ok', 'last_cycle_age_s': age},
                                 status=503 if stuck else 200)

    async def status(_request):
        return web.json_response(engine.status_snapshot())

    app = web.Application()
    app.add_routes([web.get('/health', health), web.get('/status', status)])
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    port = int(os.getenv('COPYTRADING_HEALTH_PORT', '8088'))
    try:
        await web.TCPSite(runner, '0.0.0.0', port).start()
    except OSError as e:
        logger.warning("Health server not started on port %d: %s", port, e)
    return runner


async def start_telegram(db_pool):
    try:
        from monitoring.telegram_bot import get_telegram_controller
        controller = get_telegram_controller(db_pool, module_name='copy')
        if not await controller.initialize():
            return None
        await controller.start_polling()
        await controller.notify("Copy trading started.", priority="normal", category="lifecycle")
        return controller
    except Exception as e:
        logger.warning("Telegram not available: %s", type(e).__name__)
        return None


async def report_keys() -> None:
    for provider, needed_for in (('ETHERSCAN_API', 'EVM leaders'), ('HELIUS_API', 'Solana leaders')):
        if not await RPCProvider.get_api_key(provider):
            logger.warning("No %s key: %s are watched poorly or not at all", provider, needed_for)


async def main() -> int:
    setup_logging()
    from core.dry_run import resolve_module_dry_run
    # The engine and executor read DRY_RUN; COPY_TRADING_DRY_RUN overrides it.
    dry_run = resolve_module_dry_run('copy_trading', default=True)
    os.environ['DRY_RUN'] = 'true' if dry_run else 'false'
    logger.info("Copy trading module starting (DRY_RUN=%s)", dry_run)

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    db_pool = await connect_database(stop)
    if db_pool is None:
        return 0
    from security.secrets_manager import secrets
    secrets.initialize(db_pool)
    from config.pool_engine import PoolEngine
    pool_engine = await PoolEngine.get_instance()
    if not pool_engine.initialized:
        await pool_engine.initialize(db_pool)
    RPCProvider.set_pool_engine(pool_engine)
    await report_keys()

    engine = CopyTradingEngine({'copy_trading_enabled': True}, db_pool)
    health = await start_health_server(engine)
    telegram = await start_telegram(db_pool)
    run = asyncio.create_task(engine.start(), name='copy-engine')
    stopped = asyncio.create_task(stop.wait())
    exit_code = 0
    try:
        await asyncio.wait({run, stopped}, return_when=asyncio.FIRST_COMPLETED)
        if run.done() and not stop.is_set():
            error = run.exception() or engine.error_message
            logger.error("Copy trading engine ended unexpectedly: %s", error)
            exit_code = 1
    finally:
        await engine.stop()
        run.cancel()
        stopped.cancel()
        await asyncio.gather(run, stopped, return_exceptions=True)
        if telegram is not None:
            await telegram.stop_polling()
        await health.cleanup()
        await db_pool.close()
        logger.info("Copy trading module stopped")
    return exit_code


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
