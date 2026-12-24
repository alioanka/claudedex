#!/usr/bin/env python3
"""Sniper module: buys freshly listed Solana tokens that pass the safety gates."""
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

from core.dry_run import resolve_module_dry_run, start_killswitch_poller
from core.heartbeat import start_heartbeat

try:
    from monitoring.telegram_bot import get_telegram_controller
except ImportError:
    get_telegram_controller = None

logger = logging.getLogger("SniperModule")


def setup_logging() -> None:
    log_dir = Path("logs/sniper")
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    main_log = RotatingFileHandler(log_dir / 'sniper.log', maxBytes=10 * 1024 * 1024, backupCount=3)
    errors = RotatingFileHandler(log_dir / 'sniper_errors.log', maxBytes=5 * 1024 * 1024, backupCount=3)
    errors.setLevel(logging.ERROR)
    handlers = [main_log, errors, logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(formatter)
    # SolanaTradingEngine: the shared RPC, Jupiter and exit-retry helpers log there.
    for name in ("SniperModule", "SniperEngine", "SolanaListener", "SolanaTradingEngine",
                 "modules.solana_strategies", "core"):
        module_logger = logging.getLogger(name)
        module_logger.setLevel(logging.INFO)
        for handler in handlers:
            module_logger.addHandler(handler)


async def connect_database():
    """Exits instead of trading without memory; main.py restarts the module."""
    import asyncpg
    try:
        from security.docker_secrets import get_database_url
        url = get_database_url()
    except ImportError:
        url = os.getenv('DATABASE_URL')
    if not url:
        raise RuntimeError("no database credentials")
    for attempt in range(5):
        try:
            return await asyncpg.create_pool(url, min_size=1, max_size=3, command_timeout=30)
        except (OSError, asyncpg.PostgresError) as exc:
            logger.warning("Database not reachable (attempt %d): %s", attempt + 1, type(exc).__name__)
            await asyncio.sleep(3)
    raise RuntimeError("database not reachable")


async def init_shared_services(db_pool) -> None:
    from config.pool_engine import PoolEngine
    from config.rpc_provider import RPCProvider
    from security.secrets_manager import secrets
    secrets.initialize(db_pool)
    try:
        pool_engine = await PoolEngine.get_instance()
        await pool_engine.initialize(db_pool)
        RPCProvider.set_pool_engine(pool_engine)
    except Exception as exc:
        logger.warning("Pool engine unavailable, using the .env RPC endpoints: %s", type(exc).__name__)


async def resolve_dry_run(db_pool) -> bool:
    """LIVE needs both the environment and the database setting to say so."""
    stored = await db_pool.fetchval(
        "SELECT value FROM config_settings WHERE config_type = 'sniper_config' AND key = 'dry_run'")
    dry_run = (resolve_module_dry_run('sniper', default=True)
               or resolve_module_dry_run('sniper', db_row_value=stored or 'true'))
    os.environ['DRY_RUN'] = 'true' if dry_run else 'false'
    return dry_run


def build_risk_manager(db_pool, dry_run: bool):
    from core.allocation_guard import AllocationGuard
    from core.risk_manager import RiskManager
    risk_manager = RiskManager(config={})
    risk_manager.set_allocation_guard(AllocationGuard(db_pool, dry_run=dry_run, module='sniper'),
                                      module_name='sniper')
    return risk_manager


async def start_telegram(db_pool):
    if not get_telegram_controller:
        return None
    try:
        controller = get_telegram_controller(db_pool, module_name='sniper')
        if await controller.initialize():
            await controller.start_polling()
            await controller.notify("Sniper started. Send /help for commands.", priority="normal",
                                    category="lifecycle")
            return controller
    except Exception as exc:
        logger.warning("Telegram controller unavailable: %s", type(exc).__name__)
    return None


async def step(name: str, coro, timeout: float) -> None:
    try:
        await asyncio.wait_for(coro, timeout)
    except Exception as exc:
        logger.warning("Shutdown of %s: %s", name, type(exc).__name__)


async def main() -> None:
    logger.info("Sniper module starting")
    # Without these gates LIVE could not be stopped, so a failure is fatal.
    start_killswitch_poller()
    start_heartbeat()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    db_pool = await connect_database()
    engine = telegram = None
    tasks = []
    try:
        await init_shared_services(db_pool)
        dry_run = await resolve_dry_run(db_pool)
        from modules.sniper.core.sniper_engine import SniperEngine
        engine = SniperEngine(db_pool)
        try:
            engine.set_risk_manager(build_risk_manager(db_pool, dry_run))
        except Exception as exc:
            logger.error("RiskManager unavailable, LIVE entries stay blocked: %s", exc)
        await engine.initialize()
        telegram = await start_telegram(db_pool)
        tasks = [asyncio.create_task(engine.run(), name='engine'), asyncio.create_task(stop.wait(), name='stop')]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if not stop.is_set():
            tasks[0].result()
            raise RuntimeError("engine loop ended")
    finally:
        logger.info("Shutting down")
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if engine:
            await step('engine', engine.shutdown(), 7)
        if telegram:
            await step('telegram', telegram.stop_polling(), 1)
        await step('database', db_pool.close(), 1)
        logger.info("Shutdown complete")


if __name__ == "__main__":
    setup_logging()
    try:
        asyncio.run(main())
    except Exception as exc:
        logger.error("Fatal error: %s", exc, exc_info=True)
        sys.exit(1)
