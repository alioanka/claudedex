#!/usr/bin/env python3
"""Arbitrage subprocess: one engine per enabled chain, supervised."""
import asyncio
import logging
import os
import signal
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
load_dotenv()

from config.rpc_provider import RPCProvider  # noqa: E402
from modules.arbitrage.arbitrage_engine import (  # noqa: E402
    ARBArbitrageEngine, BaseArbitrageEngine, ETHArbitrageEngine, EVMArbitrageEngine)
from modules.arbitrage.settings import as_bool  # noqa: E402
from modules.arbitrage.solana_engine import SolanaArbitrageEngine  # noqa: E402

LOG_DIR = Path("logs/arbitrage")
ENGINES = {   # name -> (class, enabled unless configured otherwise)
    'ethereum': (ETHArbitrageEngine, True),
    'arbitrum': (ARBArbitrageEngine, False),
    'base': (BaseArbitrageEngine, False),
    'solana': (SolanaArbitrageEngine, False),
}
SUPERVISE_INTERVAL_S = 60
STALE_LOOP_S = 900

logger = logging.getLogger("ArbitrageModule")


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handlers = [
        logging.StreamHandler(),
        RotatingFileHandler(LOG_DIR / 'arbitrage.log', maxBytes=10 * 1024 * 1024, backupCount=5),
        RotatingFileHandler(LOG_DIR / 'arbitrage_errors.log', maxBytes=5 * 1024 * 1024,
                            backupCount=3),
    ]
    handlers[2].setLevel(logging.ERROR)
    for handler in handlers:
        handler.setFormatter(formatter)
    names = ["ArbitrageModule", "SolanaArbitrageEngine"]
    names += [cls.LOGGER_NAME for cls, _ in ENGINES.values() if issubclass(cls, EVMArbitrageEngine)]
    for name in names:
        log = logging.getLogger(name)
        log.setLevel(logging.INFO)
        log.propagate = False
        log.handlers = list(handlers)


async def attach_risk_manager(engine: EVMArbitrageEngine, db_pool) -> None:
    """Only a live engine needs one, and without one it refuses to trade."""
    from core.allocation_guard import AllocationGuard
    from core.risk_manager import RiskManager
    risk = RiskManager(config={})
    await risk.initialize()
    risk.set_balance_provider(engine.live_balance_usd)
    risk.set_allocation_guard(AllocationGuard(db_pool, dry_run=False), 'arbitrage')
    async with db_pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT profit_loss, exit_timestamp FROM arbitrage_trades
            WHERE NOT is_simulated AND status IN ('closed', 'failed') AND chain = $1
              AND exit_timestamp > NOW() - INTERVAL '2 days'
            ORDER BY exit_timestamp
            """, engine.chain_name)
    risk.seed_closed_trades([(float(r['profit_loss']), r['exit_timestamp']) for r in rows])
    engine.set_risk_manager(risk)


class ArbitrageManager:
    """Starts, reconfigures, restarts and stops the engines as settings change."""

    def __init__(self, db_pool):
        self.db_pool = db_pool
        self.engines: Dict[str, Any] = {}
        self.tasks: Dict[str, asyncio.Task] = {}
        self.settings: Dict[str, str] = {}

    async def _load_settings(self) -> None:
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT key, value FROM config_settings WHERE config_type = 'arbitrage_config'")
        self.settings = {row['key']: row['value'] for row in rows if row['value'] is not None}

    async def supervise(self) -> None:
        """One round. A failing engine never takes the others down."""
        await self._load_settings()
        for name, (cls, default) in ENGINES.items():
            enabled = as_bool(self.settings.get(f'{name}_enabled'), default)
            task = self.tasks.get(name)
            if task and task.done():
                error = None if task.cancelled() else task.exception()
                logger.error("%s engine ended (%s), restarting",
                             name, type(error).__name__ if error else 'no error')
                await self._stop_engine(name)
            if enabled and name not in self.engines:
                await self._start_engine(name, cls)
            elif not enabled and name in self.engines:
                logger.info("%s disabled in settings", name)
                await self._stop_engine(name)
            engine = self.engines.get(name)
            if engine is None:
                continue
            engine.apply_config(self.settings)
            if (isinstance(engine, EVMArbitrageEngine) and engine.settings.live
                    and engine.risk_manager is None):
                try:
                    await attach_risk_manager(engine, self.db_pool)
                except Exception as e:
                    logger.error("RiskManager unavailable, live trades are refused: %s", e)

    async def _start_engine(self, name: str, cls) -> None:
        engine = cls(self.settings, self.db_pool)
        try:
            await engine.initialize()
        except Exception as e:
            logger.error("%s engine did not start, next try in a minute: %s", name, e)
            await engine.stop()
            return
        self.engines[name] = engine
        self.tasks[name] = asyncio.create_task(engine.run(), name=f'arbitrage-{name}')

    async def _stop_engine(self, name: str) -> None:
        task = self.tasks.pop(name, None)
        engine = self.engines.pop(name, None)
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if engine:
            await engine.stop()
            if getattr(engine, 'risk_manager', None) is not None:
                await engine.risk_manager.close()

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await self.supervise()
            except Exception as e:
                logger.error("Supervision round failed: %s", e)
            try:
                await asyncio.wait_for(stop.wait(), SUPERVISE_INTERVAL_S)
            except asyncio.TimeoutError:
                pass

    async def stop(self) -> None:
        for name in list(self.engines):
            await self._stop_engine(name)

    def status(self) -> Dict[str, Any]:
        now = time.monotonic()
        return {name: {'loop_age_s': round(now - engine.last_loop_at, 1)
                       if engine.last_loop_at else None,
                       'scans': engine._stats['scans'],
                       'last_error': engine._last_error}
                for name, engine in self.engines.items()}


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


async def start_health_server(manager: ArbitrageManager):
    """/health is 503 once any engine's loop stops turning."""
    from aiohttp import web

    async def health(_request):
        status = manager.status()
        stuck = [n for n, s in status.items() if (s['loop_age_s'] or 0) > STALE_LOOP_S]
        return web.json_response({'status': 'stale' if stuck else 'ok', 'stuck': stuck},
                                 status=503 if stuck else 200)

    async def status(_request):
        return web.json_response({'engines': manager.status()})

    app = web.Application()
    app.add_routes([web.get('/health', health), web.get('/status', status)])
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    port = int(os.getenv('ARBITRAGE_HEALTH_PORT', '8084'))
    try:
        await web.TCPSite(runner, '0.0.0.0', port).start()
    except OSError as e:
        logger.warning("Health server not started on port %d: %s", port, e)
    return runner


async def start_telegram(db_pool):
    try:
        from monitoring.telegram_bot import get_telegram_controller
        controller = get_telegram_controller(db_pool, module_name='arbitrage')
        if not await controller.initialize():
            return None
        await controller.start_polling()
        return controller
    except Exception as e:
        logger.warning("Telegram not available: %s", type(e).__name__)
        return None


async def main() -> int:
    setup_logging()
    logger.info("Arbitrage module starting")
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    db_pool = await connect_database(stop)
    if db_pool is None:
        return 0
    from config.pool_engine import PoolEngine
    from core.dry_run import start_killswitch_poller
    from security.secrets_manager import secrets
    secrets.initialize(db_pool)
    pool_engine = await PoolEngine.get_instance()
    if not pool_engine.initialized:
        await pool_engine.initialize(db_pool)
    RPCProvider.set_pool_engine(pool_engine)
    start_killswitch_poller()

    manager = ArbitrageManager(db_pool)
    health = await start_health_server(manager)
    telegram = await start_telegram(db_pool)
    try:
        await manager.run(stop)
    finally:
        await manager.stop()
        if telegram is not None:
            await telegram.stop_polling()
        await health.cleanup()
        await db_pool.close()
        logger.info("Arbitrage module stopped")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
