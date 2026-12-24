#!/usr/bin/env python3
"""Smart money subprocess: advisory on-chain flow signals. Never trades."""
import asyncio
import logging
import os
import signal
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
load_dotenv()

from core.dry_run import (  # noqa: E402
    is_global_kill_switch, is_module_paused, start_killswitch_poller)
from modules.smart_money.core.flow_engine import load_smart_money_config, run_tick  # noqa: E402

LOG_DIR = Path("logs/smart_money")
TICK_TIMEOUT_S = 900
MIN_INTERVAL_S = 30

logger = logging.getLogger("SmartMoneyModule")
state = {'last_tick': None, 'last_error': None, 'skipped': None, 'interval_s': 300,
         'beat': time.monotonic()}


def setup_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handlers = [
        logging.StreamHandler(),
        RotatingFileHandler(LOG_DIR / 'smart_money.log', maxBytes=5 * 1024 * 1024, backupCount=3),
        RotatingFileHandler(LOG_DIR / 'smart_money_errors.log', maxBytes=2 * 1024 * 1024,
                            backupCount=3),
    ]
    handlers[2].setLevel(logging.WARNING)
    for handler in handlers:
        handler.setFormatter(formatter)
    for name in ("SmartMoneyModule", "smart_money"):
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
            return await asyncpg.create_pool(get_database_url(), min_size=1, max_size=2,
                                             command_timeout=60)
        except Exception as e:
            logger.error("Database not reachable (%s), retrying in %ds", type(e).__name__, delay)
        try:
            await asyncio.wait_for(stop.wait(), delay)
        except asyncio.TimeoutError:
            delay = min(60, delay * 2)
    return None


async def start_health_server():
    """/health is 503 once ticks stop coming."""
    from aiohttp import web

    async def health(_request):
        age = time.monotonic() - state['beat']
        stuck = age > TICK_TIMEOUT_S + 2 * state['interval_s']
        return web.json_response({'status': 'stale' if stuck else 'ok', 'module': 'smart_money'},
                                 status=503 if stuck else 200)

    async def status(_request):
        return web.json_response({'status': 'ok', **(state['last_tick'] or {}),
                                  'last_error': state['last_error'], 'skipped': state['skipped']})

    app = web.Application()
    app.add_routes([web.get('/health', health), web.get('/status', status)])
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    port = int(os.getenv('SMART_MONEY_HEALTH_PORT', '8105'))
    try:
        await web.TCPSite(runner, '0.0.0.0', port).start()
    except OSError as e:
        logger.warning("Health server not started on port %d: %s", port, e)
    return runner


async def tick(pool) -> None:
    config = await load_smart_money_config(pool)
    state['interval_s'] = max(MIN_INTERVAL_S, int(config.get('poll_interval_seconds', 300)))
    skipped = ('killswitch' if is_global_kill_switch()
               else 'paused' if is_module_paused('smart_money') else None)
    if skipped != state['skipped']:
        logger.info("Ticks %s", f"stopped: {skipped}" if skipped else "resumed")
    state['skipped'] = skipped
    if skipped:
        return
    summary = await asyncio.wait_for(run_tick(pool, config), TICK_TIMEOUT_S)
    state['last_tick'], state['last_error'] = summary, None
    logger.info("tick: ingested=%d marked=%d scored=%d signals=%d", summary["events_ingested"],
                summary["events_marked"], summary["wallets_scored"], summary["signals_emitted"])


async def loop(pool) -> None:
    while True:
        try:
            await tick(pool)
        except Exception as e:
            state['last_error'] = f"{type(e).__name__}: {e}"[:200]
            logger.exception("Tick failed")
        state['beat'] = time.monotonic()
        await asyncio.sleep(state['interval_s'])


async def main() -> int:
    setup_logging()
    logger.info("Smart money module starting (advisory only)")
    stop = asyncio.Event()
    running = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        running.add_signal_handler(sig, stop.set)
    start_killswitch_poller()

    pool = await connect_database(stop)
    if pool is None:
        return 0
    from config.pool_engine import PoolEngine
    engine = await PoolEngine.get_instance()
    if not engine.initialized:
        await engine.initialize(pool)
    health = await start_health_server()
    work = asyncio.create_task(loop(pool), name='smart-money')
    try:
        await stop.wait()
    finally:
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        await health.cleanup()
        await pool.close()
        logger.info("Smart money module stopped")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
