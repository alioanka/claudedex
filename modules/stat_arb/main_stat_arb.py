#!/usr/bin/env python3
"""
Stat-Arb module: market-neutral pairs on USDT perps, paper only.

Public Bybit/Binance klines, no keys. Pairs are recorded in stat_arb_trades and
diagnostics in stat_arb_spread_state. There is no live path: the strategy loses
to its costs in five years of data (research/RESULTS.md).

Started by main.py when STAT_ARB_MODULE_ENABLED=true (default false).
Health: http://127.0.0.1:8104/health (STAT_ARB_HEALTH_PORT, STAT_ARB_HEALTH_HOST).
Config: config_settings, config_type 'stat_arb' (migration 132).
"""
import asyncio
import json
import logging
import os
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv  # noqa: E402
load_dotenv()

from aiohttp import web  # noqa: E402

# Setup logging
log_dir = Path("logs/stat_arb")
log_dir.mkdir(parents=True, exist_ok=True)
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger("StatArbModule")
logger.setLevel(logging.INFO)
main_handler = RotatingFileHandler(log_dir / 'stat_arb.log',
                                   maxBytes=10 * 1024 * 1024, backupCount=5)
main_handler.setFormatter(log_formatter)
logger.addHandler(main_handler)
error_handler = RotatingFileHandler(log_dir / 'stat_arb_errors.log',
                                    maxBytes=5 * 1024 * 1024, backupCount=3)
error_handler.setFormatter(log_formatter)
error_handler.setLevel(logging.ERROR)
logger.addHandler(error_handler)
console = logging.StreamHandler()
console.setFormatter(log_formatter)
logger.addHandler(console)
from modules.stat_arb.core.engine import StatArbEngine  # noqa: E402
from modules.stat_arb.executor import StatArbExecutor  # noqa: E402


async def load_config(db_pool) -> dict:
    """Load config_type='stat_arb' rows (mirrors the polymarket loader)."""
    settings = {}
    if not db_pool:
        return settings
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT key, value FROM config_settings WHERE config_type = 'stat_arb'"
            )
        for row in rows:
            val = row['value']
            if isinstance(val, str):
                low = val.lower()
                if low in ('true', 'false'):
                    val = low == 'true'
                else:
                    try:
                        val = float(val) if '.' in val else int(val)
                    except ValueError:
                        pass
            settings[row['key']] = val
    except Exception as e:
        logger.error(f"Failed to load stat_arb settings from DB: {e}")
    return settings


class StatArbHealthServer:
    """GET /health (liveness) + GET /status (stats). Port: STAT_ARB_HEALTH_PORT (8104)."""

    def __init__(self, engine: StatArbEngine, host: str = "127.0.0.1", port: int = 8104):
        self.engine = engine
        self.host = host
        self.port = port
        self._runner = None

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/status", self._health)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        logger.info(f"Health server running at http://{self.host}:{self.port}")

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()

    async def _health(self, request: web.Request) -> web.Response:
        body = {
            "status": "running" if self.engine.running else "stopped",
            "module": "stat_arb",
            "shadow_mode": bool(self.engine.config.get('shadow_mode', True)),
            "live_execution_enabled": bool(
                self.engine.config.get('live_execution_enabled', False)),
            "dry_run": self.engine.module_dry_run,
            "open_pair_keys": sorted(self.engine.open_pairs),
            "live_path": "removed",
            "simulated_records": self.engine.executor.simulated_records,
            **self.engine.stats,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return web.Response(text=json.dumps(body), content_type="application/json")


async def main() -> int:
    logger.info("=== Stat-Arb module starting (paper only) ===")
    from core.dry_run import resolve_module_dry_run, start_killswitch_poller
    from core.heartbeat import start_heartbeat
    start_killswitch_poller()
    start_heartbeat()

    import asyncpg
    from security.docker_secrets import get_database_url
    try:
        db_pool = await asyncpg.create_pool(get_database_url(), min_size=1, max_size=3, command_timeout=30)
    except Exception as e:
        logger.error("Database connection failed: %s", type(e).__name__)
        return 1
    config = await load_config(db_pool)
    logger.info("Loaded %d stat_arb settings", len(config))
    dry_run = resolve_module_dry_run("stat_arb", db_row_value=str(config["dry_run"]) if "dry_run" in config else None,
                                     default=True)
    engine = StatArbEngine(db_pool, config, StatArbExecutor(db_pool, config), dry_run, load_config=load_config)
    health = StatArbHealthServer(engine, os.getenv("STAT_ARB_HEALTH_HOST", "127.0.0.1"),
                                 int(os.getenv("STAT_ARB_HEALTH_PORT", "8104")))
    try:
        await health.start()
    except OSError as e:
        logger.warning("Health server failed to start (continuing): %s", e)
    try:
        await engine.run()
    finally:
        await health.stop()
        await db_pool.close()
        logger.info("Stat-arb module stopped")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        pass
