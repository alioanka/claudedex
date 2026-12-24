#!/usr/bin/env python3
"""
DEX spot trading module: entry point and loopback control API.

The control API has no authentication, so it listens on 127.0.0.1 unless
DEX_HEALTH_HOST says otherwise. The dashboard proxies to it after checking the
operator's role.
"""

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from aiohttp import web
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from config.config_manager import ConfigManager, ConfigType
from core.dry_run import resolve_module_dry_run, start_killswitch_poller
from core.engine import BotState, TradingBotEngine
from core.heartbeat import start_heartbeat
from data.storage.database import DatabaseManager
from monitoring.logger import StructuredLogger
from security.secrets_manager import secrets

load_dotenv()
logger = logging.getLogger('TradingBot')

RETRY_SECONDS = (5, 15, 30, 60, 120)
STATUS_INTERVAL_SECONDS = 60
RPC_CHAINS = ('ethereum', 'bsc', 'polygon', 'arbitrum', 'base', 'optimism',
              'avalanche', 'pulsechain', 'monad', 'fantom', 'cronos')


class ControlServer:
    def __init__(self, app: 'DexApplication', host: str, port: int):
        self.app, self.host, self.port = app, host, port
        self.runner: Optional[web.AppRunner] = None

    async def start(self) -> None:
        site_app = web.Application()
        site_app.add_routes([
            web.get('/health', self.health), web.get('/healthz', self.health),
            web.get('/ready', self.ready), web.get('/stats', self.stats),
            web.get('/status', self.stats), web.get('/positions', self.positions),
            web.get('/block-status', self.block_status),
            web.get('/trading/status', self.trading_status),
            web.post('/trading/unblock', self.unblock)])
        self.runner = web.AppRunner(site_app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, self.host, self.port).start()

    async def stop(self) -> None:
        if self.runner:
            await self.runner.cleanup()

    async def health(self, request):
        engine = self.app.engine
        running = engine is not None and engine.state is BotState.RUNNING
        return web.json_response({
            'status': 'healthy' if running else 'starting', 'module': 'dex',
            'timestamp': datetime.now(timezone.utc).isoformat(), 'engine_running': running,
            'startup_error': self.app.startup_error, 'dry_run': self.app.dry_run,
            **self.app.wallet_info()})

    async def ready(self, request):
        ready = self.app.engine is not None and self.app.engine.state is BotState.RUNNING
        return web.json_response({'ready': ready, 'module': 'dex'}, status=200 if ready else 503)

    def _unavailable(self):
        return web.json_response({'success': False, 'error': 'engine not started',
                                  'detail': self.app.startup_error}, status=503)

    async def stats(self, request):
        engine = self.app.engine
        if engine is None:
            return self._unavailable()
        ledger = engine.portfolio_manager
        return web.json_response({'success': True, 'data': {
            **await engine.get_stats(), 'module': 'dex', 'status': 'Running',
            'total_pnl': ledger.realised, 'balance': ledger.balance,
            'available_balance': ledger.available_balance,
            'wallet_address': self.app.wallet_address}}, dumps=_dumps)

    async def positions(self, request):
        engine = self.app.engine
        if engine is None:
            return self._unavailable()
        fields = ('trade_id', 'token_address', 'token_symbol', 'chain', 'entry_price',
                  'current_price', 'amount', 'entry_value', 'unrealized_pnl', 'is_dry_run')
        rows = [{**{f: p.get(f) for f in fields}, 'roi': p['pnl_percentage']}
                for p in list(engine.active_positions.values())]
        return web.json_response({'success': True, 'data': rows, 'count': len(rows)}, dumps=_dumps)

    async def block_status(self, request):
        if self.app.engine is None:
            return self._unavailable()
        return web.json_response({'success': True, 'data': {
            **self.app.engine.block_status(), 'module_status': 'running'}}, dumps=_dumps)

    async def trading_status(self, request):
        engine = self.app.engine
        return web.json_response({'success': True, 'data': {
            'running': engine is not None, 'module': 'dex',
            'can_trade': bool(engine and engine.block_status()['can_trade']),
            'active_positions': len(engine.active_positions) if engine else 0}})

    async def unblock(self, request):
        if self.app.engine is None:
            return self._unavailable()
        self.app.engine.risk_manager.reset_circuit_breaker(manual=True)
        logger.warning("circuit breaker reset by operator")
        return web.json_response({'success': True, 'message': 'Trading block reset'})


def _dumps(value) -> str:
    return json.dumps(value, default=str)


class DexApplication:
    def __init__(self, dry_run: bool, mode: str = 'production'):
        self.dry_run = dry_run
        self.mode = mode
        self.engine: Optional[TradingBotEngine] = None
        self.db: Optional[DatabaseManager] = None
        self.config_manager: Optional[ConfigManager] = None
        self.telegram = None
        self.dashboard = None
        self.startup_error: Optional[str] = None
        self.wallet_address: Optional[str] = None
        self.stored_wallet: Optional[str] = None
        self.shutdown_event = asyncio.Event()
        self.server = ControlServer(self, os.getenv('DEX_HEALTH_HOST', '127.0.0.1'),
                                    int(os.getenv('DEX_HEALTH_PORT', '8085')))

    # ---- start-up -------------------------------------------------------

    async def _initialize(self) -> None:
        self.config_manager = ConfigManager(config_dir='config')
        await self.config_manager.initialize(os.getenv('ENCRYPTION_KEY'))
        if self.db is None:
            db = DatabaseManager(self._section(ConfigType.DATABASE))
            await db.connect()
            self.db = db
        secrets.initialize(self.db.pool)
        await self.config_manager.set_db_pool(self.db.pool)

        config = {t.value: self._section(t) for t in ConfigType}
        config['dry_run'] = self.dry_run
        config['notifications'] = await self._notifications()
        config['data_sources'] = {'dexscreener': {'rate_limit': 240}}

        private_key = await self._private_key()
        self.stored_wallet = await secrets.get_async('WALLET_ADDRESS', log_access=False)
        self.wallet_address = self._derive_wallet(private_key)
        config.setdefault('security', {})['private_key'] = private_key
        config['wallet_address'] = self.wallet_address
        if not self.dry_run and not private_key:
            raise RuntimeError("LIVE mode needs PRIVATE_KEY")

        engine = TradingBotEngine(config, self.config_manager, await self._rpc_urls(),
                                  self.mode, db=self.db)
        try:
            await engine.initialize()
        except BaseException:
            await engine.stop()
            raise
        self.engine = engine
        if not self.dry_run:
            logger.critical("DEX module is LIVE: real funds are at risk (wallet %s)",
                            self.wallet_address)

    def _section(self, config_type: ConfigType) -> Dict:
        model = self.config_manager.get_config(config_type)
        return model.model_dump() if model else {}

    async def _private_key(self) -> Optional[str]:
        key = await secrets.get_async('PRIVATE_KEY', log_access=True)
        if key and key.startswith('gAAAAAB'):
            from cryptography.fernet import Fernet
            master = os.getenv('ENCRYPTION_KEY')
            if not master:
                raise RuntimeError("PRIVATE_KEY is encrypted but ENCRYPTION_KEY is not set")
            key = Fernet(master.encode()).decrypt(key.encode()).decode()
        return key or None

    def _derive_wallet(self, private_key: Optional[str]) -> Optional[str]:
        """Address the key controls. The stored WALLET_ADDRESS is only a note;
        funding a stale one would lose the money."""
        if not private_key:
            return None
        from eth_account import Account
        try:
            address = Account.from_key(private_key).address
        except Exception:   # the exception text may quote the key
            raise RuntimeError("PRIVATE_KEY is not a valid EVM key") from None
        if self.stored_wallet and self.stored_wallet.lower() != address.lower():
            logger.critical("Stored WALLET_ADDRESS does not belong to PRIVATE_KEY; "
                            "fund %s instead.", address)
        return address

    def wallet_info(self) -> Dict:
        return {'wallet_address': self.wallet_address,
                'wallet_address_stored': self.stored_wallet,
                'wallet_address_secret_mismatch': bool(
                    self.wallet_address and self.stored_wallet
                    and self.wallet_address.lower() != self.stored_wallet.lower())}

    async def _rpc_urls(self) -> Dict[str, List[str]]:
        from config.pool_engine import PoolEngine
        from config.rpc_provider import RPCProvider
        try:
            pool = await PoolEngine.get_instance()
            if not pool.initialized:
                await pool.initialize(self.db.pool)
        except Exception as e:
            logger.warning("RPC pool not available, using .env endpoints: %s", type(e).__name__)
        urls = {}
        for chain in RPC_CHAINS:
            found = await RPCProvider.get_rpcs(f'{chain.upper()}_RPC', max_count=3)
            if found:
                urls[chain] = found
        return urls

    async def _notifications(self) -> Dict:
        from monitoring.alerts import AlertPriority, NotificationChannel
        from monitoring.notification_engine import get_engine
        get_engine(db_pool=self.db.pool)
        token = await secrets.get_async('TELEGRAM_BOT_TOKEN', log_access=False)
        chat = await secrets.get_async('TELEGRAM_CHAT_ID', log_access=False)
        discord = await secrets.get_async('DISCORD_WEBHOOK_URL', log_access=False)
        channels = [NotificationChannel.TELEGRAM] if token else []
        return {
            'enabled': True,
            'telegram': {'bot_token': token, 'chat_id': chat, 'enabled': bool(token)},
            'discord': {'webhook_url': discord, 'enabled': bool(discord)},
            'channel_priorities': {p: list(channels) for p in AlertPriority},
            'priority_cooldowns': {AlertPriority.LOW: 300, AlertPriority.MEDIUM: 60,
                                   AlertPriority.HIGH: 10, AlertPriority.CRITICAL: 0},
            'max_retries': 3, 'retry_delay': 30,
            'aggregation_enabled': True, 'aggregation_window': 60}

    async def _initialize_with_retry(self) -> bool:
        """False when shutdown was requested first."""
        attempt = 0
        while not self.shutdown_event.is_set():
            try:
                await self._initialize()
                self.startup_error = None
                return True
            except Exception as e:
                delay = RETRY_SECONDS[min(attempt, len(RETRY_SECONDS) - 1)]
                attempt += 1
                self.startup_error = f"{type(e).__name__}: {str(e)[:200]}"
                logger.error("start-up attempt %d failed, retrying in %ds: %s", attempt, delay,
                             self.startup_error, exc_info=attempt == 1)
                await self._sleep(delay)
        return False

    async def _sleep(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self.shutdown_event.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    async def _start_telegram(self) -> None:
        try:
            from monitoring.telegram_bot import get_telegram_controller
            controller = get_telegram_controller(self.db.pool, module_name='dex')
            if await controller.initialize():
                controller.register_module(name='dex', engine=self.engine, start_method='run',
                                           stop_method='shutdown', positions_attr='active_positions')
                await controller.start_polling()
                self.telegram = controller
        except Exception as e:
            logger.warning("Telegram control not available: %s", e)

    def _embedded_dashboard(self):
        """Only when no dashboard module is running."""
        if os.getenv('DASHBOARD_MODULE_ENABLED', 'false').lower() in ('true', '1', 'yes'):
            return None
        from core.analytics_engine import AnalyticsEngine
        from monitoring.enhanced_dashboard import DashboardEndpoints
        return DashboardEndpoints(
            host='0.0.0.0', port=8080, config=self.engine.config, trading_engine=self.engine,
            portfolio_manager=self.engine.portfolio_manager,
            risk_manager=self.engine.risk_manager,
            alerts_system=self.engine.alert_manager.alerts_system
            if hasattr(self.engine.alert_manager, 'alerts_system') else None,
            config_manager=self.config_manager, db_manager=self.db,
            analytics_engine=AnalyticsEngine(db_manager=self.db))

    # ---- running --------------------------------------------------------

    async def _status_loop(self) -> None:
        while not self.shutdown_event.is_set():
            try:
                stats = await self.engine.get_stats()
                logger.info("status: %s, %d open, equity $%.2f, realised $%+.2f, rejected %s",
                            stats['state'], stats['active_positions'], stats['equity_usd'],
                            self.engine.portfolio_manager.realised, stats['last_rejections'] or '-')
                await self._persist_heartbeat(stats)
            except Exception as e:
                logger.error("status report failed: %s", e)
            await self._sleep(STATUS_INTERVAL_SECONDS)

    async def _persist_heartbeat(self, stats: Dict) -> None:
        """Row the dashboard uses to tell an idle engine from a dead one."""
        async with self.db.acquire() as conn:
            await conn.execute(
                "INSERT INTO dex_runtime_stats (id, updated_at, stats) VALUES (1, NOW(), $1::jsonb) "
                "ON CONFLICT (id) DO UPDATE SET updated_at = NOW(), stats = EXCLUDED.stats",
                _dumps({**self.wallet_info(), 'dry_run': self.dry_run,
                        'open_positions': stats['active_positions'], 'engine_stats': stats}))

    async def run(self) -> int:
        """Process exit code: 0 after a requested stop, 1 after a crash."""
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.shutdown_event.set)
        start_killswitch_poller()
        start_heartbeat()
        await self.server.start()
        logger.info("control API on %s:%d", self.server.host, self.server.port)
        tasks, code = [], 0
        try:
            if not await self._initialize_with_retry():
                return 0
            await self._start_telegram()
            engine_task = asyncio.create_task(self.engine.run(), name='engine')
            tasks = [engine_task, asyncio.create_task(self._status_loop(), name='status')]
            self.dashboard = self._embedded_dashboard()
            if self.dashboard:
                tasks.append(asyncio.create_task(self.dashboard.start(), name='dashboard'))
            stopper = asyncio.create_task(self.shutdown_event.wait())
            await asyncio.wait([engine_task, stopper], return_when=asyncio.FIRST_COMPLETED)
            stopper.cancel()
            if engine_task.done() and not self.shutdown_event.is_set():
                code = 1
                error = engine_task.exception()
                logger.critical("engine died: %r", error, exc_info=error)
        finally:
            await self._shutdown(tasks)
        return code

    async def _shutdown(self, tasks) -> None:
        logger.info("shutting down")
        self.shutdown_event.set()

        async def step(name, coro, seconds):
            try:
                await asyncio.wait_for(coro, seconds)
            except Exception as e:
                logger.error("shutdown step %s failed: %s: %s", name, type(e).__name__, e)

        if self.telegram:
            await step('telegram', self.telegram.stop_polling(), 3)
        if self.engine:
            if os.getenv('CLOSE_POSITIONS_ON_SHUTDOWN', 'false').lower() == 'true':
                await step('close positions', self.engine.emergency_close_all_positions(), 60)
            elif self.engine.active_positions:
                logger.info("keeping %d open position(s); they are restored on restart",
                            len(self.engine.active_positions))
            await step('engine', self.engine.stop(), 15)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await step('control API', self.server.stop(), 3)
        if self.db:
            await step('database', self.db.disconnect(), 5)
        logger.info("shutdown complete")


def main() -> int:
    parser = argparse.ArgumentParser(description="DEX spot trading")
    parser.add_argument('--mode', choices=['development', 'testing', 'production'],
                        default='production')
    parser.add_argument('--dry-run', action='store_true', help='paper trading, whatever .env says')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    StructuredLogger('TradingBot', {'mode': args.mode, 'log_dir': 'logs/dex_trading'})
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    dry_run = args.dry_run or resolve_module_dry_run('dex', default=True)
    os.environ['DRY_RUN'] = 'true' if dry_run else 'false'
    logger.info("DEX module starting in %s mode", 'DRY_RUN' if dry_run else 'LIVE')
    return asyncio.run(DexApplication(dry_run, args.mode).run())


if __name__ == "__main__":
    sys.exit(main())
