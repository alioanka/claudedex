#!/usr/bin/env python3
"""Solana spot trading module: Jupiter and pump.fun strategies, health server on 8082."""

import asyncio
import signal
import sys
import os
from pathlib import Path
from dotenv import load_dotenv
import logging
from datetime import datetime, timezone
import argparse
from aiohttp import web

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import Telegram controller for remote control
try:
    from monitoring.telegram_bot import get_telegram_controller
except ImportError:
    get_telegram_controller = None

# Load environment variables
load_dotenv()

# ============================================================================
# LOGGING SETUP - Separate files for main, errors, and trades
# With log rotation to prevent large file sizes
# ============================================================================
from logging.handlers import RotatingFileHandler

# Aligned with main.py's per-subprocess stdout/stderr log dir
# (self.name "Solana Trading" → logs/solana_trading/). Earlier this
# was logs/solana/ which left the operator with two parallel dirs
# for the same module and confused log-tail commands.
log_dir = Path("logs/solana_trading")
log_dir.mkdir(parents=True, exist_ok=True)

# Create formatters
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
trade_formatter = logging.Formatter('%(asctime)s - %(message)s')

# Root logger for Solana module
logger = logging.getLogger("SolanaTrading")
logger.setLevel(logging.INFO)

# Main log file - all messages - ROTATING at 10MB with 5 backups
main_handler = RotatingFileHandler(
    log_dir / 'solana_trading.log',
    maxBytes=10 * 1024 * 1024,  # 10 MB
    backupCount=5,
    encoding='utf-8'
)
main_handler.setLevel(logging.INFO)
main_handler.setFormatter(log_formatter)
logger.addHandler(main_handler)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(log_formatter)
logger.addHandler(console_handler)

# Error log file - only errors and above - ROTATING at 5MB with 3 backups
error_handler = RotatingFileHandler(
    log_dir / 'solana_errors.log',
    maxBytes=5 * 1024 * 1024,  # 5 MB
    backupCount=3,
    encoding='utf-8'
)
error_handler.setLevel(logging.ERROR)
error_handler.setFormatter(log_formatter)
logger.addHandler(error_handler)

# Trade logger - separate logger for trades only - ROTATING at 10MB with 5 backups
trade_logger = logging.getLogger("SolanaTrading.Trades")
trade_logger.setLevel(logging.INFO)
trade_handler = RotatingFileHandler(
    log_dir / 'solana_trades.log',
    maxBytes=10 * 1024 * 1024,  # 10 MB
    backupCount=5,
    encoding='utf-8'
)
trade_handler.setLevel(logging.INFO)
trade_handler.setFormatter(trade_formatter)
trade_logger.addHandler(trade_handler)
trade_logger.propagate = False  # Don't send to parent logger

# The engine and the shared libraries whose messages matter here
for _name in ("SolanaTradingEngine", "modules.solana_trading", "core"):
    _module_logger = logging.getLogger(_name)
    _module_logger.setLevel(logging.INFO)
    for _handler in (main_handler, console_handler, error_handler):
        _module_logger.addHandler(_handler)


class HealthServer:
    """Health, metrics and the control endpoints the dashboard proxies to.

    Binds to loopback: the control endpoints can sell positions and carry no
    authentication of their own, the dashboard provides it.
    """

    def __init__(self, app: 'SolanaTradingApplication', port: int = 8082):
        self.app = app
        self.host = os.getenv('SOLANA_HEALTH_HOST', '127.0.0.1')
        self.port = port
        self.runner = None
        self.web_app = web.Application(middlewares=[self._guard])
        add = self.web_app.router
        add.add_get('/health', self.health)
        add.add_get('/healthz', self.health)
        add.add_get('/ready', self.ready)
        add.add_get('/metrics', self.metrics)
        add.add_get('/stats', self.stats)
        add.add_get('/trading/status', self.trading_status)
        add.add_post('/trading/unblock', self.trading_unblock)
        add.add_post('/close-position', self.close_position)
        add.add_post('/close-all-positions', self.close_all_positions)

    @web.middleware
    async def _guard(self, request, handler):
        if self.app.engine is None:
            return web.json_response({'success': False, 'status': 'initializing',
                                      'error': 'Engine not initialized'}, status=503)
        try:
            return await handler(request)
        except web.HTTPException:
            raise
        except ValueError:
            return web.json_response({'success': False, 'error': 'Invalid request body'}, status=400)
        except Exception as e:
            logger.exception("Request %s failed", request.path)
            return web.json_response({'success': False, 'error': type(e).__name__}, status=500)

    async def health(self, request):
        """Liveness: 200 while the monitor loop runs. An RPC outage shows as 'degraded'."""
        engine = self.app.engine
        return web.json_response(await engine.get_health(), status=200 if engine.is_alive else 503)

    async def ready(self, request):
        health = await self.app.engine.get_health()
        ready = health['engine_running'] and health['rpc_connected'] and health['risk_can_trade']
        return web.json_response({**health, 'ready': ready}, status=200 if ready else 503)

    async def metrics(self, request):
        engine = self.app.engine
        health, risk = await engine.get_health(), engine.risk_metrics
        values = {
            'trades_total': engine.total_trades, 'winning_trades': engine.winning_trades,
            'losing_trades': engine.losing_trades, 'active_positions': len(engine.active_positions),
            'daily_trades': risk.daily_trades, 'total_pnl_sol': engine.total_pnl_sol,
            'total_fees_sol': engine.total_fees, 'daily_pnl_sol': risk.daily_pnl_sol,
            'engine_running': int(health['engine_running']), 'rpc_connected': int(health['rpc_connected']),
            'dry_run': int(health['dry_run']), 'risk_can_trade': int(health['risk_can_trade']),
            'stuck_exits': health['stuck_exits'], 'wallet_balance_sol': health['wallet_balance_sol'],
        }
        return web.Response(text=''.join(f'solana_{k} {v}\n' for k, v in values.items()))

    async def stats(self, request):
        engine = self.app.engine
        return web.json_response({
            'module': 'solana', 'stats': await engine.get_stats(), 'health': await engine.get_health(),
            'timestamp': datetime.now(timezone.utc).isoformat()})

    async def trading_status(self, request):
        engine = self.app.engine
        risk = engine.risk_metrics
        health = await engine.get_health()
        reasons = []
        if risk.daily_pnl_sol <= -risk.daily_loss_limit_sol:
            reasons.append(f"Daily loss limit reached ({risk.daily_pnl_sol:.4f} SOL)")
        if risk.get_block_remaining_seconds():
            reasons.append(f"{risk.consecutive_losses} losses in a row "
                           f"({risk.get_block_remaining_seconds() // 60} minutes left)")
        since = risk.loss_block_start
        hours = (datetime.now(timezone.utc) - since).total_seconds() / 3600 if since else 0
        return web.json_response({
            'success': True,
            'trading_blocked': not risk.can_trade,
            'block_reasons': reasons,
            'entries_blocked_by': health['entries_blocked_by'],
            'block_duration_hours': hours,
            'blocked_since': since.isoformat() if since else None,
            'daily_pnl_sol': risk.daily_pnl_sol,
            'daily_loss_limit_sol': risk.daily_loss_limit_sol,
            'consecutive_losses': risk.consecutive_losses,
            'max_consecutive_losses': risk.max_consecutive_losses,
            'active_positions': len(engine.active_positions),
            'max_positions': engine.max_positions,
            'risk_level': risk.risk_level,
            'mode': 'DRY_RUN' if engine.dry_run else 'LIVE',
            'sol_balance': health['wallet_balance_sol'],
            'sol_price_usd': engine.sol_price_usd,
        })

    async def trading_unblock(self, request):
        """Reset the daily-loss and/or the loss-streak block."""
        data = await request.json() if request.can_read_body else {}
        kind = data.get('reset_type', 'all')
        risk = self.app.engine.risk_metrics
        done = []
        if kind in ('all', 'daily_loss'):
            risk.daily_pnl_sol = risk.daily_pnl_usd = 0.0
            done.append('daily_loss')
        if kind in ('all', 'consecutive'):
            risk.clear_loss_block()
            done.append('consecutive_losses')
        logger.warning("Trading block reset by the operator: %s", ', '.join(done) or 'nothing')
        return web.json_response({'success': bool(done), 'message': 'Trading block reset',
                                  'reset_actions': done, 'can_trade': risk.can_trade})

    async def close_position(self, request):
        data = await request.json()
        mint = data.get('mint') if isinstance(data, dict) else None
        if not mint:
            return web.json_response({'success': False, 'error': 'Missing mint address'}, status=400)
        if mint not in self.app.engine.active_positions:
            return web.json_response({'success': False, 'error': 'No open position for this mint'}, status=404)
        closed, message = await self.app.engine.close_position(mint)
        body = {'success': closed, 'mint': mint, 'message': message}
        if not closed:
            body['error'] = message
        return web.json_response(body, status=200 if closed else 409)

    async def close_all_positions(self, request):
        engine = self.app.engine
        count = len(engine.active_positions)
        failed = await engine.close_all_positions()
        body = {'success': not failed, 'closed': count - len(failed), 'failed': failed,
                'message': f'Closed {count - len(failed)} of {count} positions'}
        if failed:
            body['error'] = '; '.join(failed.values())[:500]
        return web.json_response(body, status=409 if failed else 200)

    async def start(self):
        self.runner = web.AppRunner(self.web_app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, self.host, self.port).start()
        logger.info("Health server on http://%s:%s", self.host, self.port)

    async def stop(self):
        if self.runner:
            await self.runner.cleanup()


class SolanaTradingApplication:
    def __init__(self, mode: str = "production"):
        self.mode = mode
        self.engine = None
        self.health_server = None
        self.telegram_controller = None
        self.shutdown_event = asyncio.Event()
        self.config_manager = None
        self.db_pool = None
        self.health_port = int(os.getenv('SOLANA_HEALTH_PORT', '8082'))

    async def initialize(self):
        logger.info("Solana module starting (%s)", self.mode)
        await self._init_database()
        from modules.solana_trading.config.solana_config_manager import SolanaConfigManager
        from modules.solana_trading.core.solana_engine import SolanaTradingEngine
        self.config_manager = SolanaConfigManager(self.db_pool)
        await self.config_manager.initialize()
        engine = SolanaTradingEngine(
            rpc_url=None,        # every endpoint comes from the pool engine
            strategies=self.config_manager.get_enabled_strategies(),
            max_positions=self.config_manager.max_positions,
            mode=self.mode, config_manager=self.config_manager, db_pool=self.db_pool)
        try:
            from core.risk_manager import RiskManager
            from core.allocation_guard import AllocationGuard
            risk = RiskManager(config={}, config_manager=self.config_manager)
            risk.set_allocation_guard(AllocationGuard(self.db_pool, dry_run=False), 'solana')
            engine.set_risk_manager(risk)
        except Exception as e:
            logger.error("RiskManager unavailable, LIVE entries stay blocked: %s", e)
        await engine.initialize()
        self.engine = engine

    async def _init_database(self):
        import asyncpg
        try:
            from security.docker_secrets import get_database_url
            db_url = get_database_url()
        except ImportError:
            db_url = os.getenv('DATABASE_URL')
        if not db_url:
            logger.error("No database credentials: positions and trades are lost on restart, LIVE buys are refused")
            return
        for attempt in range(5):
            try:
                self.db_pool = await asyncpg.create_pool(db_url, min_size=1, max_size=5, command_timeout=30)
                break
            except (OSError, asyncpg.PostgresError) as e:
                logger.warning("Database not reachable (attempt %d): %s", attempt + 1, type(e).__name__)
                await asyncio.sleep(3)
        else:
            # Exit instead of trading without memory; main.py restarts the module.
            raise RuntimeError("database not reachable")
        from security.secrets_manager import secrets
        secrets.initialize(self.db_pool)
        try:
            from config.pool_engine import PoolEngine
            from config.rpc_provider import RPCProvider
            pool_engine = await PoolEngine.get_instance()
            await pool_engine.initialize(self.db_pool)
            RPCProvider.set_pool_engine(pool_engine)
        except Exception as e:
            logger.warning("Pool engine unavailable, using the .env RPC endpoints: %s", type(e).__name__)

    async def run(self):
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.shutdown_event.set)
        tasks = []
        try:
            self.health_server = HealthServer(self, port=self.health_port)
            await self.health_server.start()
            await self.initialize()
            await self._init_telegram()
            engine_task = asyncio.create_task(self.engine.run(), name='engine')
            stop_task = asyncio.create_task(self.shutdown_event.wait(), name='shutdown')
            tasks = [engine_task, stop_task,
                     asyncio.create_task(self._status_reporter(), name='status'),
                     asyncio.create_task(self._periodic_summary_reporter(), name='summary')]
            await asyncio.wait([engine_task, stop_task], return_when=asyncio.FIRST_COMPLETED)
            if not self.shutdown_event.is_set():
                engine_task.result()
                raise RuntimeError("engine loop ended")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.shutdown()

    async def _init_telegram(self):
        if not get_telegram_controller:
            return
        try:
            controller = get_telegram_controller(self.db_pool, module_name='solana')
            if await controller.initialize():
                await controller.start_polling()
                await controller.notify("Solana Trading Bot started. Send /help for commands.",
                                        priority="normal", category="lifecycle")
                self.telegram_controller = controller
        except Exception as e:
            logger.warning("Telegram controller unavailable: %s", type(e).__name__)

    async def _status_reporter(self):
        while True:
            try:
                stats = await self.engine.get_stats()
                logger.info("Status: %s", {k: v for k, v in stats.items() if k != 'positions'})
            except Exception as e:
                logger.error("Status reporter: %s", e)
            await asyncio.sleep(120)

    async def _periodic_summary_reporter(self):
        """Hourly digest in the 'summary' category, the one an operator in
        summary mode still receives."""
        interval = max(300, int(os.getenv('SOLANA_SUMMARY_INTERVAL_S') or 3600))
        while True:
            await asyncio.sleep(interval)
            alerts = self.engine.telegram_alerts
            if not (alerts and alerts.enabled):
                continue
            try:
                stats = await self.engine.get_stats()
                per_strategy = [p['strategy'] for p in stats['positions']]
                await alerts.send_stats_summary({
                    **{k: stats[k] for k in ('total_trades', 'winning_trades', 'losing_trades', 'win_rate',
                                             'total_pnl', 'daily_pnl', 'active_positions')},
                    'jupiter_trades': per_strategy.count('jupiter'),
                    'pumpfun_trades': per_strategy.count('pumpfun')})
            except Exception as e:
                logger.error("Periodic summary: %s", e)

    async def shutdown(self):
        """Stop within main.py's grace period. Open positions stay open: they
        are stored and restored, a restart must not liquidate them."""
        async def step(name, coro, timeout):
            try:
                await asyncio.wait_for(coro, timeout)
            except Exception as e:
                logger.warning("Shutdown of %s: %s", name, type(e).__name__)

        logger.info("Shutting down")
        if self.health_server:
            await step('health server', self.health_server.stop(), 1)
        if self.engine:
            await step('engine', self.engine.shutdown(), 7)
        if self.telegram_controller:
            await step('telegram', self.telegram_controller.stop_polling(), 1)
        if self.db_pool:
            await step('database', self.db_pool.close(), 1)
        logger.info("Shutdown complete")


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Solana Trading Bot - Jupiter/Pump.fun Trading"
    )

    parser.add_argument(
        '--mode',
        choices=['development', 'testing', 'production'],
        default='production',
        help='Operating mode'
    )

    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Run in simulation mode without real trades'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug logging'
    )

    return parser.parse_args()


async def main():
    """Main entry point"""
    args = parse_arguments()

    # Per-module DRY_RUN override (Phase 3 A6).
    # SOLANA_DRY_RUN env beats DRY_RUN; --dry-run CLI beats both.
    from core.dry_run import resolve_module_dry_run
    is_dry_run = resolve_module_dry_run('solana', default=True)
    if args.dry_run:
        is_dry_run = True
    # Mirror into DRY_RUN so downstream `os.getenv('DRY_RUN')` in the
    # engine picks up the resolved value.
    os.environ['DRY_RUN'] = 'true' if is_dry_run else 'false'

    # Without these gates LIVE could not be stopped, so a failure is fatal.
    from core.dry_run import start_killswitch_poller
    from core.heartbeat import start_heartbeat
    start_killswitch_poller()
    start_heartbeat()

    if args.debug:
        for name in ('SolanaTrading', 'SolanaTradingEngine'):
            logging.getLogger(name).setLevel(logging.DEBUG)

    app = SolanaTradingApplication(mode=args.mode)

    try:
        await app.run()
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    if sys.version_info < (3, 9):
        print("Python 3.9+ required")
        sys.exit(1)

    asyncio.run(main())
