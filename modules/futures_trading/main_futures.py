#!/usr/bin/env python3
"""Futures trading subprocess: config, engine, control API, shutdown.

The control API starts first and stays up while the database or the exchange is
unreachable, so the dashboard can show why. It can close positions and has no
authentication, so it listens on loopback only (FUTURES_HEALTH_HOST overrides).
"""
import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import asyncpg
from aiohttp import web
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("FuturesTrading")

RETRY_SECONDS = (5, 15, 60, 300)
STATS_INTERVAL_SECONDS = 3600


class TradeLogFilter(logging.Filter):
    """futures_trades.log keeps position events and the hourly summary."""
    MARKERS = ('Position opened:', 'Position closed:', 'Hourly summary:')

    def filter(self, record):
        message = record.getMessage()
        return any(m in message for m in self.MARKERS)


def setup_logging() -> None:
    log_dir = Path("logs/futures_trading")
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    def add(handler, level, log_filter=None):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        if log_filter:
            handler.addFilter(log_filter)
        root.addHandler(handler)

    def rotating(name):
        return RotatingFileHandler(log_dir / name, encoding='utf-8',
                                   maxBytes=10 * 1024 * 1024, backupCount=5)

    add(rotating('futures_trading.log'), logging.INFO)
    add(rotating('futures_errors.log'), logging.WARNING)
    add(rotating('futures_trades.log'), logging.INFO, TradeLogFilter())
    add(logging.StreamHandler(), logging.INFO)


def _error(message: str, status: int) -> web.Response:
    return web.json_response({'success': False, 'error': message}, status=status)


@web.middleware
async def api_errors(request, handler):
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception as e:
        logger.error(f"{request.method} {request.path} failed: {e}", exc_info=True)
        return _error('internal error, see the futures log', 500)


class HealthServer:
    def __init__(self, app: 'FuturesTradingApplication', host: str, port: int):
        self.app = app
        self.host = host
        self.port = port
        self.runner = None
        self.web_app = web.Application(middlewares=[api_errors])
        self.web_app.add_routes([
            web.get('/health', self.health),
            web.get('/healthz', self.health),
            web.get('/ready', self.ready),
            web.get('/metrics', self.metrics),
            web.get('/stats', self.stats),
            web.get('/positions', self.positions),
            web.get('/trades', self.trades),
            web.get('/trading/status', self.trading_status),
            web.post('/position/close', self.close_position),
            web.post('/positions/close-all', self.close_all),
            web.post('/trading/unblock', self.unblock),
        ])

    async def start(self) -> None:
        self.runner = web.AppRunner(self.web_app, access_log=None)
        await self.runner.setup()
        await web.TCPSite(self.runner, self.host, self.port).start()
        logger.info(f"Control API on http://{self.host}:{self.port}")

    async def stop(self) -> None:
        if self.runner:
            await self.runner.cleanup()

    def _engine(self):
        if self.app.engine is None:
            raise web.HTTPServiceUnavailable(
                text=json.dumps({'success': False, 'error': 'Engine not initialized',
                                 'detail': self.app.startup_error}),
                content_type='application/json')
        return self.app.engine

    async def health(self, request):
        # Liveness: 200 as long as the process answers. The body says how well it is.
        if self.app.engine is None:
            return web.json_response({'status': 'initializing',
                                      'last_error': self.app.startup_error})
        return web.json_response(await self.app.engine.get_health())

    async def ready(self, request):
        health = await self._engine().get_health()
        ready = health['status'] == 'healthy' and health['risk_can_trade']
        return web.json_response({'ready': ready, **health}, status=200 if ready else 503)

    async def metrics(self, request):
        engine = self._engine()
        stats, health = await engine.get_stats(), await engine.get_health()
        values = {
            'futures_trades_total': stats['total_trades'],
            'futures_winning_trades': stats['winning_trades'],
            'futures_losing_trades': stats['losing_trades'],
            'futures_active_positions': stats['active_positions'],
            'futures_daily_trades': stats['daily_trades'],
            'futures_total_pnl_usd': float(stats['total_pnl'].replace('$', '')),
            'futures_daily_pnl_usd': health['daily_pnl'],
            'futures_engine_running': int(health['engine_running']),
            'futures_exchange_connected': int(health['exchange_connected']),
            'futures_dry_run': int(health['dry_run']),
            'futures_risk_can_trade': int(health['risk_can_trade']),
            'futures_consecutive_losses': health['consecutive_losses'],
        }
        return web.Response(text='\n'.join(f'{k} {v}' for k, v in values.items()) + '\n',
                            content_type='text/plain')

    async def stats(self, request):
        engine = self._engine()
        return web.json_response({
            'module': 'futures', 'stats': await engine.get_stats(),
            'health': await engine.get_health(),
            'timestamp': datetime.now(timezone.utc).isoformat()})

    async def positions(self, request):
        positions = self._engine().positions_payload()
        return web.json_response({'success': True, 'positions': positions, 'count': len(positions)})

    async def trades(self, request):
        engine = self._engine()
        try:
            limit = min(max(int(request.query.get('limit', 50)), 1), 1000)
        except ValueError:
            return _error('limit must be a number', 400)
        if not self.app.db_pool:
            return _error('database unavailable', 503)
        async with self.app.db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, symbol, side, entry_price, exit_price, size, notional_value, leverage,
                       pnl, pnl_pct, fees, net_pnl, exit_reason, entry_time, exit_time,
                       duration_seconds, is_simulated, metadata->>'funding_usd' AS funding_usd
                FROM futures_trades
                WHERE is_simulated = $1 AND exchange = $2 AND network = $3
                ORDER BY exit_time DESC LIMIT $4
                """, engine.dry_run, engine.exchange, engine.network, limit)
        numeric = ('entry_price', 'exit_price', 'size', 'notional_value', 'pnl', 'pnl_pct',
                   'fees', 'net_pnl')
        trades = [{
            'trade_id': str(r['id']), 'symbol': r['symbol'], 'side': r['side'],
            'leverage': r['leverage'], **{k: float(r[k]) for k in numeric},
            'funding_usd': float(r['funding_usd'] or 0),
            'opened_at': r['entry_time'].isoformat() if r['entry_time'] else None,
            'closed_at': r['exit_time'].isoformat() if r['exit_time'] else None,
            'close_reason': r['exit_reason'], 'is_simulated': r['is_simulated'],
            'duration_seconds': r['duration_seconds'],
        } for r in rows]
        return web.json_response({'success': True, 'trades': trades, 'count': len(trades)})

    @staticmethod
    async def _json(request) -> dict:
        if not request.can_read_body:
            return {}
        try:
            data = await request.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text=json.dumps(
                {'success': False, 'error': 'body must be a JSON object'}),
                content_type='application/json')
        return data

    async def close_position(self, request):
        from modules.futures_trading.exchanges.perp_client import canonical_symbol
        engine = self._engine()
        symbol = canonical_symbol((await self._json(request)).get('symbol'))
        if not symbol:
            return _error('symbol is required', 400)
        if symbol not in engine.active_positions:
            return web.json_response({
                'success': False, 'already_closed': True, 'error': f'{symbol} has no open position',
                'active_positions': list(engine.active_positions)}, status=404)
        if not await engine._close_position(symbol, "manual_close"):
            return _error(f'{symbol} could not be closed and is still open; see the futures log', 502)
        return web.json_response({'success': True, 'message': f'Position {symbol} closed'})

    async def close_all(self, request):
        engine = self._engine()
        closed = await engine.close_all_positions()
        remaining = list(engine.active_positions)
        if remaining:
            return _error(f'Closed {closed}; still open: {", ".join(remaining)}', 502)
        return web.json_response({'success': True, 'message': f'Closed {closed} positions'})

    async def trading_status(self, request):
        engine = self._engine()
        risk, reason = engine.risk_metrics, engine.entry_block_reason()
        return web.json_response({
            'success': True, 'trading_blocked': reason is not None,
            'block_reasons': [reason] if reason else [], 'can_trade': reason is None,
            'daily_pnl': risk.daily_pnl, 'daily_loss_limit': risk.daily_loss_limit,
            'consecutive_losses': risk.consecutive_losses,
            'max_consecutive_losses': risk.max_consecutive_losses,
            'risk_level': risk.risk_level, 'daily_trades': risk.daily_trades})

    async def unblock(self, request):
        risk = self._engine().risk_metrics
        reset = (await self._json(request)).get('reset_type', 'all')
        if reset not in ('daily', 'consecutive', 'all'):
            return _error("reset_type must be 'daily', 'consecutive' or 'all'", 400)
        before = risk.daily_pnl, risk.consecutive_losses
        if reset in ('daily', 'all'):
            risk.daily_pnl, risk.daily_trades = 0.0, 0
        if reset in ('consecutive', 'all'):
            risk.consecutive_losses = 0
        logger.warning(f"Loss breakers reset by operator ({reset}); daily PnL was "
                       f"${before[0]:.2f}, loss streak {before[1]}")
        return web.json_response({
            'success': True, 'message': f'Trading unblocked ({reset} reset)',
            'previous_daily_pnl': before[0], 'previous_consecutive_losses': before[1],
            'can_trade': risk.can_trade})


class FuturesTradingApplication:
    def __init__(self, dry_run: bool = False):
        self.force_dry_run = dry_run
        self.engine = None
        self.db_pool = None
        self.telegram = None
        self.startup_error = None
        self.shutdown_event = asyncio.Event()
        self.server = HealthServer(self, os.getenv('FUTURES_HEALTH_HOST', '127.0.0.1'),
                                   int(os.getenv('FUTURES_HEALTH_PORT', '8081')))

    async def _connect_database(self) -> None:
        try:
            from security.docker_secrets import get_database_url
            url = get_database_url()
        except ImportError:
            url = os.getenv('DATABASE_URL') or os.getenv('DB_URL')
        if not url:
            raise RuntimeError("no database URL is configured")
        self.db_pool = await asyncpg.create_pool(url, min_size=1, max_size=5, command_timeout=60)

    async def _initialize(self) -> None:
        from modules.futures_trading.config.futures_config_manager import FuturesConfigManager
        from modules.futures_trading.core.futures_engine import FuturesTradingEngine
        from modules.futures_trading.futures_risk_manager import FuturesRiskManager
        from security.secrets_manager import secrets

        if self.db_pool is None:
            await self._connect_database()
        from core.dry_run import load_module_dry_run
        dry_run = await load_module_dry_run(self.db_pool, 'futures', forced=self.force_dry_run)
        logger.info(f"Trading mode: {'DRY_RUN' if dry_run else 'LIVE'}")
        secrets.initialize(self.db_pool)
        config = FuturesConfigManager(db_pool=self.db_pool)
        await config.initialize()
        engine = FuturesTradingEngine(
            config, db_pool=self.db_pool,
            risk_manager=FuturesRiskManager(config.risk_manager_config()))
        await engine.initialize()
        self.engine = engine

    async def _initialize_with_retry(self) -> bool:
        """False if shutdown was requested first."""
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
                logger.error(f"Startup attempt {attempt} failed, retrying in {delay}s: "
                             f"{self.startup_error}", exc_info=attempt == 1)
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
            from security.secrets_manager import secrets
            # The controller reads secrets synchronously, which inside a running
            # loop only sees the cache; fill it first.
            for name in ('TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID', 'TELEGRAM_ADMIN_IDS'):
                await secrets.get_async(name, log_access=False)
            controller = get_telegram_controller(self.db_pool, module_name='futures')
            if await controller.initialize():
                controller.register_module(name='futures', engine=self.engine, start_method='run',
                                           stop_method='shutdown', positions_attr='active_positions')
                await controller.start_polling()
                self.telegram = controller
        except Exception as e:
            logger.warning(f"Telegram control not available: {e}")

    async def _summary_loop(self) -> None:
        while not self.shutdown_event.is_set():
            await self._sleep(STATS_INTERVAL_SECONDS)
            s = await self.engine.get_stats()
            logger.info(f"Hourly summary: {s['total_trades']} trades, win rate {s['win_rate']}, "
                        f"PF {s['profit_factor']}, net {s['net_pnl']}, today {s['daily_pnl']}, "
                        f"open {s['active_positions']} ({s['unrealized_pnl']}), "
                        f"max drawdown {s['max_drawdown_pct']}")

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.shutdown_event.set)
        from core.dry_run import start_killswitch_poller
        from core.heartbeat import start_heartbeat
        start_killswitch_poller()
        start_heartbeat()
        await self.server.start()

        tasks = []
        try:
            if not await self._initialize_with_retry():
                return
            await self._start_telegram()
            tasks = [asyncio.create_task(self.engine.run()),
                     asyncio.create_task(self._summary_loop())]
            await self.shutdown_event.wait()
        finally:
            logger.info("Shutting down")
            await self._shutdown(tasks)

    async def _shutdown(self, tasks) -> None:
        async def step(name, coro, seconds):
            try:
                await asyncio.wait_for(coro, seconds)
            except Exception as e:
                logger.error(f"Shutdown step '{name}' failed: {type(e).__name__}: {e}")

        if self.telegram:
            await step('telegram', self.telegram.stop_polling(), 3)
        if self.engine:
            if os.getenv('CLOSE_POSITIONS_ON_SHUTDOWN', 'false').lower() == 'true':
                await step('close positions', self.engine.close_all_positions(), 8)
            elif self.engine.active_positions:
                logger.info(f"Keeping {len(self.engine.active_positions)} open position(s); "
                            "they are restored from the database on restart")
            self.engine.request_stop()
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=5)
            for task in pending:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if self.engine:
            await step('engine', self.engine.shutdown(), 4)
        await step('control API', self.server.stop(), 3)
        if self.db_pool:
            await step('database', self.db_pool.close(), 3)
        logger.info("Shutdown complete")


def main() -> None:
    parser = argparse.ArgumentParser(description="Futures trading (Binance / Bybit perpetuals)")
    parser.add_argument('--dry-run', action='store_true', help='paper trading, whatever .env says')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    setup_logging()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    asyncio.run(FuturesTradingApplication(dry_run=args.dry_run).run())


if __name__ == "__main__":
    main()
