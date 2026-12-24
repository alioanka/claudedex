#!/usr/bin/env python3
"""AI analysis subprocess: startup with retry, engine, graceful shutdown."""
import asyncio
import logging
import os
import signal
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import asyncpg
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("AIModule")

RETRY_SECONDS = (5, 15, 60, 300)


def setup_logging() -> None:
    log_dir = Path("logs/ai_analysis")
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    def add(target, handler, level=logging.INFO):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logging.getLogger(target).addHandler(handler)

    def rotating(name):
        return RotatingFileHandler(log_dir / name, encoding='utf-8',
                                   maxBytes=10 * 1024 * 1024, backupCount=5)

    logging.getLogger().setLevel(logging.INFO)
    add(None, rotating('ai.log'))
    add(None, rotating('ai_errors.log'), logging.WARNING)
    add(None, logging.StreamHandler())
    add('Claude_API', rotating('claude_api.log'))
    add('OpenAI_API', rotating('openai_api.log'))
    for noisy in ('httpx', 'httpx2', 'anthropic', 'openai'):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _build_risk_config(config_manager) -> dict:
    """Risk limits from the DB, under the names core.risk_manager reads.

    Sections are passed nested, and the limits whose names differ are aliased.
    A value that cannot be read is left out, so the RiskManager default applies.
    """
    from config.config_manager import ConfigType

    def _dump(model):
        if hasattr(model, 'model_dump'):
            return model.model_dump()
        return model.dict()

    cfg: dict = {}
    wanted = {'risk_management', 'portfolio', 'trading', 'position_management'}
    for config_type in ConfigType:
        if config_type.value not in wanted:
            continue
        try:
            model = config_manager.get_config(config_type)
            if model is not None:
                cfg[config_type.value] = _dump(model)
        except Exception:
            continue  # fail-soft: missing section -> RiskManager defaults

    risk = cfg.get('risk_management') or {}
    portfolio = cfg.get('portfolio') or {}

    flat_aliases = {
        'max_position_size_pct': (risk, 'max_position_size_percent'),
        'max_position_size_usd': (portfolio, 'max_position_size_usd'),
        'max_positions': (portfolio, 'max_positions'),
        'breaker.error_rate_max': (risk, 'breaker_error_rate_max'),
        'breaker.slippage_realized_bps_max': (risk, 'breaker_slippage_realized_bps_max'),
        'breaker.max_consecutive_losses': (risk, 'breaker_max_consecutive_losses'),
        'breaker.max_drawdown_pct': (risk, 'breaker_max_drawdown_pct'),
        'breaker.max_daily_loss_pct': (risk, 'breaker_max_daily_loss_pct'),
    }
    for dest, (src, key) in flat_aliases.items():
        try:
            val = src.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                cfg[dest] = val
        except Exception:
            continue
    return cfg


class AIApplication:
    def __init__(self):
        self.stop = asyncio.Event()
        self.db_pool = None
        self.engine = None
        self.telegram = None

    async def _create_engine(self):
        from modules.ai_analysis.core.ai_provider import SentimentAnalyst
        from modules.ai_analysis.core.sentiment_engine import SentimentEngine
        from security.secrets_manager import secrets as _secrets

        if self.db_pool is None:
            try:
                from security.docker_secrets import get_database_url
                url = get_database_url()
            except ImportError:
                url = os.getenv('DATABASE_URL') or os.getenv('DB_URL')
            if not url:
                raise RuntimeError("no database URL is configured")
            self.db_pool = await asyncpg.create_pool(url, min_size=1, max_size=4,
                                                     command_timeout=60)
        db_pool = self.db_pool
        _secrets.initialize(db_pool)
        from core.dry_run import load_module_dry_run
        dry_run = await load_module_dry_run(db_pool, 'ai')
        logger.info(f"Trading mode: {'DRY_RUN' if dry_run else 'LIVE'}")

        async def secret(name):
            return await _secrets.get_async(name, log_access=False) or os.getenv(name)

        async def credentials(exchange):
            prefix = exchange.upper()
            return await secret(f'{prefix}_API_KEY'), await secret(f'{prefix}_API_SECRET')

        keys = {'anthropic_key': await secret('ANTHROPIC_API_KEY'),
                'openai_key': await secret('OPENAI_API_KEY')}
        for name, value in keys.items():
            logger.info(f"{name}: {'configured' if value else 'missing'}")

        engine = SentimentEngine(db_pool, SentimentAnalyst(db_pool, **keys),
                                 credentials=credentials)
        try:
            await engine.initialize()
        except BaseException:
            await engine.close()
            raise
        engine.risk_manager = await self._create_risk_manager(engine)
        return engine

    async def _create_risk_manager(self, engine):
        """None on failure, which makes the engine refuse every live entry."""
        try:
            from config.config_manager import ConfigManager
            from core.allocation_guard import AllocationGuard
            from core.risk_manager import RiskManager

            async def balance():
                live = engine.exchange is not None and engine.exchange.live
                return await engine.exchange.free_balance() if live else 0.0

            config_manager = ConfigManager()
            await config_manager.initialize()
            manager = RiskManager(config=_build_risk_config(config_manager),
                                  config_manager=config_manager, balance_provider=balance)
            manager.set_allocation_guard(
                AllocationGuard(self.db_pool, dry_run=False, module='ai'), 'ai')
            return manager
        except Exception as e:
            logger.error(f"RiskManager unavailable, live entries will be refused: "
                         f"{type(e).__name__}: {e}")
            return None

    async def _start_telegram(self) -> None:
        try:
            from monitoring.telegram_bot import get_telegram_controller
            controller = get_telegram_controller(self.db_pool, module_name='ai')
            if await controller.initialize():
                await controller.start_polling()
                self.telegram = controller
        except Exception as e:
            logger.warning(f"Telegram control not available: {type(e).__name__}")

    async def _start_with_retry(self) -> bool:
        attempt = 0
        while not self.stop.is_set():
            try:
                self.engine = await self._create_engine()
                return True
            except Exception as e:
                delay = RETRY_SECONDS[min(attempt, len(RETRY_SECONDS) - 1)]
                attempt += 1
                logger.error(f"Startup attempt {attempt} failed, retrying in {delay}s: "
                             f"{type(e).__name__}: {str(e)[:200]}", exc_info=attempt == 1)
                try:
                    await asyncio.wait_for(self.stop.wait(), delay)
                except asyncio.TimeoutError:
                    pass
        return False

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.stop.set)
        from core.dry_run import start_killswitch_poller
        from core.heartbeat import start_heartbeat
        start_killswitch_poller()
        start_heartbeat()
        task = None
        try:
            if await self._start_with_retry():
                await self._start_telegram()
                task = asyncio.create_task(self.engine.run())
                stopped = asyncio.create_task(self.stop.wait())
                await asyncio.wait({task, stopped}, return_when=asyncio.FIRST_COMPLETED)
                stopped.cancel()
        finally:
            logger.info("Shutting down")
            await self._shutdown(task)
        if task and not self.stop.is_set() and task.done() and task.exception():
            raise task.exception()  # non-zero exit, so main.py restarts the module

    async def _shutdown(self, task) -> None:
        async def step(name, coro, seconds):
            try:
                await asyncio.wait_for(coro, seconds)
            except Exception as e:
                logger.error(f"Shutdown step '{name}' failed: {type(e).__name__}")

        if self.telegram:
            await step('telegram', self.telegram.stop_polling(), 2)
        if self.engine:
            self.engine.request_stop()
            if task:
                await asyncio.wait({task}, timeout=3)
                # Only an LLM call may be cut off, never an order without its stop yet.
                await step('orders in progress', self.engine.settle(), 9)
                task.cancel()
                await asyncio.wait({task}, timeout=4)
            await step('engine', self.engine.close(), 2)
        if self.db_pool:
            await step('database', self.db_pool.close(), 2)
        logger.info("Shutdown complete")


def main() -> None:
    setup_logging()
    asyncio.run(AIApplication().run())


if __name__ == "__main__":
    main()
