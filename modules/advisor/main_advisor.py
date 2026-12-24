#!/usr/bin/env python3
"""
Financial Advisor Module — Main Entry Point

ADVICE-ONLY. No order execution. No trading keys.
Generates Long/Short/Neutral signals for CRYPTO, US equities,
BIST, FX/metals, and Turkish Midas funds for operator review.

Enabled via: ADVISOR_MODULE_ENABLED=true in .env (default FALSE)
Health server: http://0.0.0.0:8086  (env override: ADVISOR_HEALTH_PORT)

Configuration (DB-backed, config_type='advisor_config'):
  advisor_anthropic_model    — LLM for rationale generation
  enabled_markets            — comma-sep Market values
  run_interval_minutes       — advice cycle cadence (default 60)
  See modules/advisor/config/advisor_config.py for full inventory.

Kill switch:
  logs/.killswitch or logs/.pause_advisor: no cycles, no KAP polling

Logs: logs/advisor/
"""

import asyncio
import logging
import os
import signal
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging setup (before any module imports that might emit logs)
# ---------------------------------------------------------------------------

log_dir = Path("logs/advisor")
log_dir.mkdir(parents=True, exist_ok=True)

_log_fmt = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

_root = logging.getLogger()
_root.setLevel(logging.INFO)

_main_handler = RotatingFileHandler(
    log_dir / "advisor.log", maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
)
_main_handler.setFormatter(_log_fmt)
_main_handler.setLevel(logging.INFO)
_root.addHandler(_main_handler)

_error_handler = RotatingFileHandler(
    log_dir / "advisor_errors.log", maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
)
_error_handler.setFormatter(_log_fmt)
_error_handler.setLevel(logging.WARNING)
_root.addHandler(_error_handler)

_console = logging.StreamHandler()
_console.setFormatter(_log_fmt)
_root.addHandler(_console)

logger = logging.getLogger("AdvisorModule")

# ---------------------------------------------------------------------------
# Module imports (after path setup)
# ---------------------------------------------------------------------------

from aiohttp import web
import asyncpg

from modules.advisor.config.advisor_config import AdvisorConfigManager
from core.dry_run import is_global_kill_switch, is_module_paused, start_killswitch_poller
from core.heartbeat import start_heartbeat
from modules.advisor.core.advice_engine import AdviceEngine, json_safe
from modules.advisor.core.advisor_ml import AdvisorMLModel
from modules.advisor.core.data import activation
from modules.advisor.core.kap.classifier_worker import KapClassifierWorker
from modules.advisor.core.kap.forward_return_accumulator import ReturnAccumulator
from modules.advisor.core.kap.kap_listener import KapListener
from modules.advisor.core.kronos_forecaster import KronosForecaster
from modules.advisor.core.models import Market
from modules.advisor.core.portfolio_engine import AdvisorPortfolioEngine
from modules.advisor.core.risk_engine import AdvisorRiskEngine
from modules.advisor.core.telegram_notifier import AdvisorTelegramBot
from security.docker_secrets import get_database_url
from security.secrets_manager import secrets

# Analyzers
from modules.advisor.core.analyzers.crypto import CryptoAnalyzer
from modules.advisor.core.analyzers.us_equities import USEquitiesAnalyzer
from modules.advisor.core.analyzers.bist import BISTAnalyzer
from modules.advisor.core.analyzers.fx import FXAnalyzer
from modules.advisor.core.analyzers.midas_funds import MidasFundsAnalyzer


# ---------------------------------------------------------------------------
# Health server
# ---------------------------------------------------------------------------

class AdvisorHealthServer:
    """GET /health (liveness) and /status (diagnostics) on ADVISOR_HEALTH_PORT."""

    def __init__(self, app: "AdvisorApplication", host: str = "0.0.0.0", port: int = 8086):
        self.app = app
        self.host = host
        self.port = port
        self._runner = None

    async def start(self) -> None:
        web_app = web.Application()
        web_app.router.add_get("/health", self._health)
        web_app.router.add_get("/status", self._status)
        self._runner = web.AppRunner(web_app)
        await self._runner.setup()
        await web.TCPSite(self._runner, self.host, self.port).start()
        logger.info("[advisor] Health server on port %d", self.port)

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()

    async def _health(self, request: web.Request) -> web.Response:
        diag = self.app.engine.get_diagnostics()
        return web.json_response(json_safe({
            "status": self.app.state,
            "module": "advisor",
            "advice_only": True,
            "last_cycle_at": diag["last_cycle_at"],
            "cycle_count": diag["cycle_count"],
            "registered_markets": diag["registered_markets"],
            "kronos": diag["kronos_health"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }))

    async def _status(self, request: web.Request) -> web.Response:
        return web.json_response(json_safe(
            {"state": self.app.state, **self.app.engine.get_diagnostics()}))


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

_SECRET_KEYS = {
    "advisor_anthropic_api_key": "ADVISOR_ANTHROPIC_API_KEY",
    "advisor_openai_api_key": "ADVISOR_OPENAI_API_KEY",
    "advisor_fx_alphavantage_key": "ADVISOR_FX_ALPHAVANTAGE_KEY",
    "advisor_bist_api_key": "ADVISOR_BIST_API_KEY",
    "advisor_fonoloji_api_key": "ADVISOR_FONOLOJI_API_KEY",
}
_POLL_S = 5.0
_RETRY_S = 300.0  # after a failed cycle


class AdvisorApplication:
    def __init__(self):
        self.state = "starting"
        self.db_pool = None
        self.config: dict = {}
        self.config_mgr: Optional[AdvisorConfigManager] = None
        self.engine: Optional[AdviceEngine] = None

    async def _load_config(self) -> bool:
        """Refresh self.config in place: every component holds this dict.
        On a database error the last good configuration stays."""
        fresh = await self.config_mgr.load()
        if fresh is None:
            return False
        for config_key, secret in _SECRET_KEYS.items():
            if not fresh.get(config_key):
                fresh[config_key] = await self._secret(secret) or self.config.get(config_key, "")
        self.config.clear()
        self.config.update(fresh)
        return True

    @staticmethod
    async def _secret(name: str) -> Optional[str]:
        try:
            return await secrets.get_async(name, log_access=False)
        except Exception as exc:
            logger.warning("[advisor] could not read secret %s: %s", name, type(exc).__name__)
            return None

    @staticmethod
    def _idle_reason() -> Optional[str]:
        if is_global_kill_switch():
            return "kill switch"
        return "paused" if is_module_paused("advisor") else None

    async def run(self) -> None:
        logger.info("=== Financial Advisor Module Starting (advice only, no trading) ===")
        start_heartbeat()
        start_killswitch_poller()

        db_url = get_database_url()
        if not db_url:
            logger.error("No DATABASE_URL, cannot start.")
            return
        self.db_pool = await asyncpg.create_pool(
            db_url, min_size=1, max_size=5, command_timeout=60)
        workers = []
        health = telegram = None
        try:
            secrets.initialize(self.db_pool)
            self.config_mgr = AdvisorConfigManager(self.db_pool)
            while not await self._load_config():
                await asyncio.sleep(30)

            activation.install_yfinance_noise_filter()
            logger.info("  Turkish-stack sources: %s", activation.resolve_sources(self.config))

            telegram = AdvisorTelegramBot(self.config)
            await telegram.initialize(self.db_pool)
            self.engine = await self._build_engine(telegram)

            health = AdvisorHealthServer(
                self, port=int(os.getenv("ADVISOR_HEALTH_PORT", "8086")))
            await health.start()
            workers.append(asyncio.create_task(self._run_kap(telegram), name="kap"))
            await self._advice_loop()
        finally:
            logger.info("[advisor] Shutting down...")
            self.state = "stopped"
            for task in workers:
                task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if telegram:
                await telegram.close()
            if health:
                await health.stop()
            await self.db_pool.close()
            logger.info("[advisor] Stopped.")

    async def _build_engine(self, telegram: AdvisorTelegramBot) -> AdviceEngine:
        config = self.config
        analyzers = {
            Market.CRYPTO: CryptoAnalyzer(config, self.db_pool),
            Market.US_EQUITIES: USEquitiesAnalyzer(config, self.db_pool),
            Market.BIST: BISTAnalyzer(config, self.db_pool),
            Market.FX: FXAnalyzer(config, self.db_pool),
            Market.MIDAS_FUNDS: MidasFundsAnalyzer(config, self.db_pool),
        }
        for market, analyzer in analyzers.items():
            logger.info("  Analyzer [%s]: %s", market.value, analyzer.data_source_status().value)

        kronos = None
        if str(config.get("advisor_kronos_enabled", "false")).lower() == "true":
            kronos = KronosForecaster(
                variant=config.get("advisor_kronos_variant", "Kronos-mini"),
                device=config.get("advisor_kronos_device", "cpu"))
            await kronos.initialize()

        ml = AdvisorMLModel(config)  # used only when advisor_ml_enabled
        await asyncio.to_thread(ml.load)

        async def usdtry() -> Optional[float]:
            return await analyzers[Market.FX].current_price("USDTRY=X")

        return AdviceEngine(
            config=config,
            analyzers=analyzers,
            portfolio=AdvisorPortfolioEngine(self.db_pool, config, usdtry=usdtry),
            risk=AdvisorRiskEngine(config),
            kronos=kronos,
            telegram=telegram,
            db_pool=self.db_pool,
            advisor_ml=ml,
        )

    async def _advice_loop(self) -> None:
        loop = asyncio.get_running_loop()
        next_cycle = loop.time()
        while True:
            reason = self._idle_reason()
            state = reason or "running"
            if state != self.state:
                logger.info("[advisor] state: %s", state)
                self.state = state
            if reason is None and loop.time() >= next_cycle:
                try:
                    await self._load_config()
                    await self.engine.run_once()
                    next_cycle = loop.time() + 60 * self._interval_minutes()
                except Exception as exc:
                    logger.error("[advisor] cycle failed, retrying in %.0fs: %s",
                                 _RETRY_S, exc, exc_info=True)
                    next_cycle = loop.time() + _RETRY_S
            await asyncio.sleep(_POLL_S)

    def _interval_minutes(self) -> float:
        try:
            return max(5.0, float(self.config.get("run_interval_minutes", 60)))
        except (TypeError, ValueError):
            return 60.0

    async def _run_kap(self, telegram: AdvisorTelegramBot) -> None:
        """Run the KAP workers while advisor_kap_enabled is true and the module
        is neither paused nor stopped by the kill switch."""
        tasks: list = []
        try:
            while True:
                wanted = (str(self.config.get("advisor_kap_enabled", "false")).lower() == "true"
                          and self._idle_reason() is None)
                for task in [t for t in tasks if t.done()]:
                    tasks.remove(task)
                    logger.error("[advisor] KAP %s ended: %r", task.get_name(),
                                 None if task.cancelled() else task.exception())
                if wanted and not tasks:
                    tasks = self._start_kap(telegram)
                    logger.info("[advisor] KAP workers started")
                elif not wanted and tasks:
                    await self._cancel(tasks)
                    tasks = []
                    logger.info("[advisor] KAP workers stopped")
                await asyncio.sleep(_POLL_S)
        finally:
            await self._cancel(tasks)

    @staticmethod
    async def _cancel(tasks: list) -> None:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _start_kap(self, telegram: AdvisorTelegramBot) -> list:
        listener = KapListener(config=self.config, db_pool=self.db_pool)
        accumulator = ReturnAccumulator(config=self.config, db_pool=self.db_pool)
        classifier = KapClassifierWorker(
            config=self.config, db_pool=self.db_pool, telegram=telegram,
            portfolio=self.engine.portfolio,
            bist_analyzer=self.engine.analyzers[Market.BIST])
        return [
            asyncio.create_task(listener.run(), name="kap_listener"),
            asyncio.create_task(accumulator.run_daily(), name="kap_accumulator"),
            asyncio.create_task(classifier.run(), name="kap_classifier"),
        ]


async def main() -> None:
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, task.cancel)
    try:
        await AdvisorApplication().run()
    except asyncio.CancelledError:
        pass


if __name__ == "__main__":
    asyncio.run(main())
