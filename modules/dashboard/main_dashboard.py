#!/usr/bin/env python3
"""
Standalone Dashboard Module

This module runs the dashboard independently of trading modules.
The dashboard will:
- Start even if trading modules fail or are disabled
- Connect directly to the database
- Show module status (online/offline) based on database state
- Provide access to all monitoring and configuration features

This decouples the dashboard from the DEX module so that:
- Dashboard is always accessible regardless of module health
- Users can configure modules via dashboard even when they're offline
- Pool Engine RPCs can be managed via dashboard
"""

import asyncio
import json
import os
import sys
import signal
import logging
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Load environment variables
load_dotenv()

# Setup logging
log_dir = Path("logs/dashboard")
log_dir.mkdir(parents=True, exist_ok=True)

from logging.handlers import RotatingFileHandler as _RotatingFileHandler

from core.heartbeat import start_heartbeat
from security.redaction import redact_secrets

_main_handler = _RotatingFileHandler(
    log_dir / 'dashboard.log', maxBytes=10*1024*1024, backupCount=5
)
_main_handler.setLevel(logging.INFO)

# Errors-only handler — keeps a focused stream for postmortem grep
# without trawling through the verbose INFO/DEBUG stream.
_errors_handler = _RotatingFileHandler(
    log_dir / 'dashboard_errors.log', maxBytes=5*1024*1024, backupCount=3
)
_errors_handler.setLevel(logging.ERROR)

_console_handler = logging.StreamHandler()
_console_handler.setLevel(logging.INFO)


class _JsonFormatter(logging.Formatter):
    """One valid JSON object per line. Building the object from a format
    string let a quote or newline in a message break or forge log lines."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            'timestamp': self.formatTime(record), 'level': record.levelname, 'logger': record.name,
            'message': record.getMessage(), 'module': record.module,
            'function': record.funcName, 'line': record.lineno,
        }
        if record.exc_info:
            entry['exception'] = self.formatException(record.exc_info)
        return redact_secrets(json.dumps(entry, ensure_ascii=False, default=str))


for _h in (_main_handler, _errors_handler, _console_handler):
    _h.setFormatter(_JsonFormatter())

logging.basicConfig(
    level=logging.INFO,
    handlers=[_main_handler, _errors_handler, _console_handler],
)
logger = logging.getLogger("Dashboard")



class StandaloneDashboard:
    """
    Standalone dashboard that runs independently of trading modules.

    This ensures the dashboard is always accessible for:
    - Monitoring module status
    - Viewing trading history and analytics
    - Configuring modules and Pool Engine RPCs
    - Managing system settings
    """

    def __init__(self):
        self.shutdown_event = asyncio.Event()
        self.db_manager = None
        self.config_manager = None
        self.dashboard = None
        self.pool_engine = None
        self.notifications = None
        self.telegram = None

    async def initialize(self):
        """Initialize dashboard with minimal dependencies"""
        logger.info("=" * 80)
        logger.info("🖥️  Standalone Dashboard Starting...")
        logger.info(f"Time: {datetime.now().isoformat()}")
        logger.info("=" * 80)

        try:
            # Build database config from environment
            db_config = {
                'DB_HOST': os.getenv('DB_HOST', 'postgres'),
                'DB_PORT': int(os.getenv('DB_PORT', 5432)),
                'DB_NAME': os.getenv('DB_NAME', 'tradingbot'),
                'DB_USER': os.getenv('DB_USER', 'bot_user'),
                'DB_PASSWORD': os.getenv('DB_PASSWORD', ''),
                'DB_POOL_MIN': 5,
                'DB_POOL_MAX': 10,
            }

            # Initialize database connection
            logger.info("Connecting to database...")
            from data.storage.database import DatabaseManager
            self.db_manager = DatabaseManager(db_config)
            await self.db_manager.connect()
            logger.info("✅ Database connected")

            # Initialize secrets manager with database
            logger.info("Initializing secrets manager...")
            from security.secrets_manager import secrets
            secrets.initialize(self.db_manager.pool)  # Not async - returns bool
            logger.info("✅ Secrets manager initialized")

            # Initialize config manager
            logger.info("Initializing config manager...")
            from config.config_manager import ConfigManager
            self.config_manager = ConfigManager()
            await self.config_manager.initialize(secrets.encryption_key())
            await self.config_manager.set_db_pool(self.db_manager.pool)
            logger.info("✅ Config manager initialized")

            # Try to initialize Pool Engine (for RPC management)
            try:
                logger.info("Initializing Pool Engine...")
                from config.pool_engine import PoolEngine
                self.pool_engine = await PoolEngine.get_instance()
                await self.pool_engine.initialize(self.db_manager.pool)
                logger.info("✅ Pool Engine initialized")
            except Exception as e:
                logger.warning(f"Pool Engine initialization failed (optional): {e}")
                self.pool_engine = None

            # Initialize dashboard with minimal dependencies
            logger.info("Initializing dashboard endpoints...")
            from monitoring.enhanced_dashboard import DashboardEndpoints

            self.dashboard = DashboardEndpoints(
                host="0.0.0.0",
                port=int(os.getenv('DASHBOARD_PORT', '8080')),
                config={},
                trading_engine=None,  # Will show as "Module Offline"
                portfolio_manager=None,
                order_manager=None,
                risk_manager=None,
                alerts_system=None,
                config_manager=self.config_manager,
                db_manager=self.db_manager,
                analytics_engine=None,
                pool_engine=self.pool_engine
            )

            logger.info("✅ Dashboard initialized")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize dashboard: {e}", exc_info=True)
            return False

    async def run(self) -> int:
        """Serve until a signal arrives. Returns the process exit code, so the
        orchestrator can tell a crash from a requested stop."""
        server = None
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self.shutdown_event.set)
        try:
            if not await self.initialize():
                return 1
            start_heartbeat()
            server = asyncio.create_task(self.dashboard.start(), name='dashboard-server')
            await self._start_messaging()
            stopping = asyncio.create_task(self.shutdown_event.wait())
            await asyncio.wait({server, stopping}, return_when=asyncio.FIRST_COMPLETED)
            if not stopping.done():
                stopping.cancel()
                logger.error("Dashboard server stopped unexpectedly", exc_info=server.exception())
                return 1
            return 0
        except Exception as e:
            logger.error(f"Critical error in dashboard: {e}", exc_info=True)
            return 1
        finally:
            await self.shutdown()
            if server:
                server.cancel()
                await asyncio.gather(server, return_exceptions=True)

    async def _start_messaging(self):
        """Telegram digests and commands. Optional: the dashboard runs without."""
        try:
            from monitoring.notification_engine import get_engine
            self.notifications = get_engine(db_pool=self.db_manager.pool)
            await self.notifications.start_periodic_jobs()
        except Exception as e:
            logger.warning(f"Telegram digests not started: {type(e).__name__}")
        try:
            from monitoring.telegram_bot import get_telegram_controller
            self.telegram = get_telegram_controller(self.db_manager.pool, module_name='dashboard')
            if await self.telegram.initialize():
                await self.telegram.start_polling()
        except Exception as e:
            logger.warning(f"Telegram commands not started: {type(e).__name__}")

    async def shutdown(self):
        """Graceful shutdown"""
        logger.info("🛑 Initiating dashboard shutdown...")

        for stop in (self.telegram and self.telegram.stop_polling,
                     self.notifications and self.notifications.stop_periodic_jobs):
            if stop:
                try:
                    await stop()
                except Exception as e:
                    logger.warning(f"Error stopping Telegram: {type(e).__name__}")

        try:
            if self.dashboard:
                await self.dashboard.stop()
                logger.info("✅ Dashboard stopped")
        except Exception as e:
            logger.warning(f"Error stopping dashboard: {e}")

        try:
            if self.db_manager:
                await self.db_manager.disconnect()
                logger.info("✅ Database disconnected")
        except Exception as e:
            logger.warning(f"Error disconnecting database: {e}")

        logger.info("✅ Dashboard shutdown complete")


if __name__ == "__main__":
    async def main() -> int:
        return await StandaloneDashboard().run()

    sys.exit(asyncio.run(main()))
