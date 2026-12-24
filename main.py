#!/usr/bin/env python3
"""ClaudeDex orchestrator: runs every enabled module as its own subprocess.

Each enabled module gets one supervisor coroutine that starts it, restarts it
with exponential backoff when it dies, restarts it when its event loop hangs,
and honours logs/.restart_<module>. No supervisor can block another.
"""

import asyncio
import ctypes
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import psutil
from dotenv import load_dotenv

load_dotenv()

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        RotatingFileHandler(LOG_DIR / 'orchestrator.log',
                            maxBytes=10 * 1024 * 1024, backupCount=5),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger("Orchestrator")

TICK_SECONDS = 2.0
STARTUP_STAGGER_SECONDS = 1.0
STOP_GRACE_SECONDS = float(os.getenv('ORCHESTRATOR_STOP_GRACE_SECONDS', '25'))
# A module that keeps dying is retried forever, but ever more slowly. An hour
# of uptime earns back a fast first retry.
RESTART_BACKOFF_SECONDS = (5, 15, 60, 300, 900)
STABLE_AFTER_SECONDS = 3600
# Generous on purpose: an ML retrain may legitimately hold a loop for minutes.
HANG_SECONDS = float(os.getenv('ORCHESTRATOR_HANG_SECONDS', '900'))
STATUS_INTERVAL_SECONDS = 300
LOG_ROTATE_INTERVAL_SECONDS = 60
MAINTENANCE_INTERVAL_SECONDS = 24 * 3600
CAPTURE_LOG_MAX_BYTES = 10 * 1024 * 1024
CAPTURE_LOG_BACKUPS = 3

SECRETS_DIR = Path('/run/secrets')


def _check_encryption_key() -> bool:
    # Same places as security/secrets_manager.py.
    for key_file in (SECRETS_DIR / 'encryption_key',
                     Path(os.getenv('ENCRYPTION_KEY_FILE', '/secure/encryption.key')),
                     Path('.encryption_key')):
        try:
            if len(key_file.read_text().strip()) >= 32:
                return True
        except OSError:
            pass
    return bool(os.getenv('ENCRYPTION_KEY'))


def _check_database_credentials() -> bool:
    return bool(
        (SECRETS_DIR / 'db_password').exists()
        or os.getenv('DATABASE_URL')
        or os.getenv('DB_PASSWORD')
        or (os.getenv('DB_HOST') and os.getenv('DB_NAME'))
    )


def rotate_capture_log(path: Path, max_bytes: int = CAPTURE_LOG_MAX_BYTES,
                       backups: int = CAPTURE_LOG_BACKUPS) -> bool:
    """Copy-then-truncate rotation for a file a child process holds open.

    Renaming would leave the child writing to the renamed inode forever, so the
    file is truncated in place. That is safe because it was opened O_APPEND.
    """
    try:
        if path.stat().st_size < max_bytes:
            return False
        for i in range(backups - 1, 0, -1):
            src = path.with_name(f"{path.name}.{i}")
            if src.exists():
                src.replace(path.with_name(f"{path.name}.{i + 1}"))
        shutil.copyfile(path, path.with_name(f"{path.name}.1"))
        os.truncate(path, 0)
        return True
    except OSError as e:
        logger.warning("Log rotation failed for %s: %s", path, e)
        return False


_LIBC = ctypes.CDLL(None)  # loaded before any fork
_PR_SET_PDEATHSIG = 1


def _child_setup() -> None:
    """Runs in the forked child, before exec."""
    os.setsid()  # a terminal Ctrl-C must reach only us; we stop the children
    try:
        # Die with the orchestrator instead of trading on as an orphan.
        _LIBC.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass
    try:
        # Under memory pressure the kernel should pick a module, which gets
        # restarted, and not the orchestrator, which takes everything down.
        with open('/proc/self/oom_score_adj', 'w') as fh:
            fh.write('500')
    except OSError:
        pass


def describe_exit(code: Optional[int]) -> str:
    if code is None:
        return "still running"
    if code == -signal.SIGKILL:
        return "killed by SIGKILL (out of memory is the usual cause)"
    if code < 0:
        try:
            return f"killed by {signal.Signals(-code).name}"
        except ValueError:
            return f"killed by signal {-code}"
    return f"exit code {code}"


class ModuleProcess:
    """One module subprocess: how to start it, stop it and judge its health."""

    # These decrypt wallet or exchange secrets at boot.
    NEEDS_ENCRYPTION_KEY = {'dex', 'futures', 'solana', 'copy_trading', 'arbitrage'}

    def __init__(self, name: str, script_path: str, enabled_env_var: str, module_key: str):
        self.name = name
        self.script_path = script_path
        self.enabled_env_var = enabled_env_var
        self.module_key = module_key
        self.process: Optional[subprocess.Popen] = None
        self.restart_count = 0          # lifetime, for the status report
        self.consecutive_failures = 0   # drives the backoff
        self.started_at = 0.0           # time.monotonic()
        self._psutil: Optional[psutil.Process] = None

        # The advisor's own logger writes to logs/advisor, not financial_advisor.
        dir_name = 'advisor' if module_key == 'advisor' else name.lower().replace(' ', '_')
        self.log_dir = LOG_DIR / dir_name
        self.heartbeat_file = LOG_DIR / f".heartbeat_{module_key}"
        self.restart_flag = LOG_DIR / f".restart_{module_key}"

    def is_enabled(self) -> bool:
        default = 'true' if self.module_key in ('dashboard', 'capital_guard') else 'false'
        return os.getenv(self.enabled_env_var, default).strip().lower() in ('true', '1', 'yes', 'on')

    def validate_secrets(self) -> Tuple[bool, List[str]]:
        """Only what no module can start without. API keys, wallets and RPC
        endpoints live in the database, so modules check those themselves."""
        errors = []
        if self.module_key in self.NEEDS_ENCRYPTION_KEY and not _check_encryption_key():
            errors.append("no .encryption_key file and no ENCRYPTION_KEY env var")
        if not _check_database_credentials():
            errors.append("no database credentials (docker secret, DATABASE_URL or DB_PASSWORD)")
        return not errors, errors

    def start(self) -> bool:
        if not Path(self.script_path).exists():
            logger.error("❌ %s script not found: %s", self.name, self.script_path)
            return False
        ok, errors = self.validate_secrets()
        if not ok:
            logger.error("❌ %s cannot start: %s", self.name, "; ".join(errors))
            return False
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.heartbeat_file.unlink(missing_ok=True)
            env = {**os.environ, 'CLAUDEDEX_HEARTBEAT_FILE': str(self.heartbeat_file.resolve())}
            # Files, not PIPEs: an unread pipe fills up and freezes the child.
            with open(self.log_dir / 'stdout.log', 'ab') as out, \
                    open(self.log_dir / 'stderr.log', 'ab') as err:
                self.process = subprocess.Popen(
                    [sys.executable, "-u", self.script_path],
                    stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                    env=env, preexec_fn=_child_setup,
                )
        except Exception as e:
            logger.error("❌ Failed to start %s: %s", self.name, e)
            return False
        self.started_at = time.monotonic()
        self._psutil = None
        logger.info("✅ %s started (PID %d, logs in %s/)", self.name, self.process.pid, self.log_dir)
        return True

    def is_running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def uptime(self) -> float:
        return time.monotonic() - self.started_at if self.started_at else 0.0

    def heartbeat_age(self) -> Optional[float]:
        """Seconds since the module's event loop last beat; None if it never has."""
        try:
            return time.time() - self.heartbeat_file.stat().st_mtime
        except OSError:
            return None

    def is_hung(self) -> bool:
        age = self.heartbeat_age()
        return self.is_running() and age is not None and 0 < HANG_SECONDS < age

    def next_backoff(self) -> float:
        """Delay before the next start, given that the process is down."""
        if self.started_at and self.uptime() >= STABLE_AFTER_SECONDS:
            self.consecutive_failures = 0
        delay = RESTART_BACKOFF_SECONDS[
            min(self.consecutive_failures, len(RESTART_BACKOFF_SECONDS) - 1)]
        self.consecutive_failures += 1
        return float(delay)

    async def stop(self, grace: float = STOP_GRACE_SECONDS) -> None:
        """SIGINT, because asyncio.run() turns it into a cancellation that runs
        every module's cleanup, while a bare SIGTERM kills most of them dead."""
        if not self.is_running():
            return
        try:
            self.process.send_signal(signal.SIGINT)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not self.is_running():
                logger.info("%s stopped (%s)", self.name, describe_exit(self.process.returncode))
                return
            await asyncio.sleep(0.1)
        logger.warning("⚠️  %s did not stop within %.0fs, killing it", self.name, grace)
        self.process.kill()
        while self.is_running():
            await asyncio.sleep(0.05)

    def rotate_logs(self) -> None:
        for stream in ('stdout.log', 'stderr.log'):
            rotate_capture_log(self.log_dir / stream)

    def resource_usage(self) -> Tuple[float, float]:
        """(cpu %, RSS in MB). CPU is averaged since the previous call."""
        if self._psutil is None or self._psutil.pid != self.process.pid:
            self._psutil = psutil.Process(self.process.pid)
        return (self._psutil.cpu_percent(interval=None),
                self._psutil.memory_info().rss / 1024 / 1024)


# Order is start order: the dashboard comes first so the operator always has a
# control plane. See the module and port tables in CLAUDE.md.
def build_modules() -> Dict[str, ModuleProcess]:
    specs = [
        ModuleProcess(name="Dashboard", module_key="dashboard",
                      script_path="modules/dashboard/main_dashboard.py",
                      enabled_env_var="DASHBOARD_MODULE_ENABLED"),
        # On by default: it can only stop LIVE entries, and while it is down
        # core.live_gate refuses every one of them.
        ModuleProcess(name="Capital Guard", module_key="capital_guard",
                      script_path="modules/capital_guard/main_capital_guard.py",
                      enabled_env_var="CAPITAL_GUARD_MODULE_ENABLED"),
        ModuleProcess(name="DEX Trading", module_key="dex",
                      script_path="modules/dex_trading/main_dex.py",
                      enabled_env_var="DEX_MODULE_ENABLED"),
        ModuleProcess(name="Futures Trading", module_key="futures",
                      script_path="modules/futures_trading/main_futures.py",
                      enabled_env_var="FUTURES_MODULE_ENABLED"),
        ModuleProcess(name="Solana Trading", module_key="solana",
                      script_path="modules/solana_trading/main_solana.py",
                      enabled_env_var="SOLANA_MODULE_ENABLED"),
        ModuleProcess(name="Sniper", module_key="sniper",
                      script_path="modules/sniper/main_sniper.py",
                      enabled_env_var="SNIPER_MODULE_ENABLED"),
        ModuleProcess(name="AI Analysis", module_key="ai_analysis",
                      script_path="modules/ai_analysis/main_ai.py",
                      enabled_env_var="AI_MODULE_ENABLED"),
        ModuleProcess(name="Arbitrage", module_key="arbitrage",
                      script_path="modules/arbitrage/main_arbitrage.py",
                      enabled_env_var="ARBITRAGE_MODULE_ENABLED"),
        ModuleProcess(name="Copy Trading", module_key="copy_trading",
                      script_path="modules/copy_trading/main_copy.py",
                      enabled_env_var="COPY_TRADING_MODULE_ENABLED"),
        ModuleProcess(name="Polymarket", module_key="polymarket",
                      script_path="modules/polymarket/main_polymarket.py",
                      enabled_env_var="POLYMARKET_MODULE_ENABLED"),
        ModuleProcess(name="Orchestrator AI", module_key="orchestrator_ai",
                      script_path="modules/orchestrator_ai/main_orchestrator_ai.py",
                      enabled_env_var="ORCHESTRATOR_AI_MODULE_ENABLED"),
        ModuleProcess(name="Meta Controller", module_key="meta_controller",
                      script_path="modules/meta_controller/main_meta_controller.py",
                      enabled_env_var="META_CONTROLLER_MODULE_ENABLED"),
        ModuleProcess(name="Regime Allocator", module_key="regime_allocator",
                      script_path="modules/regime_allocator/main_regime_allocator.py",
                      enabled_env_var="REGIME_ALLOCATOR_MODULE_ENABLED"),
        ModuleProcess(name="Execution Quality", module_key="execution_quality",
                      script_path="modules/execution_quality/main_execution_quality.py",
                      enabled_env_var="EXECUTION_QUALITY_MODULE_ENABLED"),
        ModuleProcess(name="Treasury", module_key="treasury",
                      script_path="modules/treasury/main_treasury.py",
                      enabled_env_var="TREASURY_MODULE_ENABLED"),
        ModuleProcess(name="Sentinel", module_key="sentinel",
                      script_path="modules/sentinel/main_sentinel.py",
                      enabled_env_var="SENTINEL_MODULE_ENABLED"),
        ModuleProcess(name="Market Data Warehouse", module_key="market_data_warehouse",
                      script_path="modules/market_data_warehouse/main_market_data_warehouse.py",
                      enabled_env_var="MARKET_DATA_WAREHOUSE_MODULE_ENABLED"),
        ModuleProcess(name="Catalyst Calendar", module_key="catalyst_calendar",
                      script_path="modules/catalyst_calendar/main_catalyst_calendar.py",
                      enabled_env_var="CATALYST_CALENDAR_MODULE_ENABLED"),
        ModuleProcess(name="Options Vol", module_key="options_vol",
                      script_path="modules/options_vol/main_options_vol.py",
                      enabled_env_var="OPTIONS_VOL_MODULE_ENABLED"),
        ModuleProcess(name="Yield Treasury", module_key="yield_treasury",
                      script_path="modules/yield_treasury/main_yield_treasury.py",
                      enabled_env_var="YIELD_TREASURY_MODULE_ENABLED"),
        ModuleProcess(name="Execution Gateway", module_key="execution_gateway",
                      script_path="modules/execution_gateway/main_execution_gateway.py",
                      enabled_env_var="EXECUTION_GATEWAY_MODULE_ENABLED"),
        ModuleProcess(name="CLMM LP", module_key="clmm_lp",
                      script_path="modules/clmm_lp/main_clmm_lp.py",
                      enabled_env_var="CLMM_LP_MODULE_ENABLED"),
        ModuleProcess(name="Param Tuner", module_key="param_tuner",
                      script_path="modules/param_tuner/main_param_tuner.py",
                      enabled_env_var="PARAM_TUNER_MODULE_ENABLED"),
        ModuleProcess(name="Intent Solver", module_key="intent_solver",
                      script_path="modules/intent_solver/main_intent_solver.py",
                      enabled_env_var="INTENT_SOLVER_MODULE_ENABLED"),
        ModuleProcess(name="Basis Desk", module_key="basis_desk",
                      script_path="modules/basis_desk/main_basis_desk.py",
                      enabled_env_var="BASIS_DESK_MODULE_ENABLED"),
        ModuleProcess(name="Stat Arb", module_key="stat_arb",
                      script_path="modules/stat_arb/main_stat_arb.py",
                      enabled_env_var="STAT_ARB_MODULE_ENABLED"),
        ModuleProcess(name="Trend Desk", module_key="trend_desk",
                      script_path="modules/trend_desk/main_trend_desk.py",
                      enabled_env_var="TREND_DESK_MODULE_ENABLED"),
        ModuleProcess(name="Smart Money", module_key="smart_money",
                      script_path="modules/smart_money/main_smart_money.py",
                      enabled_env_var="SMART_MONEY_MODULE_ENABLED"),
        ModuleProcess(name="Portfolio Allocator", module_key="portfolio_allocator",
                      script_path="modules/portfolio_allocator/main_portfolio_allocator.py",
                      enabled_env_var="PORTFOLIO_ALLOCATOR_MODULE_ENABLED"),
        ModuleProcess(name="Financial Advisor", module_key="advisor",
                      script_path="modules/advisor/main_advisor.py",
                      enabled_env_var="ADVISOR_MODULE_ENABLED"),
    ]
    return {m.module_key: m for m in specs}


class TradingBotOrchestrator:
    """Supervises every enabled module until SIGINT or SIGTERM."""

    def __init__(self):
        self.modules = build_modules()
        self.shutdown_event = asyncio.Event()

    async def _sleep(self, seconds: float) -> None:
        """Sleep that ends early on shutdown."""
        try:
            await asyncio.wait_for(self.shutdown_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass

    def _take_restart_flag(self, module: ModuleProcess) -> bool:
        if not module.restart_flag.exists():
            return False
        try:
            module.restart_flag.unlink()
        except OSError as e:
            # Acting on a flag we cannot clear would restart forever.
            logger.error("Cannot clear %s, ignoring it: %s", module.restart_flag, e)
            return False
        logger.info("🔁 Restart flag found for %s", module.module_key)
        return True

    async def _supervise(self, module: ModuleProcess) -> None:
        module.start()
        while not self.shutdown_event.is_set():
            await self._sleep(TICK_SECONDS)
            if self.shutdown_event.is_set():
                return
            try:
                await self._supervise_once(module)
            except Exception:
                logger.exception("Supervisor error for %s", module.name)

    async def _supervise_once(self, module: ModuleProcess) -> None:
        if self._take_restart_flag(module):
            module.consecutive_failures = 0
            await module.stop()
        elif module.is_hung():
            logger.error("❌ %s event loop has not responded for %.0fs, restarting it",
                         module.name, module.heartbeat_age())
            await module.stop(grace=5)  # a blocked loop cannot run its cleanup
        elif module.is_running():
            return
        else:
            if module.process is not None:
                why = describe_exit(module.process.returncode)
                logger.warning("⚠️  %s is not running: %s", module.name, why)
            delay = module.next_backoff()
            logger.info("%s will be started again in %.0fs", module.name, delay)
            wake_at = time.monotonic() + delay
            while time.monotonic() < wake_at and not self.shutdown_event.is_set():
                if self._take_restart_flag(module):
                    module.consecutive_failures = 0
                    break
                await self._sleep(min(TICK_SECONDS, max(0.05, wake_at - time.monotonic())))
        if self.shutdown_event.is_set():
            return
        module.restart_count += 1
        logger.info("♻️  Restarting %s [%s]", module.name, module.module_key)
        module.start()

    def _report_status(self) -> None:
        logger.info("=" * 80)
        logger.info("📊 MODULE STATUS REPORT")
        total_mb = 0.0
        for module in self.modules.values():
            if not module.is_enabled():
                continue
            if not module.is_running():
                logger.info("  %-22s - STOPPED (restarts: %d)", module.name, module.restart_count)
                continue
            try:
                cpu, mem = module.resource_usage()
            except psutil.Error:
                continue
            total_mb += mem
            age = module.heartbeat_age()
            logger.info("  %-22s - RUNNING (PID: %d, CPU: %.1f%%, MEM: %.0fMB, Restarts: %d, Loop: %s)",
                        module.name, module.process.pid, cpu, mem, module.restart_count,
                        "no heartbeat" if age is None else f"{age:.0f}s ago")
        disk = shutil.disk_usage(LOG_DIR)
        logger.info("  Total module memory: %.0fMB, disk free: %.1fGB",
                    total_mb, disk.free / 1e9)
        if disk.free / disk.total < 0.05:
            logger.error("❌ Less than 5%% of the disk is free; the database and logs will soon fail")
        logger.info("=" * 80)

    async def _housekeeping(self) -> None:
        """Log rotation, status report and the daily database retention run."""
        last_rotate = last_status = time.monotonic()
        # First retention run comes after the modules have settled.
        next_maintenance = time.monotonic() + 600
        while not self.shutdown_event.is_set():
            await self._sleep(5)
            now = time.monotonic()
            try:
                if now - last_rotate >= LOG_ROTATE_INTERVAL_SECONDS:
                    last_rotate = now
                    for module in self.modules.values():
                        await asyncio.to_thread(module.rotate_logs)
                if now - last_status >= STATUS_INTERVAL_SECONDS:
                    last_status = now
                    self._report_status()
                if now >= next_maintenance:
                    next_maintenance = now + MAINTENANCE_INTERVAL_SECONDS
                    from core.db_maintenance import run_retention_from_env
                    await run_retention_from_env()
            except Exception:
                logger.exception("Housekeeping error")

    async def run(self) -> int:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self._request_shutdown, sig)

        enabled = [m for m in self.modules.values() if m.is_enabled()]
        disabled = [m.name for m in self.modules.values() if not m.is_enabled()]
        logger.info("🚀 Orchestrator starting %d module(s); disabled: %s",
                    len(enabled), ", ".join(disabled) or "none")
        if not enabled:
            logger.error("❌ No module is enabled; set <MODULE>_MODULE_ENABLED=true in .env")
            return 1

        # Unset means enabled for the dashboard but disabled for the DEX module,
        # which would then open its own dashboard on the same port.
        os.environ['DASHBOARD_MODULE_ENABLED'] = str(self.modules['dashboard'].is_enabled()).lower()

        tasks = [asyncio.create_task(self._housekeeping())]
        for module in enabled:
            if self.shutdown_event.is_set():
                break
            tasks.append(asyncio.create_task(self._supervise(module)))
            await self._sleep(STARTUP_STAGGER_SECONDS)

        await self.shutdown_event.wait()
        await self.shutdown(tasks)
        return 0

    def _request_shutdown(self, sig: signal.Signals) -> None:
        logger.warning("Received %s, shutting down", signal.Signals(sig).name)
        self.shutdown_event.set()

    async def shutdown(self, tasks: List[asyncio.Task] = ()) -> None:
        logger.info("🛑 Stopping all modules")
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(m.stop() for m in self.modules.values()),
                             return_exceptions=True)
        logger.info("✅ All modules stopped")


async def main() -> int:
    return await TradingBotOrchestrator().run()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
