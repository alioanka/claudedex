"""Centralized DRY_RUN / kill-switch / pause gating.

Every module's send/order/sign/transfer path calls should_skip_live(...) before
a live write. It returns True iff the call must not reach an exchange or chain.

Flag files are written relative to the working directory, which main.py shares
with every module. They are read from there and from <repo>/logs, so that a
module or script started from another directory still sees a stop flag.
"""

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import List, Optional

_GLOBAL_KILL_SWITCH = False

_logger = logging.getLogger("core.dry_run")

_POLLER_TASK: Optional["asyncio.Task"] = None
_POLLER_PATH: Optional[Path] = None  # Track current path for idempotency check

_TRUTHY = {"true", "1", "yes", "on"}
_FALSY = {"false", "0", "no", "off"}

_PAUSE_FLAG_DIR = Path("logs")
_REPO_LOGS = Path(__file__).resolve().parent.parent / "logs"
KILLSWITCH_FLAG = ".killswitch"
_MODULE_KEY = re.compile(r"[A-Za-z0-9_-]+")


def flag_paths(name: str) -> List[Path]:
    """Where flag file `name` may be; the first entry is where it is written."""
    return [_PAUSE_FLAG_DIR / name, _REPO_LOGS / name]


def flag_set(name: str) -> bool:
    """True if the flag exists, or if that cannot be determined."""
    try:
        return any(path.exists() for path in flag_paths(name))
    except OSError as e:
        _logger.error("cannot read flag %s, treating it as set: %s", name, e)
        return True


def is_module_paused(module: str) -> bool:
    """True iff logs/.pause_<module> exists. Not cached: one or two stat() calls."""
    return bool(module) and flag_set(f".pause_{module}")


def set_module_pause(module: str, paused: bool) -> bool:
    """Write or delete logs/.pause_<module>. Returns True on success."""
    if not module or not _MODULE_KEY.fullmatch(module):
        return False
    paths = flag_paths(f".pause_{module}")
    try:
        if paused:
            paths[0].parent.mkdir(parents=True, exist_ok=True)
            paths[0].write_text("")
        else:
            for path in paths:
                path.unlink(missing_ok=True)
        return True
    except OSError as e:
        _logger.error("set_module_pause(%s, %s) failed: %s", module, paused, e)
        return False


def set_global_kill_switch(value: bool) -> None:
    global _GLOBAL_KILL_SWITCH
    _GLOBAL_KILL_SWITCH = bool(value)


def _trip(path: Path) -> None:
    set_global_kill_switch(True)
    try:
        payload = path.read_text(errors="replace")[:512]
    except OSError:
        payload = "<unreadable>"
    _logger.critical("KILL SWITCH TRIPPED via flag file %s: %s", path, payload)


def is_global_kill_switch() -> bool:
    """True once the kill switch was set in this process or its flag file seen.

    The file is checked here and not only by the poller, so an order can never
    go out in the gap before the next poll, or in a process without a poller.
    """
    if not _GLOBAL_KILL_SWITCH and flag_set(KILLSWITCH_FLAG):
        _trip(flag_paths(KILLSWITCH_FLAG)[0])
    return _GLOBAL_KILL_SWITCH


def resolve_dry_run_env(env_var: str = "DRY_RUN", default: bool = True) -> bool:
    """Parse env. Default True (safe). Accepts true/1/yes/on / false/0/no/off.
    Default=True ensures a missing/typo env var does NOT flip the bot live."""
    return _parse_bool_value(os.environ.get(env_var), default)


def _parse_bool_value(raw: Optional[str], default: bool) -> bool:
    """Lower-cased parser used by both env and DB reads."""
    if raw is None:
        return default
    value = str(raw).strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    return default


def resolve_module_dry_run(
    module: str,
    *,
    db_row_value: Optional[str] = None,
    default: bool = True,
) -> bool:
    """True iff the module must paper trade.

    LIVE needs both sides to agree: the environment (<MODULE>_DRY_RUN, else
    DRY_RUN, else `default`) and, when there is one, the database row
    <module>_config.dry_run. Either can force paper; neither can turn on real
    trading alone. An unparseable row counts as paper.

    The caller passes the row because reading it is async; see
    load_module_dry_run(). The kill switch and pause are not consulted here,
    that is should_skip_live().
    """
    name = f"{(module or '').upper().replace('-', '_')}_DRY_RUN"
    raw = os.environ.get(name) if module else None
    if raw is None:
        raw = os.environ.get("DRY_RUN")
    if _parse_bool_value(raw, default=default):
        return True
    return db_row_value is not None and _parse_bool_value(db_row_value, default=True)


# Modules whose settings are not stored under '<module>_config'.
_CONFIG_TYPES = {"copy_trading": "copytrading_config"}


async def load_module_dry_run(db_pool, module: str, *, forced: bool = False) -> bool:
    """resolve_module_dry_run() with the module's database row, for start-up.

    `forced` (a --dry-run flag) and an unreadable database both mean paper.
    The answer is mirrored into DRY_RUN, which the engines read.
    """
    dry_run = forced or resolve_module_dry_run(module)
    if not dry_run:
        config_type = _CONFIG_TYPES.get(module, f"{module}_config")
        try:
            row = await db_pool.fetchrow(
                "SELECT value FROM config_settings WHERE config_type = $1 AND key = 'dry_run'",
                config_type)
            dry_run = row is not None and resolve_module_dry_run(
                module, db_row_value=str(row["value"]))
            if dry_run:
                _logger.warning("%s: .env asks for LIVE but the %s.dry_run setting does not: "
                                "paper trading", module, config_type)
        except Exception as e:
            dry_run = True
            _logger.critical("%s: %s.dry_run is unreadable (%s): paper trading until a restart",
                             module, config_type, type(e).__name__)
    os.environ["DRY_RUN"] = "true" if dry_run else "false"
    return dry_run


def should_skip_live(
    module_dry_run: bool,
    *,
    module: str = "",
    account: Optional[str] = None,
) -> bool:
    """True if this call must NOT hit live exchanges/chains: kill switch on,
    module paused, or module_dry_run set."""
    return bool(module_dry_run) or is_global_kill_switch() or is_module_paused(module)


async def _killswitch_poll_loop(path: Path, interval: float) -> None:
    """Trip the switch when `path` appears. Only a process restart clears it."""
    while True:
        await asyncio.sleep(interval)
        _check_killswitch_file(path)


def _check_killswitch_file(path: Path) -> None:
    try:
        if not _GLOBAL_KILL_SWITCH and path.exists():
            _trip(path)
    except OSError as e:
        _logger.error("killswitch poll error: %s", e)


def start_killswitch_poller(
    path: "str | Path" = "logs/.killswitch",
    interval: float = 1.0,
) -> "asyncio.Task":
    """Start (or return the already-running) flag-file poller.

    Idempotent: subsequent calls with the same path return the existing task.
    Calling with a different path while a poller is already running is a
    programmer error — the existing task is returned and a warning logged.

    The file is checked once before returning, so a process started while the
    switch is set never gets to trade. Must be called from a running event loop.
    """
    global _POLLER_TASK, _POLLER_PATH
    target = Path(path)
    if _POLLER_TASK is not None and not _POLLER_TASK.done():
        if _POLLER_PATH != target:
            _logger.warning(
                "start_killswitch_poller(%s) called but poller already running "
                "on %s; ignoring new path", target, _POLLER_PATH
            )
        return _POLLER_TASK
    _POLLER_PATH = target
    _check_killswitch_file(target)
    _POLLER_TASK = asyncio.create_task(
        _killswitch_poll_loop(target, interval),
        name="killswitch-poller",
    )
    _logger.info("killswitch poller started: path=%s interval=%ss", target, interval)
    return _POLLER_TASK


def stop_killswitch_poller() -> None:
    """Cancel the poller. Mainly for tests / clean shutdown."""
    global _POLLER_TASK, _POLLER_PATH
    if _POLLER_TASK is not None and not _POLLER_TASK.done():
        _POLLER_TASK.cancel()
    _POLLER_TASK = None
    _POLLER_PATH = None
