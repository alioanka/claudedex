"""May this module open a new position with real money right now?

    ok, reason = await entries_allowed("futures", live=True)

Paper entries always pass. A LIVE entry is refused when

  * the fleet is frozen: logs/.entries_frozen exists, written by the
    capital_guard loss breaker or created by hand by the operator;
  * the capital_guard has not completed a check recently, because then nobody
    is watching the losses;
  * the evidence says the module loses money (latest edge verdict NEGATIVE), or
    its edge is unproven and the operator has not accepted that with
    allow_unproven_<module>=true.

Anything unreadable refuses. Call it for entries only, never on an exit path.
Settings: config_settings, config_type 'live_gate_config'.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import asyncpg

from core.dry_run import flag_paths, flag_set

FREEZE_FLAG = ".entries_frozen"
CACHE_SECONDS = 15.0
DEFAULTS = {"max_guard_age_minutes": 15.0, "verdict_max_age_hours": 48.0}

_ALIASES = {"dex_trading": "dex", "futures_trading": "futures", "solana_trading": "solana",
            "ai_analysis": "ai", "copytrading": "copy_trading"}


@dataclass
class Snapshot:
    config: Dict[str, str]
    verdicts: Dict[str, Tuple[str, datetime]]  # module -> (verdict, computed at)
    guard_healthy_at: Optional[datetime]
    read_at: float = field(default_factory=time.monotonic)


_cache: Optional[Snapshot] = None


# ---- freeze flag ---------------------------------------------------------

def read_freeze() -> Optional[Dict[str, Any]]:
    """Content of the freeze flag, or None when entries are not frozen."""
    if not flag_set(FREEZE_FLAG):
        return None
    for path in flag_paths(FREEZE_FLAG):
        try:
            data = json.loads(path.read_text())
            return data if isinstance(data, dict) else {"reason": str(data)}
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            break
    return {"reason": "set by hand"}  # e.g. an empty file made with touch


def write_freeze(info: Dict[str, Any]) -> None:
    """Freeze LIVE entries. Atomic: a reader never sees half a file."""
    path = flag_paths(FREEZE_FLAG)[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=FREEZE_FLAG)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(info, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def clear_freeze() -> None:
    for path in flag_paths(FREEZE_FLAG):
        path.unlink(missing_ok=True)


# ---- decision ------------------------------------------------------------

def module_key(module: str = "") -> str:
    """Canonical module name; taken from the running script when not given."""
    name = (module or "").strip().lower()
    if name in ("", "unknown"):
        script = Path(sys.argv[0]).resolve()
        name = script.parent.name if script.name.startswith("main_") else ""
    return _ALIASES.get(name, name)


def _truthy(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    text = value.strip().lower()
    if default:  # only an explicit "no" switches a protection off
        return text not in ("false", "0", "no", "off")
    return text in ("true", "1", "yes", "on")


def _number(config: Dict[str, str], key: str) -> float:
    try:
        value = float(config[key])
        return value if value >= 0 else DEFAULTS[key]  # NaN fails this too
    except (KeyError, TypeError, ValueError):
        return DEFAULTS[key]


def decide(module: str, snap: Snapshot, now: datetime) -> Tuple[bool, str]:
    """The rules, without the freeze flag and without I/O."""
    max_age = timedelta(minutes=_number(snap.config, "max_guard_age_minutes"))
    if max_age and (snap.guard_healthy_at is None or now - snap.guard_healthy_at > max_age):
        last = (snap.guard_healthy_at.isoformat(timespec="minutes")
                if snap.guard_healthy_at else "never")
        return False, f"capital_guard is not watching losses (last good check: {last})"
    if not _truthy(snap.config.get("require_edge_evidence"), True):
        return True, "edge evidence not required"
    verdict, computed_at = snap.verdicts.get(module, ("", None))
    if verdict == "NEGATIVE":
        return False, f"evidence says {module} loses money after costs"
    fresh = computed_at is not None and now - computed_at <= timedelta(
        hours=_number(snap.config, "verdict_max_age_hours"))
    if verdict == "PROVEN" and fresh:
        return True, "edge proven"
    if _truthy(snap.config.get(f"allow_unproven_{module}"), False):
        return True, "unproven edge accepted by the operator"
    state = "missing" if not verdict else "out of date" if not fresh else "inconclusive"
    return False, (f"edge evidence for {module or 'an unknown module'} is {state}; set live_gate_config."
                   f"allow_unproven_{module}=true to trade without proof")


async def _read_snapshot() -> Snapshot:
    from core.db_maintenance import db_connect_kwargs
    conn = await asyncpg.connect(**db_connect_kwargs(), timeout=5, command_timeout=5)
    try:
        config = {r["key"]: r["value"] for r in await conn.fetch(
            "SELECT key, value FROM config_settings WHERE config_type = 'live_gate_config'")}
        verdicts = {r["module"]: (r["verdict"], r["computed_at"]) for r in await conn.fetch(
            "SELECT DISTINCT ON (module) module, verdict, computed_at FROM edge_verdicts "
            "ORDER BY module, computed_at DESC")}
        healthy_at = await conn.fetchval("SELECT healthy_at FROM capital_guard_state WHERE id = 1")
        return Snapshot(config, verdicts, healthy_at)
    finally:
        await conn.close()


async def entries_allowed(module: str, live: bool) -> Tuple[bool, str]:
    """(allowed, reason) for opening a position. Never raises."""
    global _cache
    if not live:
        return True, "paper entry"
    freeze = read_freeze()
    if freeze is not None:
        return False, f"entries are frozen: {freeze.get('reason') or 'no reason given'}"
    try:
        if _cache is None or time.monotonic() - _cache.read_at > CACHE_SECONDS:
            _cache = await _read_snapshot()
    except Exception as e:
        return False, f"live gate cannot read its data ({type(e).__name__})"
    return decide(module_key(module), _cache, datetime.now(timezone.utc))
