"""Event-loop heartbeat, written by every module and read by main.py.

A module whose event loop is blocked still has a live pid, so pid checks cannot
see it. The orchestrator passes a file path in CLAUDEDEX_HEARTBEAT_FILE; the
module touches it from its own loop, and main.py restarts the module when the
file goes stale. Outside the orchestrator the variable is unset and this is a
no-op.
"""
import asyncio
import os
from pathlib import Path
from typing import Optional

ENV_VAR = "CLAUDEDEX_HEARTBEAT_FILE"
INTERVAL_SECONDS = 15.0

_task: Optional[asyncio.Task] = None


async def _beat(path: Path) -> None:
    while True:
        try:
            path.touch()
        except OSError:
            pass  # read-only or full disk: main.py then sees no heartbeat
        await asyncio.sleep(INTERVAL_SECONDS)


def start_heartbeat() -> Optional[asyncio.Task]:
    """Start the heartbeat on the running loop. Idempotent per process."""
    global _task
    target = os.environ.get(ENV_VAR)
    if not target:
        return None
    if _task is None or _task.done():
        _task = asyncio.get_running_loop().create_task(
            _beat(Path(target)), name="orchestrator-heartbeat"
        )
    return _task
