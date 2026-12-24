"""Host-wide rate limiter for the Jupiter API.

lite-api.jup.ag allows about 1 request per second per IP. Solana trading,
arbitrage and the sniper are separate processes behind one IP, so the schedule
lives in a small locked file and not in process memory.
"""
import asyncio
import fcntl
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

STATE_FILE = Path(os.getenv('JUPITER_RATE_STATE_FILE', 'logs/.jupiter_rate_limit'))


class GlobalJupiterRateLimiter:
    """Process singleton that reserves request slots shared by all processes."""

    _instance: Optional['GlobalJupiterRateLimiter'] = None

    BASE_BACKOFF = 2.0
    MAX_BACKOFF = 60.0

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._setup()
        return cls._instance

    def _setup(self) -> None:
        self.rps = 0.8  # margin under the published 1 rps
        self.min_interval = 1.0 / self.rps
        self.consecutive_429s = 0
        self._local_state = {'next_slot': 0.0, 'backoff_until': 0.0}

    def _update_state(self, change):
        """Run change(state) with the shared state locked; return its result.
        Falls back to process-local state when the file is unusable."""
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(STATE_FILE, 'a+') as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                fh.seek(0)
                try:
                    state = {**self._local_state, **json.loads(fh.read())}
                except ValueError:
                    state = dict(self._local_state)
                result = change(state)
                fh.seek(0)
                fh.truncate()
                fh.write(json.dumps(state))
                self._local_state = state
                return result
        except OSError as e:
            logger.warning("Jupiter limiter is process-local, %s is unusable: %s", STATE_FILE, e)
            return change(self._local_state)

    async def acquire(self, caller: str = "unknown", urgent: bool = False) -> None:
        """Reserve the next free slot and sleep until it comes up.

        urgent=True (exits) goes ahead of the queue of already reserved scans
        and pushes everyone behind it back by one slot."""
        def reserve(state):
            now = time.time()
            queued = max(now, state['next_slot'])
            slot = max(now if urgent else queued, state['backoff_until'])
            # A clock step must not stall everyone for longer than a backoff.
            slot = min(slot, now + 2 * self.MAX_BACKOFF)
            state['next_slot'] = max(queued, slot) + self.min_interval
            return slot - now

        wait = self._update_state(reserve)
        if wait > 5:
            logger.info("[%s] Jupiter request queued for %.1fs", caller, wait)
        if wait > 0:
            await asyncio.sleep(wait)

    def record_429(self, caller: str = "unknown") -> float:
        """Back every process off exponentially. Returns the backoff in seconds."""
        self.consecutive_429s += 1
        backoff = min(self.BASE_BACKOFF * 2 ** (self.consecutive_429s - 1), self.MAX_BACKOFF)

        def push(state):
            state['backoff_until'] = max(state['backoff_until'], time.time() + backoff)

        self._update_state(push)
        logger.warning("[%s] Jupiter rate limit #%d, backing off %.1fs",
                       caller, self.consecutive_429s, backoff)
        return backoff

    def record_success(self) -> None:
        self.consecutive_429s = 0

    def get_current_backoff(self) -> float:
        return max(0.0, self._local_state['backoff_until'] - time.time())


def get_jupiter_rate_limiter() -> GlobalJupiterRateLimiter:
    return GlobalJupiterRateLimiter()


class SharedJupiterRateLimiter:
    """Same limiter, bound to a caller name for the logs."""

    def __init__(self, caller: str = "unknown"):
        self.caller = caller
        self._global = get_jupiter_rate_limiter()

    async def acquire(self, urgent: bool = False) -> None:
        await self._global.acquire(self.caller, urgent)

    def record_429(self) -> float:
        return self._global.record_429(self.caller)

    def record_success(self) -> None:
        self._global.record_success()

    def get_current_backoff(self) -> float:
        return self._global.get_current_backoff()
