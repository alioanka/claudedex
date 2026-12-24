"""Exit slippage, exit retry pacing and the entry circuit breaker."""
import logging
import time
from dataclasses import dataclass
from typing import Dict, Optional

logger = logging.getLogger("SolanaTradingEngine")


@dataclass
class SafetyConfig:
    default_slippage_bps: int = 100
    pumpfun_slippage_bps: int = 800
    pumpfun_close_slippage_bps: int = 1200
    max_emergency_slippage_bps: int = 3500
    retry_slippage_increment_bps: int = 400
    stuck_after_failures: int = 7
    stuck_retry_s: float = 600.0
    circuit_breaker_failures: int = 5
    circuit_breaker_cooldown_s: float = 300.0


@dataclass
class ExitRetry:
    """A full exit that was decided but has not succeeded yet."""
    reason: str
    failures: int = 0
    next_at: float = 0.0
    first_no_route_at: Optional[float] = None
    no_route: int = 0
    zero_balance_reads: int = 0


class SafetyEngine:
    def __init__(self, config: Optional[SafetyConfig] = None):
        self.config = config or SafetyConfig()
        self.exits: Dict[str, ExitRetry] = {}
        self._failures_in_a_row = 0
        self._breaker_until = 0.0

    def slippage_bps(self, strategy: str, *, is_close: bool = False, failures: int = 0,
                     emergency: bool = False) -> int:
        pumpfun = strategy == "pumpfun"
        cfg = self.config
        if not is_close:
            return cfg.pumpfun_slippage_bps if pumpfun else cfg.default_slippage_bps
        base = cfg.pumpfun_close_slippage_bps if pumpfun else cfg.default_slippage_bps * 2
        if emergency:
            base = int(base * 1.5)
        return min(base + failures * cfg.retry_slippage_increment_bps, cfg.max_emergency_slippage_bps)

    def breaker_remaining_s(self) -> float:
        """Seconds for which new entries stay blocked after repeated failed exits."""
        return max(0.0, self._breaker_until - time.monotonic())

    def exit_failed(self, mint: str, symbol: str, reason: str, error: str) -> ExitRetry:
        """Schedule the next attempt: 2s, 4s, ... 60s, then every `stuck_retry_s`."""
        state = self.exits.setdefault(mint, ExitRetry(reason))
        state.failures += 1
        stuck = state.failures >= self.config.stuck_after_failures
        delay = self.config.stuck_retry_s if stuck else min(60.0, 2.0 ** state.failures)
        state.next_at = time.monotonic() + delay
        logger.log(
            logging.ERROR if stuck else logging.WARNING,
            "Exit of %s failed (%d): %s; next attempt in %.0fs%s", symbol, state.failures, error, delay,
            " - check this token by hand" if stuck else "")
        self._failures_in_a_row += 1
        if self._failures_in_a_row >= self.config.circuit_breaker_failures and not self.breaker_remaining_s():
            self._breaker_until = time.monotonic() + self.config.circuit_breaker_cooldown_s
            logger.error("%d failed exits in a row: no new entries for %.0fs",
                         self._failures_in_a_row, self.config.circuit_breaker_cooldown_s)
        return state

    def exit_done(self, mint: str) -> None:
        self.exits.pop(mint, None)
        self._failures_in_a_row = 0
