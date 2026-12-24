"""Data types shared by the Solana trading engine."""
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, Optional
from uuid import UUID

logger = logging.getLogger("SolanaTradingEngine")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(dt: Optional[datetime]) -> Optional[datetime]:
    """UTC-aware copy; naive values are taken as UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, datetime):
        return as_utc(obj).isoformat()
    if isinstance(obj, (Decimal, UUID)):
        return str(obj)
    if isinstance(obj, Enum):
        return json_safe(obj.value)
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in obj]
    return str(obj)


class Strategy(Enum):
    JUPITER = "jupiter"
    PUMPFUN = "pumpfun"


@dataclass
class Position:
    """An open long. `value_sol` and `fees_paid` cover only what is still held."""
    position_id: str
    token_mint: str
    token_symbol: str
    strategy: Strategy
    entry_price: float           # effective USD per token, from the fill
    current_price: float
    amount_raw: int              # token units still held
    decimals: int
    value_sol: float             # SOL swapped in for the remaining tokens
    fees_paid: float = 0.0       # entry fees (SOL) attributed to the remaining tokens
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    unrealized_pnl_pct: float = 0.0
    opened_at: datetime = field(default_factory=utcnow)
    is_simulated: bool = True
    tx_signature: Optional[str] = None
    metadata: Dict = field(default_factory=dict)

    @property
    def amount(self) -> float:
        return self.amount_raw / 10 ** self.decimals

    @property
    def unrealized_pnl(self) -> float:
        return self.value_sol * self.unrealized_pnl_pct / 100

    @property
    def age_s(self) -> float:
        return (utcnow() - as_utc(self.opened_at)).total_seconds()


@dataclass
class RiskMetrics:
    daily_pnl_sol: float = 0.0
    daily_pnl_usd: float = 0.0
    daily_trades: int = 0
    daily_loss_limit_sol: float = 5.0
    current_exposure_sol: float = 0.0
    consecutive_losses: int = 0
    last_reset: datetime = field(default_factory=utcnow)

    loss_block_start: Optional[datetime] = None
    loss_block_count: int = 0
    max_consecutive_losses: int = 8
    block_duration_hours: float = 2.0
    max_block_hours: float = 6.0

    @property
    def can_trade(self) -> bool:
        if self.daily_pnl_sol <= -self.daily_loss_limit_sol:
            return False
        if self.consecutive_losses >= self.max_consecutive_losses:
            return self.loss_block_start is not None and self.get_block_remaining_seconds() == 0
        return True

    def _block_duration(self) -> timedelta:
        """2h, then 4h, then 6h for repeated blocks."""
        hours = self.block_duration_hours * max(1, self.loss_block_count)
        return timedelta(hours=min(hours, self.max_block_hours))

    def get_block_remaining_seconds(self) -> Optional[int]:
        """Seconds until the loss block ends; None when there is no block."""
        if self.consecutive_losses < self.max_consecutive_losses or self.loss_block_start is None:
            return None
        remaining = self._block_duration() - (utcnow() - self.loss_block_start)
        return max(0, int(remaining.total_seconds()))

    def record_result(self, pnl_sol: float) -> None:
        """Count one fully closed position."""
        if pnl_sol > 0:
            self.consecutive_losses = 0
            self.loss_block_start = None
            return
        self.consecutive_losses += 1
        if self.consecutive_losses >= self.max_consecutive_losses and self.loss_block_start is None:
            self.loss_block_start = utcnow()
            self.loss_block_count += 1
            logger.warning(
                "Entries blocked for %.0fh after %d losses in a row",
                self._block_duration().total_seconds() / 3600, self.consecutive_losses)

    def restore_streak(self, losses: int, last_loss_at: Optional[datetime]) -> None:
        """After a restart: a block that already ran out is not started again."""
        self.consecutive_losses = losses
        if losses >= self.max_consecutive_losses and last_loss_at:
            self.loss_block_start, self.loss_block_count = last_loss_at, 1
            self.check_and_reset_loss_block()

    def check_and_reset_loss_block(self) -> bool:
        if self.loss_block_start is None or utcnow() - self.loss_block_start < self._block_duration():
            return False
        self.clear_loss_block()
        return True

    def clear_loss_block(self) -> None:
        self.consecutive_losses = 0
        self.loss_block_start = None

    def reset_day(self) -> None:
        self.daily_pnl_sol = self.daily_pnl_usd = 0.0
        self.daily_trades = 0
        self.last_reset = utcnow()

    @property
    def risk_level(self) -> str:
        ratio = max(0.0, -self.daily_pnl_sol) / self.daily_loss_limit_sol if self.daily_loss_limit_sol > 0 else 0
        return "HIGH" if ratio >= 0.8 else "MEDIUM" if ratio >= 0.5 else "LOW"
