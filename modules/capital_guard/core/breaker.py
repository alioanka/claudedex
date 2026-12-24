"""Loss breaker rules: pure functions over the live book, no I/O."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

from modules.capital_guard.core.sources import LiveBook

WINDOW = timedelta(days=7)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass
class Anchors:
    """What the counters start from. Persisted, so a restart changes nothing.

    day_open_loss: open loss carried into the day; it was counted when it arose.
    cleared_at / cleared_open_loss: the operator accepted the losses up to here.
    streak_from: end of the last freeze. No live trade can close as a winner
    while entries are frozen, so an old streak would otherwise freeze forever.
    """
    day: str = ""
    day_open_loss: float = 0.0
    cleared_at: Optional[datetime] = None
    cleared_open_loss: float = 0.0
    streak_from: Optional[datetime] = None

    def roll(self, now: datetime, open_loss: float) -> None:
        """Start a new UTC day. On the very first run the open loss is of
        unknown age and counts in full."""
        today = now.strftime("%Y-%m-%d")
        if self.day != today:
            self.day_open_loss = open_loss if self.day else 0.0
            self.day = today

    def clear(self, now: datetime, open_loss: float) -> None:
        self.cleared_at = self.streak_from = now
        self.cleared_open_loss = self.day_open_loss = open_loss

    def to_json(self) -> Dict:
        return {k: v.isoformat() if isinstance(v, datetime) else v
                for k, v in asdict(self).items()}

    @classmethod
    def from_json(cls, data: Dict) -> "Anchors":
        out = cls()
        for key in asdict(out):
            value = data.get(key)
            if value is not None and key in ("cleared_at", "streak_from"):
                value = datetime.fromisoformat(value)
            if value is not None:
                setattr(out, key, value)
        return out


@dataclass(frozen=True)
class Limits:
    daily_usd: Optional[float]
    drawdown_usd: Optional[float]
    streak: Optional[int]

    @classmethod
    def from_config(cls, cfg: Dict[str, float]) -> "Limits":
        """The tighter of the USD and the percentage limit; 0 switches one off."""
        def tightest(prefix: str) -> Optional[float]:
            share = cfg[f"{prefix}_limit_pct"] / 100 * cfg["capital_base_usd"]
            options = [v for v in (cfg[f"{prefix}_limit_usd"], share) if v > 0]
            return min(options) if options else None
        return cls(tightest("daily_loss"), tightest("drawdown_7d"),
                   int(cfg["max_consecutive_losses"]) or None)


@dataclass
class Readings:
    daily_loss_usd: float
    drawdown_7d_usd: float
    consecutive_losses: int


def measure(book: LiveBook, anchors: Anchors, now: datetime) -> Readings:
    """Losses are positive numbers."""
    cleared = anchors.cleared_at or _EPOCH
    day_start = max(now.replace(hour=0, minute=0, second=0, microsecond=0), cleared)
    today = sum(t.pnl for t in book.trades if t.closed_at >= day_start)
    # Closing a position that was already down moves its loss from open to
    # realised, so the change in open loss keeps it from counting twice.
    daily = book.open_loss - anchors.day_open_loss - today

    week_start = max(now - WINDOW, cleared)
    accepted = anchors.cleared_open_loss if cleared > now - WINDOW else 0.0
    equity = peak = 0.0
    for t in book.trades:
        if t.closed_at >= week_start:
            equity += t.pnl
            peak = max(peak, equity)
    drawdown = peak - (equity - (book.open_loss - accepted))

    streak = 0
    since = max(anchors.streak_from or _EPOCH, cleared)
    for t in reversed([t for t in book.trades if t.result]):
        if t.closed_at < since or t.pnl >= 0:
            break
        streak += 1
    return Readings(round(max(0.0, daily), 2), round(max(0.0, drawdown), 2), streak)


def trips(r: Readings, limits: Limits) -> List[str]:
    out = []
    if limits.daily_usd is not None and r.daily_loss_usd >= limits.daily_usd:
        out.append(f"daily loss ${r.daily_loss_usd:.2f} reached the ${limits.daily_usd:.2f} limit")
    if limits.drawdown_usd is not None and r.drawdown_7d_usd >= limits.drawdown_usd:
        out.append(f"7-day drawdown ${r.drawdown_7d_usd:.2f} reached the "
                   f"${limits.drawdown_usd:.2f} limit")
    if limits.streak is not None and r.consecutive_losses >= limits.streak:
        out.append(f"{r.consecutive_losses} losing trades in a row (limit {limits.streak})")
    return out
