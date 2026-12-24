"""Exit rules. Pure functions of a position, its last price and the config."""
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from modules.solana_trading.core.models import Position, Strategy

# (peak gain that arms the tier, fraction of the remaining position to sell)
PUMPFUN_PARTIALS = (
    ("tier05", 20.0, 0.30),
    ("tier1", 40.0, 0.25),
    ("tier2", 80.0, 0.25),
    ("tier3", 150.0, None),   # None: pumpfun_partial_exit_pct
    ("tier4", 400.0, None),
    ("tier5", 1000.0, 1.0),
)


@dataclass
class ExitSignal:
    reason: str
    fraction: float = 1.0
    flag: Optional[str] = None      # metadata flag to set once a partial sale is done

    @property
    def emergency(self) -> bool:
        return self.reason.startswith("emergency") or self.reason == "manual_close"


def exit_signal(position: Position, get: Callable, price: Optional[float]) -> Optional[ExitSignal]:
    """`get(key, default)` reads config. `price` is None while no price is trusted;
    time-based exits still apply then."""
    timed = _time_exit(position, get)
    if timed:
        return ExitSignal(timed)
    if not price or position.entry_price <= 0:
        return None
    if position.strategy is Strategy.PUMPFUN and get("pumpfun_trailing_enabled", True):
        return _pumpfun_trailing(position, get, price)

    prefix = "pumpfun" if position.strategy is Strategy.PUMPFUN else "jupiter"
    pnl = position.unrealized_pnl_pct
    take_profit = abs(float(get(f"{prefix}_take_profit", 10.0)))
    if prefix == "jupiter" and get("jupiter_partial_take_enabled", False):
        signal = _partial_then_trail(position, get, price, take_profit)
        if signal:
            return signal
        if position.metadata.get("jup_partial_done") and get("jupiter_trail_after_partial_enabled", False):
            take_profit = float("inf")
    if pnl <= -abs(float(get(f"{prefix}_stop_loss", 5.0))):
        return ExitSignal("stop_loss")
    if pnl >= take_profit:
        return ExitSignal("take_profit")
    return None


def _time_exit(position: Position, get: Callable) -> Optional[str]:
    age = position.age_s
    if position.strategy is Strategy.JUPITER:
        limit = float(get("jupiter_auto_exit", 0) or 0)
        return "jupiter_time_exit" if 0 < limit <= age else None
    auto_sell = float(get("pumpfun_auto_sell", 0) or 0)
    if not get("pumpfun_trailing_enabled", True) and 0 < auto_sell <= age:
        return "auto_sell_timeout"
    return "max_hold_time" if age >= float(get("pumpfun_max_hold_seconds", 7200)) else None


def _partial_then_trail(position: Position, get: Callable, price: float, take_profit: float) -> Optional[ExitSignal]:
    meta = position.metadata
    if not meta.get("jup_partial_done"):
        if position.unrealized_pnl_pct >= take_profit:
            fraction = min(1.0, max(0.01, float(get("jupiter_partial_take_pct", 50.0)) / 100))
            return ExitSignal("jupiter_partial_take", fraction, "jup_partial_done")
        return None
    meta["peak_price"] = peak = max(meta.get("peak_price", price), price)
    if get("jupiter_trail_after_partial_enabled", False):
        if price <= peak * (1 - float(get("jupiter_trail_after_partial_pct", 3.0)) / 100):
            return ExitSignal("jupiter_trail_stop")
    return None


def _pumpfun_trailing(position: Position, get: Callable, price: float) -> Optional[ExitSignal]:
    entry, now = position.entry_price, time.time()
    trail: Dict = position.metadata.setdefault("trailing", {})
    last_price = trail.get("last_price") or price
    peak = trail["peak_price"] = max(trail.get("peak_price", price), price)
    trail["last_price"] = price
    peak_gain = trail["peak_gain_pct"] = (peak / entry - 1) * 100

    drop = (1 - price / last_price) * 100
    if drop >= 40 or (drop >= 30 and position.age_s < 300):
        return ExitSignal("emergency_rapid_decline")
    if price <= 0.4 * peak:
        return ExitSignal("emergency_peak_decline")

    # A price that stays within 2% for the whole window is a dead token.
    ref = trail.get("stale_ref_price")
    if not ref or abs(price / ref - 1) > 0.02:
        trail["stale_ref_price"], trail["stale_since"] = price, now
    elif now - trail["stale_since"] >= float(get("pumpfun_stale_timeout", 1800)):
        return ExitSignal("stale_price_timeout")

    if peak_gain < 20:
        width = float(get("pumpfun_tier0_sl", 20.0)) + (5.0 if position.age_s < 120 else 0.0)
        stop = entry * (1 - width / 100)
    elif peak_gain < 40:
        stop = entry * 1.10
    elif peak_gain < 80:
        stop = entry * 1.20
    elif peak_gain < 150:
        stop = entry * 1.40
    elif peak_gain < 400:
        stop = peak * 0.65
    elif peak_gain < 1000:
        stop = peak * 0.75
    else:
        stop = peak * 0.80
    trail["current_sl_price"] = stop
    trail["current_sl_pct"] = (stop / entry - 1) * 100

    done = trail.setdefault("partials_done", [])
    if price <= stop:
        tier = max((i for i, t in enumerate(PUMPFUN_PARTIALS) if t[0] in done), default=0)
        return ExitSignal(f"trailing_stop_tier{tier}")
    for name, gain, fraction in PUMPFUN_PARTIALS:
        if peak_gain >= gain and name not in done:
            if fraction is None:
                fraction = min(1.0, max(0.01, float(get("pumpfun_partial_exit_pct", 20.0)) / 100))
            return ExitSignal(f"partial_exit_{name}", fraction, name)
    return None


def mark_partial_done(position: Position, signal: ExitSignal) -> None:
    """Only after the sale: a failed partial must be tried again."""
    if signal.flag == "jup_partial_done":
        position.metadata["jup_partial_done"] = True
        position.metadata["peak_price"] = position.current_price
    elif signal.flag:
        position.metadata.setdefault("trailing", {}).setdefault("partials_done", []).append(signal.flag)
