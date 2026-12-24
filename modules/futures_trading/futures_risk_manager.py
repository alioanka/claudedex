"""Entry gates for futures: caps, funding, per-symbol cool-off and size tiers.

Nothing here can block an exit.
"""
import logging
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Deque, Dict, List, Optional


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _number_map(raw, cast, minimum) -> Dict[str, float]:
    """{'btc/usdt': '3'} -> {'BTCUSDT': 3}; unusable rows are dropped."""
    out = {}
    for symbol, value in (raw.items() if isinstance(raw, dict) else ()):
        try:
            value = cast(value)
        except (TypeError, ValueError):
            continue
        if symbol and value >= minimum:
            out[FuturesRiskManager._normalize_symbol(symbol)] = value
    return out


class FuturesRiskManager:
    def __init__(self, config: Dict):
        self.logger = logging.getLogger("FuturesRiskManager")
        self.consecutive_losses = 0
        self.total_realized_pnl = 0.0
        self.per_symbol_consec_losses: Dict[str, int] = {}
        self.per_symbol_cooloff_until: Dict[str, datetime] = {}
        self._rolling_pnl: Dict[str, Deque[float]] = {}
        self._rolling_benched_until: Dict[str, datetime] = {}
        self._probation_trades_left: Dict[str, int] = {}
        self.apply_config(config)

    def apply_config(self, config: Dict) -> None:
        """Set the limits. Loss streaks and benches are kept, so it is safe while running."""
        self.config = config
        self.max_leverage = config.get('max_leverage', 3)
        self.max_positions = config.get('max_positions', 3)
        self.max_total_exposure = config.get('max_total_exposure', 500.0)
        self.liquidation_buffer = config.get('liquidation_buffer', 0.20)
        # Limits on funding paid per interval, in bps. 0 disables that side.
        self.skip_long_funding_bps = float(config.get('skip_long_funding_bps') or 0.0)
        self.skip_short_funding_bps = float(config.get('skip_short_funding_bps') or 0.0)
        # An override of 0 or less means "use the global cap".
        self.max_leverage_overrides: Dict[str, int] = _number_map(
            config.get('max_leverage_overrides'), int, 1)

        self.post_loss_cooloff_minutes = int(config.get('post_loss_cooloff_minutes', 240) or 0)
        self.post_loss_cooloff_threshold = int(config.get('post_loss_cooloff_threshold', 2) or 0)

        # Weight 0 disables a symbol; a missing symbol trades at full size.
        self.symbol_tiering_enabled = bool(config.get('symbol_tiering_enabled', True))
        self.symbol_size_weights: Dict[str, float] = _number_map(
            config.get('symbol_size_weights'), float, 0.0)
        # A symbol whose last N trades lose money with a low win rate is benched,
        # then readmitted at reduced size for its next min_trades trades.
        self.rolling_gate_enabled = bool(config.get('rolling_gate_enabled', True))
        self.rolling_gate_window = int(config.get('rolling_gate_window', 20) or 0)
        self.rolling_gate_min_trades = max(1, int(config.get('rolling_gate_min_trades', 10) or 0))
        self.rolling_gate_max_net_pnl_usd = float(config.get('rolling_gate_max_net_pnl_usd', -5.0))
        self.rolling_gate_max_win_rate = float(config.get('rolling_gate_max_win_rate', 0.45))
        self.rolling_gate_bench_minutes = int(config.get('rolling_gate_bench_minutes', 1440) or 0)
        self.rolling_gate_probation_weight = float(config.get('rolling_gate_probation_weight', 0.5))

    @staticmethod
    def _normalize_symbol(sym: str) -> str:
        return str(sym or '').upper().replace('/', '').replace(' ', '')

    def resolve_max_leverage(self, symbol: str) -> int:
        override = self.max_leverage_overrides.get(self._normalize_symbol(symbol))
        return override or max(1, int(self.max_leverage))

    def validate_new_position(self, symbol: str, side: str, size_usd: float, leverage: int,
                              current_positions: List[Dict], available_capital: float) -> Dict:
        """Hard caps on count, leverage, margin and total exposure. Fails closed."""
        try:
            if len(current_positions) >= self.max_positions:
                return {'allowed': False, 'reason': f'Max positions reached ({self.max_positions})'}

            cap = self.resolve_max_leverage(symbol)
            if leverage > cap:
                src = 'override' if cap != self.max_leverage else 'global'
                return {
                    'allowed': False,
                    'reason': f'Leverage {leverage}x exceeds max {cap}x ({src})',
                    'suggested_leverage': cap,
                    'effective_max_leverage': cap,
                    'cap_source': src,
                }

            margin = size_usd / leverage
            if margin > available_capital:
                return {'allowed': False,
                        'reason': f'Insufficient capital (need ${margin:.2f}, '
                                  f'have ${available_capital:.2f})'}

            total = size_usd + sum(abs(p.get('notional_value', 0)) for p in current_positions)
            if total > self.max_total_exposure:
                return {'allowed': False,
                        'reason': f'Total exposure ${total:.2f} exceeds limit '
                                  f'${self.max_total_exposure:.2f}'}
            return {'allowed': True, 'reason': 'Position validated',
                    'required_margin': margin, 'total_exposure_after': total}
        except Exception as e:
            self.logger.error(f"Error validating position: {e}")
            return {'allowed': False, 'reason': f'Validation error: {e}'}

    def should_skip_for_funding(self, side: str, funding_rate: Optional[float]) -> Dict:
        """Refuse an entry that would pay too much funding.

        funding_rate is a fraction per interval; positive means longs pay. A
        missing rate does not block.
        """
        if funding_rate is None:
            return {'skip': False, 'reason': 'funding rate unavailable',
                    'rate_bps': 0.0, 'threshold_bps': 0.0}
        rate_bps = float(funding_rate) * 10000.0
        is_long = side.upper() == 'LONG'
        threshold = self.skip_long_funding_bps if is_long else self.skip_short_funding_bps
        cost_bps = rate_bps if is_long else -rate_bps
        skip = threshold > 0 and cost_bps > threshold
        return {
            'skip': skip,
            'reason': (f'funding {rate_bps:+.2f} bps would cost a {side.lower()} more than '
                       f'{threshold:.2f} bps per interval' if skip else 'funding within tolerance'),
            'rate_bps': rate_bps,
            'threshold_bps': threshold,
        }

    def check_reconciled_capacity(self, current_positions: List) -> Dict:
        count = len(current_positions)
        return {'at_cap': count >= self.max_positions, 'over_cap': count > self.max_positions,
                'count': count, 'max_positions': self.max_positions}

    # ---------------------------------------------- per-symbol performance

    def update_on_trade_close(self, pnl: float, symbol: Optional[str] = None) -> None:
        self.total_realized_pnl += pnl
        self.consecutive_losses = self.consecutive_losses + 1 if pnl < 0 else 0
        if not symbol:
            return
        norm = self._normalize_symbol(symbol)
        self._record_rolling_trade(norm, symbol, pnl)
        if pnl >= 0:
            self.per_symbol_consec_losses.pop(norm, None)
            self.per_symbol_cooloff_until.pop(norm, None)
            return
        streak = self.per_symbol_consec_losses[norm] = self.per_symbol_consec_losses.get(norm, 0) + 1
        if 0 < self.post_loss_cooloff_threshold <= streak and self.post_loss_cooloff_minutes > 0:
            until = _now() + timedelta(minutes=self.post_loss_cooloff_minutes)
            self.per_symbol_cooloff_until[norm] = until
            self.logger.warning(f"{symbol}: {streak} losses in a row; no new entries until "
                                f"{until.isoformat(timespec='minutes')} UTC")

    def should_skip_for_cooloff(self, symbol: str) -> Dict:
        norm = self._normalize_symbol(symbol)
        until = self.per_symbol_cooloff_until.get(norm)
        if until is None or self.post_loss_cooloff_minutes <= 0:
            return {'skip': False, 'reason': 'no cooloff'}
        if _now() >= until:
            del self.per_symbol_cooloff_until[norm]
            self.per_symbol_consec_losses.pop(norm, None)
            return {'skip': False, 'reason': 'cooloff expired'}
        return {'skip': True, 'expires_at': until.isoformat(),
                'reason': f'{self.per_symbol_consec_losses.get(norm, 0)} losses in a row; '
                          f"cooling off until {until.isoformat(timespec='minutes')} UTC"}

    def _record_rolling_trade(self, norm: str, symbol: str, pnl: float) -> None:
        if not (self.symbol_tiering_enabled and self.rolling_gate_enabled
                and self.rolling_gate_window > 0):
            return
        window = self._rolling_pnl.get(norm)
        if window is None or window.maxlen != self.rolling_gate_window:
            window = self._rolling_pnl[norm] = deque(window or [], maxlen=self.rolling_gate_window)
        window.append(float(pnl))

        if norm in self._probation_trades_left:
            self._probation_trades_left[norm] -= 1
            if self._probation_trades_left[norm] <= 0:
                del self._probation_trades_left[norm]

        if norm in self._rolling_benched_until or len(window) < self.rolling_gate_min_trades:
            return
        net = sum(window)
        win_rate = sum(x > 0 for x in window) / len(window)
        if net < self.rolling_gate_max_net_pnl_usd and win_rate < self.rolling_gate_max_win_rate:
            until = _now() + timedelta(minutes=max(1, self.rolling_gate_bench_minutes))
            self._rolling_benched_until[norm] = until
            self.logger.warning(
                f"{symbol} benched until {until.isoformat(timespec='minutes')} UTC: last "
                f"{len(window)} trades net ${net:.2f}, win rate {win_rate:.0%}")

    def seed_symbol_history(self, symbol: str, pnls: List[float]) -> None:
        """Warm the rolling window from stored trades, oldest first."""
        norm = self._normalize_symbol(symbol)
        for pnl in pnls:
            self._record_rolling_trade(norm, symbol, pnl)

    def should_skip_for_symbol(self, symbol: str) -> Dict:
        if not self.symbol_tiering_enabled:
            return {'skip': False, 'reason': 'tiering disabled'}
        norm = self._normalize_symbol(symbol)
        if self.symbol_size_weights.get(norm, 1.0) <= 0.0:
            return {'skip': True, 'source': 'static',
                    'reason': 'disabled by futures_risk.symbol_size_weights'}
        until = self._rolling_benched_until.get(norm) if self.rolling_gate_enabled else None
        if until is None:
            return {'skip': False, 'reason': 'symbol ok'}
        if _now() < until:
            return {'skip': True, 'source': 'rolling', 'expires_at': until.isoformat(),
                    'reason': f"benched until {until.isoformat(timespec='minutes')} UTC"}
        del self._rolling_benched_until[norm]
        self._rolling_pnl.pop(norm, None)
        if 0.0 < self.rolling_gate_probation_weight < 1.0:
            self._probation_trades_left[norm] = self.rolling_gate_min_trades
        self.logger.info(f"{symbol} readmitted at {self.rolling_gate_probation_weight:.2f}x size")
        return {'skip': False, 'reason': 'bench expired'}

    def resolve_symbol_size_weight(self, symbol: str) -> float:
        if not self.symbol_tiering_enabled:
            return 1.0
        norm = self._normalize_symbol(symbol)
        weight = self.symbol_size_weights.get(norm, 1.0)
        if norm in self._probation_trades_left:
            weight *= self.rolling_gate_probation_weight
        return max(0.0, min(weight, 5.0))
