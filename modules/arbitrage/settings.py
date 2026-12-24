"""Typed view of the arbitrage_config rows. A bad value falls back to its default."""
import math
from dataclasses import dataclass
from typing import Any, Dict

from core.dry_run import resolve_module_dry_run


def as_bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower() if raw is not None else ''
    if text in ('true', '1', 'yes', 'on'):
        return True
    if text in ('false', '0', 'no', 'off'):
        return False
    return default


def as_float(raw: Any, default: float, low: float, high: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, value)) if math.isfinite(value) else default


@dataclass(frozen=True)
class ArbSettings:
    dry_run: bool
    shadow_mode: bool
    live_execution_enabled: bool
    use_flash_loans: bool
    max_loan_eth: float
    min_profit_frac: float         # of the amount borrowed, after every cost
    scan_interval_s: float
    cooldown_s: float
    max_daily_trades: int
    gas_budget_usd_hour: float
    max_gas_gwei: float
    max_tip_gwei: float
    receipt_timeout_s: float
    min_pool_tvl_usd: float
    max_edge_bps: float            # a wider gap is a broken pool, not a trade

    @property
    def live(self) -> bool:
        """Every switch must agree. The kill switch and pause come on top."""
        return (not self.dry_run and not self.shadow_mode
                and self.live_execution_enabled and self.use_flash_loans)

    @classmethod
    def load(cls, raw: Dict[str, Any], chain: str) -> 'ArbSettings':
        row = raw.get('dry_run')
        threshold = raw.get('min_profit_spread', raw.get('min_profit_threshold'))
        # The dashboard writes percent (0.5), older rows a fraction (0.003).
        threshold = as_float(threshold, 0.003, 0, 100)
        if threshold >= 0.05:
            threshold /= 100
        floor = as_float(raw.get(f'min_net_spread_bps_{chain}'), 0, 0, 10_000) / 10_000
        return cls(
            dry_run=resolve_module_dry_run(
                'arbitrage', db_row_value=None if row is None else str(row), default=True),
            shadow_mode=as_bool(raw.get('shadow_mode'), True),
            live_execution_enabled=as_bool(raw.get('live_execution_enabled'), False),
            use_flash_loans=as_bool(raw.get('use_flash_loans'), True),
            max_loan_eth=as_float(raw.get('flash_loan_amount'), 1, 0.01, 1000),
            min_profit_frac=max(threshold, floor),
            scan_interval_s=as_float(raw.get('scan_interval'), 0, 0, 3600),
            cooldown_s=as_float(raw.get('opportunity_cooldown'), 45, 1, 3600),
            max_daily_trades=int(as_float(raw.get('max_daily_trades'), 5, 0, 1000)),
            gas_budget_usd_hour=as_float(raw.get('gas_budget_usd_per_hour'), 50, 0, 10_000),
            max_gas_gwei=as_float(raw.get('max_gas_price'), 100, 0.001, 1000),
            max_tip_gwei=as_float(raw.get('flashbots_priority_fee'), 3, 0, 100),
            receipt_timeout_s=as_float(raw.get('receipt_confirm_timeout_s'), 90, 10, 600),
            min_pool_tvl_usd=as_float(raw.get(f'min_pool_tvl_usd_{chain}'), 50_000, 0, 1e9),
            max_edge_bps=as_float(raw.get(f'upper_spread_cap_bps_{chain}'), 500, 1, 10_000),
        )
