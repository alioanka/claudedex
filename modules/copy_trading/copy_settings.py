"""Copy-trading settings, read from config_settings 'copytrading_config'."""
import ast
import json
import logging
from dataclasses import dataclass, fields
from typing import Dict, List, Mapping, Tuple

logger = logging.getLogger("CopyTradingEngine")

TRUTHY = ('1', 'true', 'yes', 'on')

# key -> allowed range; a value outside it is clamped so a typo cannot switch a
# protection off or stall the loop.
BOUNDS: Dict[str, Tuple[float, float]] = {
    'max_copy_amount': (0, 1e6),
    'max_active_positions': (0, 10_000),
    'kelly_probation_fraction': (0, 0.25),
    'kelly_staleness_days': (1, 365),
    'probation_score_threshold': (0, 100),
    'probation_loss_pct_threshold': (0, 95),
    'probation_days': (1, 365),
    'cross_module_exposure_cap_usd': (0, 1e7),
    'copy_max_concurrent_wallets': (1, 20),
    'copy_helius_rps': (1, 50),
    'copy_max_signal_age_s': (1, 3600),
    'copy_signal_age_buffer_s': (0, 60),
    'copy_cursor_lookback_minutes': (0, 120),
    'copy_poll_interval_s': (5, 300),
    'copy_leader_refresh_interval_hours': (1, 168),
    'copy_dead_leader_days': (1, 90),
    'copy_wallet_cooldown_s': (0, 86400),
    'copy_evm_slippage_pct': (0.1, 49),
    'copy_solana_buy_slippage_bps': (10, 2000),
    'copy_solana_sell_slippage_bps': (10, 5000),
    'copy_max_open_per_leader': (0, 100),
    'copy_auto_discovery_interval_hours': (1, 168),
    'copy_shadow_sim_interval_s': (30, 3600),
    'copy_score_sizing_floor': (0.05, 1),
    'copy_score_decay_pct': (10, 90),
    'copy_score_decay_min_trades': (1, 1000),
    'copy_reconcile_minutes': (15, 1440),
    'copy_max_entry_premium_pct': (0, 200),
    'copy_stop_loss_pct': (0, 95),
    'copy_max_hold_hours': (0, 8760),
}
# Migration 030 seeded prefixed twins of some keys; the last one read wins, so
# read the prefixed one last.
ALIASES = {f'copy_{k}': k for k in (
    'probation_gate_enabled', 'probation_score_threshold', 'probation_loss_pct_threshold',
    'probation_days', 'cross_module_exposure_check_enabled', 'cross_module_exposure_cap_usd')}


@dataclass
class CopySettings:
    max_copy_amount: float = 100.0            # USD per copy
    max_active_positions: int = 50            # 0 = unlimited
    copy_max_open_per_leader: int = 0         # 0 = unlimited
    copy_wallet_cooldown_s: float = 300.0     # between buys from one leader
    copy_evm_slippage_pct: float = 10.0
    copy_solana_buy_slippage_bps: int = 100
    copy_solana_sell_slippage_bps: int = 300
    copy_max_entry_premium_pct: float = 15.0  # over the leader's price; 0 = off
    copy_stop_loss_pct: float = 50.0          # 0 = off
    copy_max_hold_hours: float = 168.0        # 0 = off

    kelly_sizing_enabled: bool = False
    kelly_probation_fraction: float = 0.05
    kelly_staleness_days: float = 7.0
    copy_score_sizing_enabled: bool = False
    copy_score_sizing_floor: float = 0.25

    probation_gate_enabled: bool = True
    probation_score_threshold: float = 30.0
    probation_loss_pct_threshold: float = 25.0
    probation_days: float = 7.0
    cross_module_exposure_check_enabled: bool = True
    cross_module_exposure_cap_usd: float = 5000.0

    copy_poll_interval_s: float = 30.0
    copy_max_signal_age_s: float = 5.0
    copy_signal_age_buffer_s: float = 10.0
    copy_cursor_lookback_minutes: float = 15.0
    copy_max_concurrent_wallets: int = 5
    copy_helius_rps: float = 2.0

    slippage_tracking_enabled: bool = True
    copy_leader_refresh_enabled: bool = True
    copy_leader_refresh_interval_hours: float = 6.0
    copy_dead_leader_days: float = 7.0
    copy_reconcile_minutes: float = 360.0
    copy_auto_discovery_enabled: bool = False
    copy_auto_discovery_interval_hours: float = 24.0
    copy_shadow_sim_enabled: bool = False
    copy_shadow_sim_interval_s: float = 300.0
    copy_score_decay_demotion_enabled: bool = False
    copy_score_decay_pct: float = 40.0
    copy_score_decay_min_trades: int = 10

    @property
    def signal_age_limit_s(self) -> float:
        """A limit tighter than one poll cycle would reject every signal."""
        return max(self.copy_max_signal_age_s,
                   self.copy_poll_interval_s + self.copy_signal_age_buffer_s)


def parse_settings(rows: Mapping[str, str]) -> CopySettings:
    values = {ALIASES.get(k, k): v for k, v in sorted(rows.items(), key=lambda kv: kv[0] in ALIASES)}
    settings = CopySettings()
    for f in fields(CopySettings):
        raw = values.get(f.name)
        if raw is None or str(raw).strip() == '':
            continue
        default = f.default
        if isinstance(default, bool):
            setattr(settings, f.name, str(raw).strip().lower() in TRUTHY)
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            logger.warning("Setting %s=%r is not a number, using %s", f.name, raw, default)
            continue
        if value != value:
            continue
        low, high = BOUNDS[f.name]
        setattr(settings, f.name, type(default)(max(low, min(high, value))))
    return settings


def parse_targets(raw: str) -> List[str]:
    """Leader wallets from a JSON list, a Python list or separated text."""
    text = (raw or '').strip()
    if not text:
        return []
    for load in (json.loads, ast.literal_eval):
        try:
            parsed = load(text)
        except (ValueError, SyntaxError):
            continue
        if isinstance(parsed, (list, tuple)):
            items = [str(t).strip() for t in parsed if t]
            break
    else:
        items = [t.strip() for t in text.replace(',', '\n').split('\n')]
    return list(dict.fromkeys(t for t in items if t))
