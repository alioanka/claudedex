"""Futures settings: read from config_settings, API keys from the secrets manager.

A row that is missing, malformed or out of range falls back to that field's
default and is logged; it never discards the rest of its section.
"""
from __future__ import annotations

import json
import logging
import os
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional, Set

from pydantic import BaseModel, Field, ValidationError

from modules.futures_trading.exchanges.perp_client import canonical_symbol

logger = logging.getLogger(__name__)


class FuturesConfigType(Enum):
    """config_settings.config_type values this module reads."""
    GENERAL = "futures_general"
    POSITION = "futures_position"
    LEVERAGE = "futures_leverage"
    RISK = "futures_risk"
    PAIRS = "futures_pairs"
    STRATEGY = "futures_strategy"
    FUNDING = "futures_funding"


class FuturesGeneralConfig(BaseModel):
    exchange: str = "binance"
    # Used only while DRY_RUN is on, to label rows. See resolve_testnet().
    testnet: bool = False


class FuturesPositionConfig(BaseModel):
    capital_allocation: float = Field(300.0, gt=0)
    max_positions: int = Field(5, ge=1, le=50)
    # Loss at the stop, as % of capital. Sets the size of every position.
    atr_risk_pct: float = Field(1.0, gt=0, le=5)
    # Cap on margin at default leverage, as % of capital.
    max_position_pct: float = Field(10.0, gt=0, le=100)
    max_position_usd: float = Field(500.0, gt=0)
    min_trade_size: float = Field(10.0, ge=0)


class FuturesLeverageConfig(BaseModel):
    # Leverage never increases size; it only decides how much margin is posted.
    default_leverage: int = Field(5, ge=1, le=20)
    max_leverage: int = Field(20, ge=1, le=125)
    max_leverage_overrides: Dict[str, int] = Field(default_factory=dict)
    # Close at once if a fill lands on cross margin.
    enforce_isolated_margin: bool = True
    telegram_emergency_close_enabled: bool = True


class FuturesRiskConfig(BaseModel):
    max_daily_loss_pct: float = Field(10.0, ge=0, le=100)
    max_daily_loss_usd: float = Field(500.0, gt=0)   # used when the pct is 0
    max_consecutive_losses: int = Field(5, ge=1)
    max_total_exposure: Optional[float] = Field(None, gt=0)
    liquidation_buffer: float = Field(20.0, ge=0)
    # Real reduce-only closes stay allowed under pause / kill switch.
    reduce_only_close_when_paused: bool = True

    post_loss_cooloff_threshold: int = Field(2, ge=0)
    post_loss_cooloff_minutes: int = Field(240, ge=0)

    # Per-symbol size multiplier (0 disables a symbol), plus an automatic bench
    # for symbols that keep losing.
    symbol_tiering_enabled: bool = True
    symbol_size_weights: Dict[str, float] = Field(default_factory=dict)
    rolling_gate_enabled: bool = True
    rolling_gate_window: int = Field(20, ge=0)
    rolling_gate_min_trades: int = Field(10, ge=1)
    rolling_gate_max_net_pnl_usd: float = -5.0
    rolling_gate_max_win_rate: float = 0.48
    rolling_gate_bench_minutes: int = Field(2880, ge=0)
    rolling_gate_probation_weight: float = Field(0.5, ge=0, le=1)


# The universe the strategy was tested on. Funding is ranked across this list
# plus the tradable pairs, so a short pair list still gets a meaningful rank.
DEFAULT_UNIVERSE = ("BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT,DOGE/USDT,ADA/USDT,"
                    "LINK/USDT,AVAX/USDT,BCH/USDT,LTC/USDT,AAVE/USDT,DOT/USDT,FIL/USDT,"
                    "NEAR/USDT,ATOM/USDT,ETC/USDT,TRX/USDT,UNI/USDT,XLM/USDT")


def parse_symbols(raw: str) -> List[str]:
    seen: Dict[str, None] = {}
    for part in str(raw or '').split(','):
        symbol = canonical_symbol(part)
        if symbol:
            seen[symbol] = None
    return list(seen)


class FuturesPairsConfig(BaseModel):
    allowed_pairs: str = DEFAULT_UNIVERSE
    both_directions: bool = True
    preferred_direction: str = "both"  # used when both_directions is false: long | short

    @property
    def pairs_list(self) -> List[str]:
        return parse_symbols(self.allowed_pairs)

    @property
    def sides(self) -> Set[str]:
        choice = self.preferred_direction.strip().lower()
        if self.both_directions or choice not in ('long', 'short'):
            return {'long', 'short'}
        return {choice}


class FuturesStrategyConfig(BaseModel):
    # Position monitoring interval. Entry decisions are daily regardless.
    scan_interval_seconds: int = Field(30, ge=5, le=300)
    # True = manage open positions only, open nothing, paper included.
    entries_suppressed: bool = False

    trend_lookback_days: str = "7,14,30,90"
    carry_lookback_days: int = Field(7, ge=1, le=60)
    entry_score: float = Field(0.75, gt=0, le=1.5)
    stop_atr_multiplier: float = Field(3.0, ge=1, le=10)
    max_stop_pct: float = Field(30.0, gt=0, le=45)
    # Refuse entries whose stop distance is under this many round-trip costs.
    min_stop_cost_multiple: float = Field(10.0, ge=0)
    signal_universe: str = DEFAULT_UNIVERSE
    min_universe: int = Field(8, ge=4)

    @property
    def lookbacks(self) -> List[int]:
        days = [int(x) for x in self.trend_lookback_days.split(',') if x.strip().isdigit()]
        return [d for d in days if 1 <= d <= 365] or [7, 14, 30, 90]


class FuturesFundingConfig(BaseModel):
    # Refuse an entry that would pay more than this per funding interval.
    skip_long_funding_bps: float = Field(5.0, ge=0)
    skip_short_funding_bps: float = Field(5.0, ge=0)


def _coerce(value: str, value_type: Optional[str]) -> Any:
    if value_type == 'json':
        return json.loads(value)
    if value == '' and value_type != 'string':
        return None  # an optional number cleared on the settings page
    return value  # pydantic converts numbers and booleans from their text form


class FuturesConfigManager:
    SENSITIVE_KEYS: ClassVar[Set[str]] = {
        f'{exchange}_{net}API_{part}'
        for exchange in ('BINANCE', 'BYBIT')
        for net in ('', 'TESTNET_')
        for part in ('KEY', 'SECRET')
    }

    MODELS: ClassVar[Dict[FuturesConfigType, type]] = {
        FuturesConfigType.GENERAL: FuturesGeneralConfig,
        FuturesConfigType.POSITION: FuturesPositionConfig,
        FuturesConfigType.LEVERAGE: FuturesLeverageConfig,
        FuturesConfigType.RISK: FuturesRiskConfig,
        FuturesConfigType.PAIRS: FuturesPairsConfig,
        FuturesConfigType.STRATEGY: FuturesStrategyConfig,
        FuturesConfigType.FUNDING: FuturesFundingConfig,
    }

    def __init__(self, db_pool=None):
        self.db_pool = db_pool
        self.configs: Dict[FuturesConfigType, BaseModel] = {
            t: model() for t, model in self.MODELS.items()}
        self.db_dry_run: Optional[bool] = None
        # Shipped as true: real entries need a deliberate second switch.
        self.live_entries_suppressed = True
        self._credentials: Dict[str, str] = {}

    async def initialize(self) -> None:
        await self._load_credentials()
        await self.reload()

    async def _load_credentials(self) -> None:
        from security.secrets_manager import secrets
        for name in self.SENSITIVE_KEYS:
            value = None
            try:
                value = await secrets.get_async(name, log_access=False)
            except Exception as e:
                logger.warning(f"secrets lookup for {name} failed: {type(e).__name__}")
            value = (value or os.getenv(name) or '').strip()
            # An undecryptable value stays a Fernet token; it is not a key.
            if value and not value.startswith('gAAAAA') and \
                    value.lower() not in ('null', 'none', 'placeholder') and \
                    not value.lower().startswith('your_'):
                self._credentials[name] = value

    async def reload(self) -> None:
        """Re-read every section. Keeps the current values if the DB is unreachable."""
        if not self.db_pool:
            return
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT config_type, key, value, value_type FROM config_settings "
                "WHERE config_type = ANY($1::text[]) "
                "   OR (config_type = 'futures_config' AND key IN ('dry_run', 'entries_suppressed'))",
                [t.value for t in self.MODELS])
        sections: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            if r['config_type'] == 'futures_config':
                off = str(r['value']).strip().lower() in ('false', '0', 'no', 'off')
                if r['key'] == 'dry_run':
                    self.db_dry_run = not off
                else:
                    self.live_entries_suppressed = not off
                continue
            try:
                sections.setdefault(r['config_type'], {})[r['key']] = _coerce(
                    r['value'], r['value_type'])
            except ValueError as e:
                logger.error(f"{r['config_type']}.{r['key']}: unreadable value ({e}); using default")
        for config_type, model in self.MODELS.items():
            self.configs[config_type] = self._build(
                config_type, model, sections.get(config_type.value, {}))

    @staticmethod
    def _build(config_type: FuturesConfigType, model: type, data: Dict[str, Any]) -> BaseModel:
        data = {k: v for k, v in data.items() if k in model.model_fields and v is not None}
        while True:
            try:
                return model(**data)
            except ValidationError as e:
                bad = {err['loc'][0] for err in e.errors()} & set(data)
                if not bad:
                    raise
                for key in bad:
                    logger.error(f"{config_type.value}.{key}: invalid value; using default")
                    del data[key]

    def get_general(self) -> FuturesGeneralConfig:
        return self.configs[FuturesConfigType.GENERAL]

    def get_position(self) -> FuturesPositionConfig:
        return self.configs[FuturesConfigType.POSITION]

    def get_leverage(self) -> FuturesLeverageConfig:
        return self.configs[FuturesConfigType.LEVERAGE]

    def get_risk(self) -> FuturesRiskConfig:
        return self.configs[FuturesConfigType.RISK]

    def get_pairs(self) -> FuturesPairsConfig:
        return self.configs[FuturesConfigType.PAIRS]

    def get_strategy(self) -> FuturesStrategyConfig:
        return self.configs[FuturesConfigType.STRATEGY]

    def get_funding(self) -> FuturesFundingConfig:
        return self.configs[FuturesConfigType.FUNDING]

    def get_api_credentials(self, exchange: str, testnet: bool) -> Dict[str, str]:
        prefix = exchange.upper() + ('_TESTNET' if testnet else '')
        return {'api_key': self._credentials.get(f'{prefix}_API_KEY', ''),
                'api_secret': self._credentials.get(f'{prefix}_API_SECRET', '')}

    def risk_manager_config(self) -> Dict[str, Any]:
        """Everything FuturesRiskManager enforces, from the four sections that hold it."""
        pos, lev, risk, fund = (self.get_position(), self.get_leverage(),
                                self.get_risk(), self.get_funding())
        cfg = risk.model_dump()
        cfg.update(
            max_leverage=lev.max_leverage,
            max_leverage_overrides=dict(lev.max_leverage_overrides),
            max_positions=pos.max_positions,
            max_total_exposure=risk.max_total_exposure
            or pos.capital_allocation * lev.default_leverage,
            skip_long_funding_bps=fund.skip_long_funding_bps,
            skip_short_funding_bps=fund.skip_short_funding_bps,
            liquidation_buffer=risk.liquidation_buffer / 100
            if risk.liquidation_buffer > 1 else risk.liquidation_buffer,
        )
        return cfg
