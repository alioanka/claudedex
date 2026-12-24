"""
Entry risk control: circuit breakers, token risk, position sizing.

Only ENTRIES pass through here. Nothing in this module may be used to block a
close: a tripped breaker with an open position must still let it be sold.
"""

import inspect
import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from enum import Enum
from typing import Awaitable, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from analysis.token_safety import TokenSafety, TokenSafetyChecker, infer_chain
from core.live_gate import entries_allowed
from data.collectors.dexscreener import DexScreenerCollector
from monitoring.logger import get_logger

log = get_logger(__name__)

BalanceProvider = Callable[[], Union[float, Awaitable[float]]]


class RiskLevel(Enum):
    ULTRA_SAFE = "ultra_safe"
    SAFE = "safe"
    MODERATE = "moderate"
    RISKY = "risky"
    EXTREME = "extreme"
    UNTRADEABLE = "untradeable"


_LEVEL_BOUNDS = ((0.2, RiskLevel.ULTRA_SAFE), (0.4, RiskLevel.SAFE),
                 (0.6, RiskLevel.MODERATE), (0.8, RiskLevel.RISKY),
                 (0.95, RiskLevel.EXTREME))
_SIZE_MULTIPLIER = {
    RiskLevel.ULTRA_SAFE: 1.0, RiskLevel.SAFE: 1.0, RiskLevel.MODERATE: 0.7,
    RiskLevel.RISKY: 0.3, RiskLevel.EXTREME: 0.1, RiskLevel.UNTRADEABLE: 0.0,
}


@dataclass
class RiskScore:
    """Token risk; component scores run 0 (safe) to 1 (worst)."""
    liquidity_risk: float
    developer_risk: float
    contract_risk: float
    volume_risk: float
    holder_risk: float
    social_risk: float
    technical_risk: float
    market_risk: float

    liquidity_locked: bool = False
    ownership_renounced: bool = False
    honeypot_risk: float = 0.0
    mint_function_present: bool = False
    pause_function_present: bool = False
    blacklist_function_present: bool = False
    proxy_contract: bool = False
    verified_contract: bool = False
    top_10_holders_percentage: float = 0.0
    unique_holders: int = 0
    buy_sell_ratio: float = 0.0
    dev_rug_history: bool = False

    timestamp: datetime = field(default_factory=datetime.now)
    # Share of the component scores backed by data rather than by the
    # worst-case default.
    confidence: float = 1.0

    @property
    def overall_risk(self) -> float:
        score = (0.25 * self.liquidity_risk + 0.20 * self.developer_risk
                 + 0.20 * self.contract_risk + 0.10 * self.volume_risk
                 + 0.10 * self.holder_risk + 0.05 * self.social_risk
                 + 0.05 * self.technical_risk + 0.05 * self.market_risk)
        if self.honeypot_risk > 0.5:
            score += 0.3
        if self.dev_rug_history:
            score += 0.4
        if not self.liquidity_locked:
            score += 0.1
        if self.mint_function_present and not self.ownership_renounced:
            score += 0.2
        return min(score, 1.0)

    @property
    def risk_level(self) -> RiskLevel:
        score = self.overall_risk
        for bound, level in _LEVEL_BOUNDS:
            if score < bound:
                return level
        return RiskLevel.UNTRADEABLE


@dataclass
class CircuitBreakerMetrics:
    error_rate_pct: float = 0.0
    realized_slippage_bps: float = 0.0
    consecutive_losses: int = 0
    drawdown_pct: float = 0.0
    daily_loss_pct: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class TradingOpportunity:
    """Token to be sized by `calculate_position_size`."""
    token_address: str
    chain: str
    price: float
    liquidity: float
    risk_score: RiskScore
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict = field(default_factory=dict)


class RiskManager:
    MIN_ERROR_SAMPLES = 5  # one failure out of one trade is not a 100% error rate

    def __init__(self, config: Dict, portfolio_manager=None, config_manager=None,
                 chain_rpc_urls=None, collector: Optional[DexScreenerCollector] = None,
                 safety: Optional[TokenSafetyChecker] = None,
                 balance_provider: Optional[BalanceProvider] = None):
        self.config = config or {}
        self.portfolio_manager = portfolio_manager
        self.collector = collector or DexScreenerCollector({})
        self._owns_collector = collector is None
        self.safety = safety or TokenSafetyChecker()
        self._balance_provider = balance_provider
        self.alert_manager = None

        pct = float(self.config.get('max_position_size_pct', 10))
        # Stored both as a fraction (0.10) and as a percentage (10).
        self.max_position_size_percent = pct * 100 if pct <= 1 else pct
        self.max_position_size_usd = float(self.config.get('max_position_size_usd', 10.0))
        self.risk_per_trade = float(self.config.get('risk_per_trade_pct', 0.02))

        self.cache_duration = 300
        self.risk_cache: "OrderedDict[tuple, RiskScore]" = OrderedDict()

        self._allocation_guard = None
        self._module_name = "unknown"

        self.consecutive_losses = 0
        self.returns_history: deque = deque(maxlen=1000)
        self._outcomes: deque = deque(maxlen=50)
        self._slippages: deque = deque(maxlen=20)
        self._daily_realised = 0.0
        self._daily_date = None

        self._peak_balance: Optional[float] = None
        self._day_start_balance: Optional[float] = None
        self._day_start_date = None

        self._blocked_since: Optional[datetime] = None
        self._block_reason: Optional[str] = None
        self._block_count = 0
        self._cooldown = timedelta(hours=float(self._limit('cooldown_hours', 4)))

    async def initialize(self):
        await self.collector.initialize()

    async def close(self):
        await self.safety.close()
        if self._owns_collector:
            await self.collector.close()

    def set_balance_provider(self, provider: BalanceProvider) -> None:
        """Callable (sync or async) returning the deployable balance in USD."""
        self._balance_provider = provider

    def set_allocation_guard(self, guard, module_name: str = "unknown") -> None:
        """Attach core.allocation_guard.AllocationGuard; checked last."""
        self._allocation_guard = guard
        self._module_name = module_name
        log.info("allocation guard wired for module=%s dry_run=%s", module_name,
                 getattr(guard, '_dry_run', '?'))

    def _limit(self, name: str, default: float) -> float:
        """Breaker limit, stored as 'breaker.x' or (pydantic) 'breaker_x'."""
        for key in (f'breaker.{name}', f'breaker_{name}'):
            if self.config.get(key) is not None:
                return self.config[key]
        return default

    # ---- circuit breakers -----------------------------------------------

    def check_circuit_breakers(self, metrics: CircuitBreakerMetrics) -> Tuple[bool, Optional[str]]:
        """(ok, reason). Trips and stays tripped for the cooldown."""
        if self._blocked_since is not None:
            if datetime.now() - self._blocked_since < self._cooldown:
                return False, self._block_reason
            self.reset_circuit_breaker()
            # The metrics handed in predate the reset. Losses and errors start
            # counting afresh; drawdown is re-based on today's balance.
            metrics = CircuitBreakerMetrics(daily_loss_pct=metrics.daily_loss_pct)

        checks = (
            (metrics.error_rate_pct > self._limit('error_rate_max', 20),
             f"error rate {metrics.error_rate_pct:.1f}%"),
            (metrics.realized_slippage_bps > self._limit('slippage_realized_bps_max', 120),
             f"realised slippage {metrics.realized_slippage_bps:.0f} bps"),
            (metrics.consecutive_losses >= self._limit('max_consecutive_losses', 5),
             f"{metrics.consecutive_losses} consecutive losses"),
            (metrics.drawdown_pct > self._limit('max_drawdown_pct', 15),
             f"drawdown {metrics.drawdown_pct:.1f}%"),
            (metrics.daily_loss_pct > self._limit('max_daily_loss_pct', 10),
             f"daily loss {metrics.daily_loss_pct:.1f}%"),
        )
        for tripped, reason in checks:
            if tripped:
                self._blocked_since = datetime.now()
                self._block_reason = reason
                self._block_count += 1
                log.error("Circuit breaker tripped: %s. Entries halted for %s; "
                          "open positions keep being managed.", reason, self._cooldown)
                return False, reason
        return True, None

    def reset_circuit_breaker(self, manual: bool = False):
        """Allow entries again and clear what tripped the breaker. Without
        clearing, the same counters would re-trip it on the next check."""
        was_blocked = self._blocked_since is not None
        self._blocked_since = None
        self._block_reason = None
        self.consecutive_losses = 0
        self._outcomes.clear()
        self._slippages.clear()
        self._peak_balance = None
        if was_blocked:
            log.info("Circuit breaker reset (%s)", 'manual' if manual else 'cooldown over')

    def get_circuit_breaker_status(self) -> Dict:
        blocked = self._blocked_since is not None
        elapsed = datetime.now() - self._blocked_since if blocked else timedelta()
        return {
            'is_blocked': blocked,
            'can_trade': not blocked,
            'reason': self._block_reason,
            'blocked_since': self._blocked_since.isoformat() if blocked else None,
            'block_count': self._block_count,
            'cooldown_hours': self._cooldown.total_seconds() / 3600,
            'hours_until_reset': (max((self._cooldown - elapsed).total_seconds(), 0) / 3600
                                  if blocked else None),
        }

    def update_trade_metrics(self, trade_result: Dict):
        """Record an execution outcome.

        `success` counts towards the error rate. Pass `profit` (net USD) only
        when a position CLOSED: an entry has no result yet and must neither
        reset nor extend the loss streak.
        """
        self._outcomes.append(bool(trade_result.get('success', False)))
        if trade_result.get('slippage_bps') is not None:
            self._slippages.append(float(trade_result['slippage_bps']))
        if trade_result.get('profit') is not None:
            self._record_close(float(trade_result['profit']), datetime.now().date())

    def _record_close(self, profit: float, day) -> None:
        self.returns_history.append(profit)
        self.consecutive_losses = self.consecutive_losses + 1 if profit < 0 else 0
        if day != self._daily_date:
            self._daily_date, self._daily_realised = day, 0.0
        self._daily_realised += profit

    def seed_closed_trades(self, trades: List[Tuple[float, datetime]]) -> None:
        """Restore streak and daily loss after a restart. `trades` is
        (net pnl, exit time), oldest first."""
        for profit, closed_at in trades:
            self._record_close(float(profit), closed_at.astimezone().date())

    @property
    def cooldown(self) -> timedelta:
        return self._cooldown

    @property
    def realised_today(self) -> float:
        return self._daily_realised if self._daily_date == datetime.now().date() else 0.0

    async def _get_current_metrics(self) -> CircuitBreakerMetrics:
        """Raises when the portfolio cannot be read: unknown losses must stop
        entries, not look like zero losses."""
        today = datetime.now().date()
        initial = float((self.config.get('portfolio') or {}).get(
            'initial_balance', self.config.get('initial_balance', 400.0)))
        balance = initial
        if self.portfolio_manager is not None:
            value = self.portfolio_manager.get_portfolio_value()
            balance = float(await value if inspect.isawaitable(value) else value)

        if self._peak_balance is None or balance > self._peak_balance:
            self._peak_balance = balance
        if self._day_start_date != today:
            self._day_start_date, self._day_start_balance = today, balance

        drawdown = (self._peak_balance - balance) / self._peak_balance * 100 \
            if self._peak_balance > 0 else 0.0
        realised = self.realised_today
        loss = max(self._day_start_balance - balance, -realised, 0.0)
        daily_loss = loss / self._day_start_balance * 100 if self._day_start_balance > 0 else 0.0

        errors = 0.0
        if len(self._outcomes) >= self.MIN_ERROR_SAMPLES:
            errors = self._outcomes.count(False) / len(self._outcomes) * 100
        return CircuitBreakerMetrics(
            error_rate_pct=errors,
            realized_slippage_bps=(sum(self._slippages) / len(self._slippages)
                                   if self._slippages else 0.0),
            consecutive_losses=self.consecutive_losses,
            drawdown_pct=min(max(drawdown, 0.0), 100.0),
            daily_loss_pct=min(daily_loss, 100.0),
        )

    # ---- token risk -----------------------------------------------------

    async def analyze_token(self, token_address: str, force_refresh: bool = False,
                            chain: Optional[str] = None, pair: Optional[Dict] = None) -> RiskScore:
        """Risk score of a token. A component without data scores 1.0."""
        chain = infer_chain(token_address, chain) or chain or ''
        key = (chain, token_address)
        cached = self.risk_cache.get(key)
        if (cached is not None and not force_refresh
                and (datetime.now() - cached.timestamp).total_seconds() < self.cache_duration):
            return cached

        safety = await self.safety.check(token_address, chain, force=force_refresh)
        if pair is None:
            pairs = await self.collector.get_token_pairs(token_address, chain)
            pair = pairs[0] if pairs else None
        score = self._score(safety, pair)
        if safety.available and pair:
            self.risk_cache[key] = score
            while len(self.risk_cache) > 1000:
                self.risk_cache.popitem(last=False)
        return score

    @staticmethod
    def _score(s: TokenSafety, pair: Optional[Dict]) -> RiskScore:
        liquidity = volume = technical = 1.0
        if pair:
            usd = pair.get('liquidity_usd') or 0
            liquidity = 1.0 if usd < 1_000 else 0.7 if usd < 10_000 else \
                0.45 if usd < 50_000 else 0.25 if usd < 100_000 else 0.1
            turnover = (pair.get('volume_24h') or 0) / usd if usd > 0 else 0
            ratio = pair.get('buy_sell_ratio', 0.5)
            volume = 0.2 if 0.1 <= turnover <= 20 else 0.6
            if not 0.2 <= ratio <= 0.8:
                volume += 0.3
            swing = abs(pair.get('price_change_1h') or 0)
            technical = 0.2 if swing < 15 else 0.5 if swing < 50 else 0.9

        contract = holder = developer = 1.0
        if s.available:
            contract = 1.0 if s.blockers else sum((
                0.1,
                0.3 if s.verified is False else 0.0,
                0.15 if s.proxy else 0.0,
                0.2 if s.mintable else 0.0,
                0.15 if s.pausable else 0.0,
                0.15 if s.blacklist else 0.0))
            developer = 1.0 if s.blockers else \
                0.2 if s.owner_renounced else 0.5 if s.owner_renounced is False else 0.7
            if (s.creator_pct or 0) > 10:
                developer += 0.3
        if s.top10_pct is not None:
            holder = min(1.0, s.top10_pct / 100 + (0.2 if (s.holder_count or 0) < 200 else 0.0))

        known = [pair is not None, s.available, s.top10_pct is not None]
        return RiskScore(
            liquidity_risk=liquidity, developer_risk=min(developer, 1.0),
            contract_risk=min(contract, 1.0), volume_risk=min(volume, 1.0),
            holder_risk=holder, social_risk=0.5, technical_risk=technical, market_risk=0.5,
            liquidity_locked=(s.lp_locked_pct or 0) >= 50,
            ownership_renounced=bool(s.owner_renounced),
            honeypot_risk=1.0 if s.honeypot else 0.0 if s.honeypot is False else 0.5,
            mint_function_present=bool(s.mintable),
            pause_function_present=bool(s.pausable),
            blacklist_function_present=bool(s.blacklist),
            proxy_contract=bool(s.proxy), verified_contract=bool(s.verified),
            top_10_holders_percentage=s.top10_pct or 0.0,
            unique_holders=s.holder_count or 0,
            buy_sell_ratio=(pair or {}).get('buy_sell_ratio', 0.0),
            confidence=sum(known) / len(known),
        )

    # ---- sizing and validation ------------------------------------------

    async def get_available_balance(self) -> float:
        """Deployable USD, or 0.0 when unknown (which blocks entries)."""
        sources = [self._balance_provider]
        if self.portfolio_manager is not None:
            sources.append(self.portfolio_manager.get_available_balance)
        for source in sources:
            if source is None:
                continue
            try:
                value = source()
                if inspect.isawaitable(value):
                    value = await value
                if value is not None and math.isfinite(float(value)):
                    return max(0.0, float(value))
            except Exception as e:
                log.warning("balance source failed: %s", e)
        return 0.0

    async def calculate_position_size(self, opportunity: TradingOpportunity,
                                      stop_loss_pct: float = 0.12) -> Decimal:
        """USD size: the smallest of the risk budget, the percentage cap and
        the absolute cap, then scaled down by token risk."""
        balance = await self.get_available_balance()
        if balance <= 0:
            return Decimal("0")
        size = min(balance * self.risk_per_trade / max(stop_loss_pct, 0.01),
                   balance * self.max_position_size_percent / 100,
                   self.max_position_size_usd)
        size *= _SIZE_MULTIPLIER[opportunity.risk_score.risk_level]
        return Decimal(str(round(size, 2)))

    async def validate_trade(self, token_address: str, amount: float,
                             chain: Optional[str] = None) -> Tuple[bool, str]:
        """Last gate before a LIVE entry is broadcast. `amount` is USD.

        Anything unknown rejects. `token_address` may also be a symbol or pair
        key (perps, options): it then has no contract to vet and only the
        capital checks apply.
        """
        try:
            ok, reason = await self.validate_capital(amount)
            if not ok:
                return False, reason
            token_chain = infer_chain(token_address, chain)
            if token_chain is not None:
                safety = await self.safety.check(token_address, token_chain)
                blocked = safety.reject_reason(live=True)
                if blocked:
                    return False, f"Token safety: {blocked}"
                score = await self.analyze_token(token_address, chain=token_chain)
                if score.risk_level is RiskLevel.UNTRADEABLE:
                    return False, "Token risk level is untradeable"
                if score.liquidity_risk > 0.8:
                    return False, "Insufficient liquidity"
            return True, "Trade validated"
        except Exception as e:
            log.warning("validate_trade failed closed for %s: %s", token_address, e)
            return False, f"Validation error: {e}"

    async def validate_capital(self, amount_usd: float) -> Tuple[bool, str]:
        """Breakers, balance, size cap and allocation guard."""
        amount_usd = float(amount_usd)
        if not math.isfinite(amount_usd) or amount_usd <= 0:
            return False, f"Invalid trade size {amount_usd}"
        ok, reason = await entries_allowed(self._module_name, live=True)
        if not ok:
            return False, f"Live gate: {reason}"
        ok, reason = self.check_circuit_breakers(await self._get_current_metrics())
        if not ok:
            await self._alert(f"Circuit breaker: {reason}")
            return False, f"Circuit breaker: {reason}"
        balance = await self.get_available_balance()
        if balance <= 0:
            log.error("validate_capital: no usable balance, rejecting $%.2f", amount_usd)
            return False, "Available balance unavailable - failing closed"
        cap = balance * self.max_position_size_percent / 100
        if amount_usd > cap + 1e-9:
            return False, f"Position size ${amount_usd:.2f} exceeds maximum ${cap:.2f}"
        if self._allocation_guard is not None:
            ok, reason = await self._allocation_guard.check(self._module_name, amount_usd)
            if not ok:
                return False, f"Allocation guard: {reason}"
        return True, "Capital checks passed"

    async def _alert(self, message: str) -> None:
        if self.alert_manager is None:
            return
        try:
            await self.alert_manager.send_critical(message)
        except Exception as e:
            log.warning("breaker alert not sent: %s", e)

    # ---- reporting ------------------------------------------------------

    def _ratio(self, spread: float) -> Decimal:
        if len(self.returns_history) < 2 or not spread:
            return Decimal("0")
        return Decimal(str(float(np.mean(self.returns_history)) / spread))

    async def calculate_sharpe_ratio(self) -> Decimal:
        """Per-trade (not annualised) mean over deviation of net PnL."""
        return self._ratio(float(np.std(self.returns_history)) if self.returns_history else 0.0)

    async def calculate_sortino_ratio(self) -> Decimal:
        losses = [min(r, 0.0) for r in self.returns_history]
        return self._ratio(float(np.sqrt(np.mean(np.square(losses)))) if losses else 0.0)
