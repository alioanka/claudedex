"""Perpetual-futures engine: a daily trend + funding-carry book.

Once per UTC day the closed daily candles and settled funding of the universe
are scored (core/trend_carry.py). Positions whose score turned against them are
closed and the strongest scores are opened, sized so that a stop-out costs a
fixed fraction of capital. Between decisions every position is watched for its
stop, and funding is accrued. Paper and live share this code; they differ only
in how an order is filled.

Timestamps are naive UTC, matching the TIMESTAMP columns.
"""
import asyncio
import json
import logging
import math
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from core.allocation_guard import AllocationGuard
from core.dry_run import resolve_dry_run_env, should_skip_live
from core.live_gate import entries_allowed
from modules.futures_trading.core.trend_carry import Signal, score_universe
from modules.futures_trading.exchanges.perp_client import (
    DAY_MS,
    OrderRejected,
    PerpClient,
    surely_not_sent,
)

logger = logging.getLogger("FuturesTradingEngine")

STRATEGY = 'trend_carry'

# Paper fills: a market order crosses the spread; a stop fires into a moving book.
SLIPPAGE = 0.0002
STOP_SLIPPAGE = 0.0010

CONFIG_RELOAD_SECONDS = 60
FUNDING_POLL_SECONDS = 900
STOP_AUDIT_SECONDS = 600
DECISION_RETRY_SECONDS = 300
FETCH_CONCURRENCY = 5
MARGIN_BUFFER = 0.02  # maintenance margin plus fees, as a fraction of notional


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def now_ms() -> int:
    return int(time.time() * 1000)


class TradeSide(Enum):
    LONG = "long"
    SHORT = "short"

    @property
    def sign(self) -> int:
        return 1 if self is TradeSide.LONG else -1


@dataclass
class Position:
    symbol: str
    side: TradeSide
    entry_price: float
    size: float                       # base units still open
    leverage: int
    is_simulated: bool
    stop_loss: Optional[float] = None
    current_price: float = 0.0
    liquidation_price: Optional[float] = None
    opened_at: datetime = field(default_factory=utcnow)
    position_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # state, score, entry_fee, funding_usd, last_funding_ms, stop_id,
    # closed_qty and closed_value (partly filled live closes)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.metadata.get('state') == 'open'

    @property
    def notional_value(self) -> float:
        return self.entry_price * self.size

    @property
    def unrealized_pnl(self) -> float:
        """Price PnL plus funding so far, less the entry fee already paid."""
        price = self.current_price or self.entry_price
        return (self.side.sign * (price - self.entry_price) * self.size
                + self.metadata.get('funding_usd', 0.0) - self.metadata.get('entry_fee', 0.0))

    @property
    def unrealized_pnl_pct(self) -> float:
        """Return on margin, %."""
        margin = self.notional_value / self.leverage
        return self.unrealized_pnl / margin * 100 if margin else 0.0


@dataclass
class Trade:
    trade_id: str
    symbol: str
    side: TradeSide
    entry_price: float
    exit_price: float
    size: float
    leverage: int
    gross_pnl: float
    fees: float
    funding: float
    opened_at: datetime
    closed_at: datetime
    close_reason: str
    is_simulated: bool
    metadata: Dict[str, Any]

    @property
    def notional_value(self) -> float:
        return self.entry_price * self.size

    @property
    def net_pnl(self) -> float:
        return self.gross_pnl - self.fees + self.funding

    @property
    def pnl_pct(self) -> float:
        margin = self.notional_value / self.leverage
        return self.net_pnl / margin * 100 if margin else 0.0


@dataclass
class RiskMetrics:
    """Daily loss limit and losing-streak breaker. Both reset at 00:00 UTC."""
    daily_loss_limit: float = 500.0
    max_consecutive_losses: int = 5
    daily_pnl: float = 0.0
    daily_trades: int = 0
    consecutive_losses: int = 0
    last_reset: datetime = field(default_factory=utcnow)

    @property
    def pause_reason(self) -> Optional[str]:
        if self.daily_pnl <= -self.daily_loss_limit:
            return (f"daily LOSS limit reached (Daily PnL ${self.daily_pnl:.2f} "
                    f"<= -${self.daily_loss_limit:.2f})")
        if self.consecutive_losses >= self.max_consecutive_losses:
            return (f"consecutive-loss circuit breaker ({self.consecutive_losses} in a row, "
                    f"limit {self.max_consecutive_losses}); clears at 00:00 UTC")
        return None

    @property
    def can_trade(self) -> bool:
        return self.pause_reason is None

    @property
    def risk_level(self) -> str:
        ratio = max(0.0, -self.daily_pnl) / self.daily_loss_limit if self.daily_loss_limit else 0
        return "HIGH" if ratio >= 0.8 else "MEDIUM" if ratio >= 0.5 else "LOW"

    def record(self, net_pnl: float) -> None:
        self.daily_pnl += net_pnl
        self.daily_trades += 1
        self.consecutive_losses = self.consecutive_losses + 1 if net_pnl < 0 else 0

    def reset_if_new_day(self) -> None:
        now = utcnow()
        if now.date() > self.last_reset.date():
            logger.info("Resetting daily risk metrics")
            self.daily_pnl, self.daily_trades, self.consecutive_losses = 0.0, 0, 0
            self.last_reset = now


def resolve_testnet(dry_run: bool, db_testnet: bool) -> bool:
    env = os.getenv('FUTURES_TESTNET', '').strip().lower()
    if env in ('true', '1', 'yes', 'on'):
        return True
    if env in ('false', '0', 'no', 'off') or not dry_run:
        return False
    return db_testnet


class FuturesTradingEngine:
    def __init__(self, config_manager, db_pool=None, exchange_client=None, risk_manager=None):
        self.config_manager = config_manager
        self.db_pool = db_pool
        self.risk_manager = risk_manager

        # Live needs both switches off. The DB row can only make it safer.
        self.dry_run = resolve_dry_run_env('DRY_RUN', default=True)
        if config_manager.db_dry_run is not False:
            self.dry_run = True

        general = config_manager.get_general()
        self.exchange = general.exchange.lower()
        self.testnet = resolve_testnet(self.dry_run, general.testnet)
        self.exchange_client = exchange_client or PerpClient(self.exchange, self.testnet)
        self._fingerprint: Optional[str] = None

        self.risk_metrics = RiskMetrics()
        self.active_positions: Dict[str, Position] = {}
        self.telegram_alerts = None
        self.trading_paused = False  # set by the Telegram controller
        self.is_running = False
        self._stop = asyncio.Event()
        self._close_lock = asyncio.Lock()

        self.signals: Dict[str, Signal] = {}
        self._signal_day: Optional[date] = None
        self._entries_day: Optional[date] = None
        self._next_decision_try = 0.0
        self._stopped_out: Dict[str, date] = {}  # no re-entry on the day of a stop

        self._history: List[tuple] = []  # (closed_at, net_pnl, fees)
        self._unsaved: List[Trade] = []
        self._missing: Dict[str, int] = defaultdict(int)
        self._untracked: set = set()
        self._stranded: set = set()  # recorded on another exchange or network
        self.allocation_guard = AllocationGuard(db_pool, dry_run=False, module='futures')
        self._last_config_load = 0.0
        self._last_funding_poll = 0.0
        self._last_stop_audit = 0.0
        self._last_market_data = 0.0
        self._last_error: Optional[str] = None
        self._log_state: Dict[str, tuple] = {}
        self.last_reconcile_at: Optional[datetime] = None
        self.last_reconcile_count = 0
        self._apply_config()

    # ------------------------------------------------------------- config

    def _apply_config(self) -> None:
        cm = self.config_manager
        pos, lev, risk = cm.get_position(), cm.get_leverage(), cm.get_risk()
        self.strategy = cm.get_strategy()
        self.symbols = cm.get_pairs().pairs_list
        self.sides = cm.get_pairs().sides

        self.capital_allocation = pos.capital_allocation
        self.max_positions = pos.max_positions
        self.min_trade_size = pos.min_trade_size
        self.atr_sizing_enabled = True
        self.atr_risk_pct = pos.atr_risk_pct
        self.atr_stop_multiplier = self.strategy.stop_atr_multiplier
        self.static_position_pct = pos.max_position_pct
        self.leverage = lev.default_leverage
        self.max_position_usd = min(
            pos.max_position_usd,
            pos.capital_allocation * pos.max_position_pct / 100 * self.leverage)
        self.enforce_isolated_margin = lev.enforce_isolated_margin
        self.telegram_emergency_close_enabled = lev.telegram_emergency_close_enabled
        self.reduce_only_close_when_paused = risk.reduce_only_close_when_paused

        self.risk_metrics.daily_loss_limit = (
            pos.capital_allocation * risk.max_daily_loss_pct / 100
            if risk.max_daily_loss_pct > 0 else risk.max_daily_loss_usd)
        self.risk_metrics.max_consecutive_losses = risk.max_consecutive_losses

    async def _maybe_reload_config(self) -> None:
        if time.monotonic() - self._last_config_load < CONFIG_RELOAD_SECONDS:
            return
        self._last_config_load = time.monotonic()
        try:
            await self.config_manager.reload()
        except Exception as e:
            logger.warning(f"Config reload failed, keeping current settings: {e}")
            return
        self._apply_config()
        if self.risk_manager is not None:
            self.risk_manager.apply_config(self.config_manager.risk_manager_config())

    @property
    def network(self) -> str:
        return 'testnet' if self.testnet else 'mainnet'

    # ---------------------------------------------------------- lifecycle

    async def initialize(self) -> None:
        """Restore state from the DB. The exchange connection is made by run()."""
        creds = self.config_manager.get_api_credentials(self.exchange, self.testnet)
        if creds['api_key']:
            self._fingerprint = f"****{creds['api_key'][-4:]}"
        if not self.dry_run and not self.db_pool:
            raise RuntimeError("live futures trading needs the database to track open positions")
        await self._load_history()
        await self._load_positions()
        try:
            from modules.futures_trading.core.futures_alerts import FuturesTelegramAlerts
            from security.secrets_manager import secrets
            self.telegram_alerts = FuturesTelegramAlerts(
                bot_token=await secrets.get_async('TELEGRAM_BOT_TOKEN', log_access=False),
                chat_id=await secrets.get_async('TELEGRAM_CHAT_ID', log_access=False))
        except Exception as e:
            logger.warning(f"Telegram alerts not available: {e}")
        logger.info(
            f"Futures engine: {self.exchange.upper()} {self.network} "
            f"{'DRY_RUN (paper)' if self.dry_run else 'LIVE'}, capital ${self.capital_allocation:.0f}, "
            f"{len(self.symbols)} pairs, risk {self.atr_risk_pct}%/trade, "
            f"max {self.max_positions} positions")

    async def run(self) -> None:
        self.is_running = True
        self._stop.clear()
        failures = 0
        try:
            while not self._stop.is_set():
                try:
                    await self._cycle()
                    failures, self._last_error = 0, None
                except Exception as e:
                    failures += 1
                    self._last_error = f"{type(e).__name__}: {str(e)[:200]}"
                    # A dead feed is one problem, not one stack trace per cycle.
                    if failures in (1, 5) or failures % 20 == 0:
                        logger.error(f"Cycle failed ({failures} in a row): {self._last_error}",
                                     exc_info=failures == 1)
                delay = min(300, self.strategy.scan_interval_seconds * 2 ** min(failures, 4))
                if failures and self.active_positions and not self.dry_run:
                    delay = min(delay, 60)
                try:
                    await asyncio.wait_for(self._stop.wait(), delay)
                except asyncio.TimeoutError:
                    pass
        finally:
            self.is_running = False
            logger.info("Futures trading engine stopped")

    def request_stop(self) -> None:
        self._stop.set()

    async def shutdown(self) -> None:
        self.request_stop()
        await self._flush_unsaved()
        await self.exchange_client.close()

    async def _cycle(self) -> None:
        self.risk_metrics.reset_if_new_day()
        await self._maybe_reload_config()
        await self._flush_unsaved()
        await self._ensure_connected()
        if not self.dry_run:
            await self._reconcile()
        await self._monitor_positions()
        await self._daily_decision()

    async def _ensure_connected(self) -> None:
        client = self.exchange_client
        if client.connected and (self.dry_run or client.live):
            return
        creds = self.config_manager.get_api_credentials(self.exchange, self.testnet)
        await client.connect(live=not self.dry_run, **creds)
        logger.info(f"Connected to {self.exchange.upper()} "
                    f"({'public market data' if self.dry_run else self.network + ' account'})")
        self._last_stop_audit = 0.0

    # --------------------------------------------------------- monitoring

    async def _monitor_positions(self) -> None:
        held = [s for s, p in self.active_positions.items() if p.is_open]
        prices = await self.exchange_client.get_prices(held or ['BTC/USDT'])
        if prices:
            self._last_market_data = time.monotonic()
        await self._accrue_funding()
        for symbol in held:
            pos = self.active_positions.get(symbol)
            if pos is None:
                continue
            price = prices.get(symbol)
            if price is None:
                self._log_throttled(f'price:{symbol}', logging.WARNING,
                                    f"{symbol}: no fresh price; stop not checked locally", 600)
                continue
            pos.current_price = price
            if pos.stop_loss and pos.side.sign * (price - pos.stop_loss) <= 0:
                await self._close_position(symbol, "SL Hit")
            else:
                await self._save_position(pos)

    async def _accrue_funding(self) -> None:
        """Add funding that settled while a position was open; record the running cost."""
        if time.monotonic() - self._last_funding_poll < FUNDING_POLL_SECONDS:
            return
        self._last_funding_poll = time.monotonic()
        for pos in [p for p in self.active_positions.values() if p.is_open]:
            try:
                await self._settle_funding(pos)
                await self._record_funding_snapshot(pos)
            except Exception as e:
                logger.warning(f"{pos.symbol}: funding update failed: {e}")

    async def _settle_funding(self, pos: Position) -> None:
        since = pos.metadata.get('last_funding_ms') or int(
            pos.opened_at.replace(tzinfo=timezone.utc).timestamp() * 1000)
        price = pos.current_price or pos.entry_price
        for ts, rate in await self.exchange_client.get_funding_events(pos.symbol, since):
            # Longs pay when the rate is positive.
            pos.metadata['funding_usd'] = (pos.metadata.get('funding_usd', 0.0)
                                           - pos.side.sign * rate * pos.size * price)
            pos.metadata['last_funding_ms'] = ts

    async def _record_funding_snapshot(self, pos: Position) -> None:
        """Hourly row for the dashboard's funding forecast; positive = cost."""
        if not self.db_pool:
            return
        rate = await self.exchange_client.get_funding_rate(pos.symbol)
        if rate is None:
            return
        notional = pos.size * (pos.current_price or pos.entry_price)
        async with self.db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO futures_funding_payments (
                    hour_bucket, symbol, side, notional_usd, predicted_usd,
                    realized_usd, exchange, network, source)
                VALUES (date_trunc('hour', NOW()), $1, $2, $3, $4, 0, $5, $6, 'engine')
                ON CONFLICT (hour_bucket, symbol, side, exchange, network, source)
                DO UPDATE SET notional_usd = EXCLUDED.notional_usd,
                              predicted_usd = EXCLUDED.predicted_usd
                """,
                pos.symbol, pos.side.name, notional, pos.side.sign * rate * notional,
                self.exchange, self.network)

    # ----------------------------------------------------- daily decision

    def entry_block_reason(self) -> Optional[str]:
        """Why no new position may be opened now. Exits never consult this."""
        if self.risk_manager is None:
            return "risk manager not wired"
        if self.trading_paused:
            return "paused from Telegram"
        if should_skip_live(False, module='futures', account=self.exchange):
            return "kill switch or module pause is on"
        if self.strategy.entries_suppressed:
            return "futures_strategy.entries_suppressed is set"
        if not self.dry_run and self.config_manager.live_entries_suppressed:
            return "live entries are off (futures_config.entries_suppressed)"
        return self.risk_metrics.pause_reason

    async def _daily_decision(self) -> None:
        today = utcnow().date()
        if self._signal_day != today:
            if time.monotonic() < self._next_decision_try:
                return
            self._next_decision_try = time.monotonic() + DECISION_RETRY_SECONDS
            signals = await self._compute_signals()
            if len(signals) < self.strategy.min_universe:
                self._log_throttled(
                    'universe', logging.WARNING,
                    f"Only {len(signals)} symbols have complete data "
                    f"(need {self.strategy.min_universe}); no decision yet", 1800)
                return
            self.signals, self._signal_day = signals, today
            logger.info("Daily scores: " + ", ".join(
                f"{s.symbol} {s.score:+.2f}"
                for s in sorted(signals.values(), key=lambda s: -abs(s.score))))

        for symbol, pos in list(self.active_positions.items()):
            sig = self.signals.get(symbol)
            if pos.is_open and sig and sig.score * pos.side.sign < 0:
                await self._close_position(symbol, "Signal")

        reason = self.entry_block_reason()
        self._log_transition('entries', reason,
                             f"New entries blocked: {reason}. Open positions are still managed.",
                             "New entries allowed again")
        if reason or self._entries_day == today:
            return
        for sig in sorted(self.signals.values(), key=lambda s: (-abs(s.score), s.symbol)):
            if abs(sig.score) < self.strategy.entry_score or \
                    len(self.active_positions) >= self.max_positions:
                break
            if self.entry_block_reason():
                return
            if sig.symbol in self.symbols and sig.symbol not in self.active_positions \
                    and self._stopped_out.get(sig.symbol) != today:
                side = TradeSide.LONG if sig.score > 0 else TradeSide.SHORT
                await self._open_position(sig.symbol, side, sig)
        self._entries_day = today

    async def _compute_signals(self) -> Dict[str, Signal]:
        from modules.futures_trading.config.futures_config_manager import parse_symbols
        universe = [s for s in dict.fromkeys(self.symbols + parse_symbols(
            self.strategy.signal_universe)) if self.exchange_client.has_market(s)]
        lookbacks = self.strategy.lookbacks
        today_ms = now_ms() // DAY_MS * DAY_MS
        since = today_ms - self.strategy.carry_lookback_days * DAY_MS
        gate = asyncio.Semaphore(FETCH_CONCURRENCY)
        candles: Dict[str, List[list]] = {}
        funding: Dict[str, float] = {}

        async def load(symbol: str) -> None:
            async with gate:
                try:
                    rows = await self.exchange_client.get_closed_daily(symbol, max(lookbacks) + 5)
                    if not rows or rows[-1][0] != today_ms - DAY_MS:
                        logger.info(f"{symbol}: yesterday's candle is not available")
                        return
                    # Settlements in [since, today): one exactly at 00:00 belongs to the new day.
                    events = await self.exchange_client.get_funding_events(
                        symbol, since - 1, today_ms - 1)
                    if events:
                        candles[symbol] = rows
                        funding[symbol] = sum(rate for _, rate in events)
                except Exception as e:
                    logger.warning(f"{symbol}: signal data unavailable: {type(e).__name__}: "
                                   f"{str(e)[:120]}")

        await asyncio.gather(*(load(s) for s in universe))
        return score_universe(candles, funding, lookbacks)

    # -------------------------------------------------------------- entry

    def _calculate_position_size(self, signals) -> float:
        """Notional in USD such that a stop-out loses atr_risk_pct of capital.

        Leverage does not enter: it changes the margin posted, not the loss.
        """
        atr = getattr(signals, 'atr_pct', 0.0) or 0.0
        if self.atr_sizing_enabled and atr > 0:
            notional = (self.capital_allocation * self.atr_risk_pct / 100
                        / (atr * self.atr_stop_multiplier))
        else:
            notional = self.capital_allocation * self.static_position_pct / 100 * self.leverage
        return min(notional, self.max_position_usd)

    def _leverage_for(self, symbol: str, stop_pct: float) -> int:
        """Highest allowed leverage that keeps liquidation well beyond the stop."""
        cap = min(self.leverage, self.risk_manager.resolve_max_leverage(symbol))
        while cap > 1 and stop_pct > 0.7 * (1 / cap - MARGIN_BUFFER):
            cap -= 1
        return cap

    async def _entry_refusal(self, symbol: str, side: TradeSide, notional: float,
                             leverage: int, stop_pct: float) -> Optional[str]:
        if not self.dry_run:
            allowed, why = await entries_allowed('futures', live=True)
            if not allowed:
                return why
        rm = self.risk_manager
        if side.value not in self.sides:
            return f"{side.value} entries are disabled"
        if symbol in self._untracked:
            return "the account holds a position here that this module did not open"
        round_trip = 2 * (self.exchange_client.taker_fee + SLIPPAGE)
        if stop_pct < self.strategy.min_stop_cost_multiple * round_trip:
            return f"stop distance {stop_pct:.2%} is too small against {round_trip:.2%} costs"
        if stop_pct > self.strategy.max_stop_pct / 100:
            return f"stop distance {stop_pct:.1%} exceeds {self.strategy.max_stop_pct:.0f}%"
        for gate in (rm.should_skip_for_symbol(symbol), rm.should_skip_for_cooloff(symbol)):
            if gate.get('skip'):
                return gate['reason']
        if notional < self.min_trade_size:
            return f"size ${notional:.2f} is below the minimum"
        gate = rm.should_skip_for_funding(
            side.name, await self.exchange_client.get_funding_rate(symbol))
        if gate.get('skip'):
            return gate['reason']
        verdict = rm.validate_new_position(
            symbol=symbol, side=side.name, size_usd=notional, leverage=leverage,
            current_positions=[{'notional_value': p.notional_value}
                               for p in self.active_positions.values()],
            available_capital=self.capital_allocation - sum(
                p.notional_value / p.leverage for p in self.active_positions.values()))
        if not verdict.get('allowed'):
            return verdict.get('reason', 'risk manager refused')
        if not self.dry_run:
            allowed, why = await self.allocation_guard.check('futures', notional)
            if not allowed:
                return why
        return None

    async def _open_position(self, symbol: str, side: TradeSide, sig: Signal) -> bool:
        try:
            price = (await self.exchange_client.get_prices([symbol])).get(symbol)
            if not price:
                logger.info(f"{symbol}: entry skipped, no fresh price")
                return False
            stop_pct = sig.atr_pct * self.atr_stop_multiplier
            leverage = self._leverage_for(symbol, stop_pct)
            target = (self._calculate_position_size(sig)
                      * self.risk_manager.resolve_symbol_size_weight(symbol))
            size = self.exchange_client.round_quantity(symbol, target, price)
            refusal = (await self._entry_refusal(symbol, side, size * price, leverage, stop_pct)
                       if size > 0 else f"${target:.2f} is below the exchange minimum order")
        except Exception as e:
            logger.warning(f"{symbol}: entry checks failed, skipping: {e}")
            return False
        if refusal:
            logger.info(f"{symbol} {side.name} not opened: {refusal}")
            return False

        pos = Position(
            symbol=symbol, side=side, entry_price=price, current_price=price, size=size,
            leverage=leverage, is_simulated=self.dry_run,
            stop_loss=price * (1 - side.sign * stop_pct),
            metadata={'state': 'opening', 'strategy': STRATEGY, 'score': round(sig.score, 4),
                      'trend': sig.trend, 'carry': sig.carry, 'stop_pct': stop_pct,
                      'funding_usd': 0.0, 'last_funding_ms': now_ms()})
        self.active_positions[symbol] = pos
        # Persist the intent first: after a crash between the fill and the next
        # save, reconcile finds this row and protects the position.
        if not await self._save_position(pos) and not self.dry_run:
            del self.active_positions[symbol]
            logger.error(f"{symbol}: entry aborted, position could not be recorded")
            return False
        opened = await (self._fill_paper(pos) if self.dry_run else self._fill_live(pos))
        if not opened:
            return False
        logger.info(
            f"✅ Position opened: {symbol} {side.name} {'[PAPER] ' if pos.is_simulated else ''}"
            f"entry: ${pos.entry_price:.6g}, notional: ${pos.notional_value:.2f}, "
            f"leverage: {leverage}x, 🛑 stop loss: ${pos.stop_loss:.6g} ({stop_pct:.1%}), "
            f"score {sig.score:+.2f} (trend {sig.trend:+.2f}, carry {sig.carry:+d})")
        await self._alert(pos)
        return True

    def _activate(self, pos: Position) -> None:
        """Book the fill: fees, stop and liquidation follow the actual entry price."""
        pos.metadata['state'] = 'open'
        pos.metadata['original_size'] = pos.size
        pos.metadata['entry_fee'] = pos.notional_value * self.exchange_client.taker_fee
        pos.stop_loss = pos.entry_price * (1 - pos.side.sign * pos.metadata['stop_pct'])
        if pos.liquidation_price is None:
            pos.liquidation_price = pos.entry_price * (
                1 - pos.side.sign * max(0.0, 1 / pos.leverage - MARGIN_BUFFER))

    async def _fill_paper(self, pos: Position) -> bool:
        pos.entry_price *= 1 + pos.side.sign * SLIPPAGE
        self._activate(pos)
        await self._save_position(pos)
        return True

    async def _fill_live(self, pos: Position) -> bool:
        symbol, side = pos.symbol, pos.side
        order: Optional[Dict] = None
        error: Optional[Exception] = None
        if should_skip_live(self.dry_run, module='futures', account=self.exchange):
            error = OrderRejected("live orders are blocked")
        else:
            try:
                if side is TradeSide.LONG:
                    order = await self.exchange_client.open_long(symbol, pos.size, pos.leverage)
                else:
                    order = await self.exchange_client.open_short(symbol, pos.size, pos.leverage)
            except Exception as e:
                error = e  # a timeout does not mean the order was not filled

        fill, readable = await self._read_position(symbol, expect=error is None)
        if fill is None and error is not None:
            logger.error(f"{symbol}: entry order failed: {error}")
            if readable and surely_not_sent(error):
                await self._drop_position(pos)
            # Otherwise the intent row stays, and reconcile settles it.
            return False
        if fill:
            pos.entry_price, pos.size = fill['entry_price'] or pos.entry_price, fill['size']
            pos.liquidation_price = fill['liquidation_price']
        elif order and order.get('average'):
            pos.entry_price = float(order['average'])
        self._activate(pos)
        await self._save_position(pos)
        return await self._protect(pos)

    async def _protect(self, pos: Position) -> bool:
        """Isolated margin and an exchange-held stop, or the position is closed."""
        symbol, side = pos.symbol, pos.side
        if getattr(self, 'enforce_isolated_margin', True):
            await self._verify_isolated_or_close(symbol, side)
            if symbol not in self.active_positions:
                return False
        if not await self._ensure_stop(pos):
            await self._close_position(symbol, 'stop_placement_failed')
            return False
        if symbol not in self.active_positions:  # closed by the operator meanwhile
            await self.exchange_client.cancel_stop(symbol, pos.metadata.get('stop_id'))
            return False
        return True

    async def _read_position(self, symbol: str, expect: bool) -> tuple:
        """(position or None, whether the exchange answered)."""
        for attempt in range(3):
            try:
                found = await self.exchange_client.get_position(symbol)
            except Exception as e:
                logger.warning(f"{symbol}: position read failed: {e}")
            else:
                if found or not expect or attempt == 2:
                    return found, True
            await asyncio.sleep(1)
        return None, False

    async def _ensure_stop(self, pos: Position) -> bool:
        for attempt in range(3):
            try:
                pos.metadata['stop_id'] = await self.exchange_client.place_stop(
                    pos.symbol, pos.side is TradeSide.LONG, pos.stop_loss)
                await self._save_position(pos)
                return True
            except Exception as e:
                logger.error(f"{pos.symbol}: placing the exchange stop failed "
                             f"(attempt {attempt + 1}/3): {e}")
                await asyncio.sleep(1)
        return False

    async def _verify_isolated_or_close(self, symbol: str, side: TradeSide) -> None:
        """Read the margin mode back after a fill and close a cross-margin position."""
        try:
            pos = await self.exchange_client.get_position(symbol)
        except Exception as e:
            logger.warning(f"{symbol}: margin mode could not be verified: {e}")
            return
        margin = (pos or {}).get('margin_type')
        if margin is None or str(margin).upper() == 'ISOLATED':
            return
        logger.error(f"{symbol}: {side.name} fill is on {margin} margin, isolated is required; closing")
        await self._close_position(symbol, "fut_rm_07_cross_margin_detected")
        if getattr(self, 'telegram_emergency_close_enabled', False) and self.telegram_alerts:
            await self.telegram_alerts.send_custom_alert(
                "Futures emergency close", f"{symbol} {side.name}: filled on {margin} margin")

    # --------------------------------------------------------------- exit

    async def _close_position(self, symbol: str, reason: str) -> bool:
        """Close at market. False means the position is still open."""
        async with self._close_lock:
            pos = self.active_positions.get(symbol)
            if pos is None or not pos.is_open:
                return False
            if pos.is_simulated:
                return await self._close_paper(pos, reason)
            return await self._close_live(pos, reason)

    async def _close_paper(self, pos: Position, reason: str) -> bool:
        price = None
        try:
            price = (await self.exchange_client.get_prices([pos.symbol])).get(pos.symbol)
        except Exception as e:
            logger.warning(f"{pos.symbol}: closing at the last known price: {e}")
        price = price or pos.current_price
        slip = STOP_SLIPPAGE if reason == "SL Hit" else SLIPPAGE
        price *= 1 - pos.side.sign * slip
        await self._book_close(pos, price, price * pos.size * self.exchange_client.taker_fee, reason)
        return True

    async def _close_live(self, pos: Position, reason: str) -> bool:
        symbol, is_long = pos.symbol, pos.side is TradeSide.LONG
        if should_skip_live(self.dry_run, module='futures', account=self.exchange) \
                and not self.reduce_only_close_when_paused and reason != 'manual_close':
            self._log_throttled(
                f'close:{symbol}', logging.ERROR,
                f"{symbol}: {reason} close is blocked by pause/kill switch and "
                f"reduce_only_close_when_paused=false; the exchange stop remains", 600)
            return False
        for _ in range(3):
            try:
                order = await self.exchange_client.close_market(symbol, is_long, pos.size)
                filled = min(float(order.get('filled') or 0), pos.size)
                price = float(order.get('average') or 0) or pos.current_price
                pos.metadata['closed_qty'] = pos.metadata.get('closed_qty', 0.0) + filled
                pos.metadata['closed_value'] = pos.metadata.get('closed_value', 0.0) + filled * price
            except Exception as e:
                # Usually: the exchange stop got there first.
                logger.warning(f"{symbol}: close order failed: {e}")
            left, readable = await self._read_position(symbol, expect=False)
            if not readable:
                break
            if left is None:
                await self._book_exchange_close(pos, reason)
                return True
            pos.size = left['size']
        logger.error(f"{symbol}: still open on the exchange after a {reason} close; will retry")
        await self._save_position(pos)
        return False

    async def _book_exchange_close(self, pos: Position, reason: str) -> None:
        """The exchange position is gone: book it at the price it really got."""
        is_long = pos.side is TradeSide.LONG
        opened_ms = int(pos.opened_at.replace(tzinfo=timezone.utc).timestamp() * 1000)
        fill = None
        try:
            # Both exchanges return only the 7 days after `since`.
            fill = await self.exchange_client.closing_fill(
                pos.symbol, is_long, max(opened_ms, now_ms() - 6 * DAY_MS))
        except Exception as e:
            logger.warning(f"{pos.symbol}: closing fills unavailable: {e}")
        size = pos.metadata.get('original_size', pos.size)
        qty = pos.metadata.get('closed_qty', 0.0)
        if fill:
            price, fee = fill['price'], fill['fee']
        else:
            price = pos.metadata['closed_value'] / qty if qty else pos.current_price
            fee = 0.0
        if reason == "closed_on_exchange" and pos.stop_loss and \
                abs(price / pos.stop_loss - 1) < 0.02:
            reason = "SL Hit"
        await self.exchange_client.cancel_stop(pos.symbol, pos.metadata.get('stop_id'))
        await self._book_close(pos, price, fee or price * size * self.exchange_client.taker_fee, reason)

    async def _book_close(self, pos: Position, price: float, exit_fee: float, reason: str) -> None:
        if pos.metadata.get('last_funding_ms'):
            try:
                await self._settle_funding(pos)
            except Exception as e:
                logger.warning(f"{pos.symbol}: final funding not included: {e}")
        size = pos.metadata.get('original_size', pos.size)
        trade = Trade(
            trade_id=pos.position_id, symbol=pos.symbol, side=pos.side,
            entry_price=pos.entry_price, exit_price=price, size=size, leverage=pos.leverage,
            gross_pnl=pos.side.sign * (price - pos.entry_price) * size,
            fees=pos.metadata.get('entry_fee', 0.0) + exit_fee,
            funding=pos.metadata.get('funding_usd', 0.0),
            opened_at=pos.opened_at, closed_at=utcnow(), close_reason=reason,
            is_simulated=pos.is_simulated,
            metadata={k: pos.metadata.get(k) for k in
                      ('strategy', 'score', 'trend', 'carry', 'stop_pct')})
        self.active_positions.pop(pos.symbol, None)
        self._missing.pop(pos.symbol, None)
        if reason != 'Signal':
            self._stopped_out[pos.symbol] = trade.closed_at.date()
        self._history.append((trade.closed_at, trade.net_pnl, trade.fees))
        self.risk_metrics.record(trade.net_pnl)
        if self.risk_manager is not None:
            self.risk_manager.update_on_trade_close(trade.net_pnl, pos.symbol)
        self._unsaved.append(trade)
        await self._flush_unsaved()
        logger.info(
            f"✅ Position closed: {pos.symbol} {pos.side.name} "
            f"{'[PAPER] ' if pos.is_simulated else ''}reason: {reason}, "
            f"exit price: ${price:.6g}, gross ${trade.gross_pnl:+.2f}, fees: ${trade.fees:.2f}, "
            f"funding ${trade.funding:+.2f}, net pnl: ${trade.net_pnl:+.2f}")
        await self._alert(pos, trade)

    async def close_all_positions(self) -> int:
        """Close everything; returns how many positions were actually closed."""
        results = [await self._close_position(s, "manual_close") for s in list(self.active_positions)]
        return sum(results)

    # ---------------------------------------------------- live reconcile

    async def _reconcile(self) -> None:
        """Match tracked live positions with the account."""
        on_exchange = await self.exchange_client.positions()
        first = self.last_reconcile_at is None
        recovered: List[Position] = []
        async with self._close_lock:
            for symbol, pos in list(self.active_positions.items()):
                row = on_exchange.get(symbol)
                if row and row['side'] == pos.side.name:
                    self._missing.pop(symbol, None)
                    pos.size = row['size']
                    pos.liquidation_price = row['liquidation_price'] or pos.liquidation_price
                    if not pos.is_open:
                        logger.warning(f"{symbol}: recovered a fill from before the restart")
                        pos.entry_price = row['entry_price'] or pos.entry_price
                        self._activate(pos)
                        recovered.append(pos)
                    continue
                self._missing[symbol] += 1
                if self._missing[symbol] < 2:
                    continue
                if not pos.is_open:
                    logger.warning(f"{symbol}: recorded entry was never filled; dropping it")
                    await self._drop_position(pos)
                else:
                    await self._book_exchange_close(pos, "closed_on_exchange")
        for pos in recovered:
            await self._protect(pos)

        untracked = (set(on_exchange) - set(self.active_positions)) | self._stranded
        if untracked - self._untracked:
            logger.error(f"Account holds positions this module did not open: {sorted(untracked)}. "
                         "They are not managed here and block new entries in those symbols.")
        self._untracked = untracked

        if time.monotonic() - self._last_stop_audit >= STOP_AUDIT_SECONDS:
            self._last_stop_audit = time.monotonic()
            for pos in [p for p in self.active_positions.values() if p.is_open]:
                if not await self.exchange_client.has_stop(pos.symbol):
                    logger.error(f"{pos.symbol}: exchange stop is missing; placing it again")
                    await self._ensure_stop(pos)

        self.last_reconcile_at = utcnow()
        self.last_reconcile_count = len(self.active_positions)
        if first:
            self._report_restart_capacity()

    def _report_restart_capacity(self) -> None:
        # The dashboard reads these two lines from the log tail.
        logger.info(f"📊 Position reconcile: {self.last_reconcile_count} seeded, 0 flat-filtered, "
                    f"last_reconcile_at={self.last_reconcile_at.isoformat()}")
        if self.risk_manager is None:
            return
        cap = self.risk_manager.check_reconciled_capacity(list(self.active_positions))
        if cap['over_cap']:
            logger.error(f"🚨 RESTART OVER-CAP: reconciled {cap['count']} positions but "
                         f"max_positions={cap['max_positions']}. No new entries until it drops.")
        elif cap['at_cap']:
            logger.warning(f"⚠️ RESTART AT-CAP: reconciled {cap['count']}/{cap['max_positions']} "
                           "positions. No room for new entries.")

    # -------------------------------------------------------- persistence

    async def _save_position(self, pos: Position) -> bool:
        if not self.db_pool or self.active_positions.get(pos.symbol) is not pos:
            return False
        meta = {**pos.metadata, 'liquidation_price': pos.liquidation_price}
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO futures_positions (
                        id, symbol, side, entry_price, current_price, size, notional_value,
                        leverage, stop_loss, unrealized_pnl, unrealized_pnl_pct, is_simulated,
                        exchange, network, opened_at, last_updated, metadata)
                    VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14,
                            $15, NOW(), $16::jsonb)
                    ON CONFLICT (symbol) DO UPDATE SET
                        id = EXCLUDED.id, side = EXCLUDED.side, entry_price = EXCLUDED.entry_price,
                        current_price = EXCLUDED.current_price, size = EXCLUDED.size,
                        notional_value = EXCLUDED.notional_value, leverage = EXCLUDED.leverage,
                        stop_loss = EXCLUDED.stop_loss, unrealized_pnl = EXCLUDED.unrealized_pnl,
                        unrealized_pnl_pct = EXCLUDED.unrealized_pnl_pct,
                        is_simulated = EXCLUDED.is_simulated, exchange = EXCLUDED.exchange,
                        network = EXCLUDED.network, opened_at = EXCLUDED.opened_at,
                        last_updated = NOW(), metadata = EXCLUDED.metadata
                    """,
                    pos.position_id, pos.symbol, pos.side.value, pos.entry_price,
                    pos.current_price, pos.size, pos.notional_value, pos.leverage, pos.stop_loss,
                    pos.unrealized_pnl, pos.unrealized_pnl_pct, pos.is_simulated,
                    self.exchange, self.network, pos.opened_at, json.dumps(meta))
            return True
        except Exception as e:
            self._log_throttled('save_position', logging.ERROR,
                                f"Saving {pos.symbol} position failed: {e}", 300)
            return False

    async def _drop_position(self, pos: Position) -> None:
        self.active_positions.pop(pos.symbol, None)
        self._missing.pop(pos.symbol, None)
        if self.db_pool:
            async with self.db_pool.acquire() as conn:
                await conn.execute("DELETE FROM futures_positions WHERE id = $1::uuid", pos.position_id)

    async def _load_positions(self) -> None:
        if not self.db_pool:
            return
        async with self.db_pool.acquire() as conn:
            await conn.execute("DELETE FROM futures_positions p USING futures_trades t WHERE t.id = p.id")
            rows = await conn.fetch("SELECT * FROM futures_positions ORDER BY opened_at")
            if not self.dry_run:
                await conn.execute("DELETE FROM futures_positions WHERE is_simulated")
        for r in rows:
            if r['is_simulated'] != self.dry_run:
                if not r['is_simulated']:
                    logger.error(
                        f"{r['symbol']}: a LIVE position is on record but the module is in DRY_RUN. "
                        "It is not managed; only its exchange stop protects it.")
                    self._untracked.add(r['symbol'])
                continue
            if not r['is_simulated'] and (r['exchange'], r['network']) != (self.exchange, self.network):
                # Matching it with this account would book it as closed.
                logger.error(
                    f"{r['symbol']}: a LIVE position is on record at {r['exchange']} {r['network']}, "
                    f"but the module now trades {self.exchange} {self.network}. It is not managed; "
                    "only its exchange stop protects it.")
                self._stranded.add(r['symbol'])
                self._untracked.add(r['symbol'])
                continue
            meta = json.loads(r['metadata']) if isinstance(r['metadata'], str) else dict(r['metadata'] or {})
            if self.dry_run and meta.get('state') != 'open':
                continue
            liq = meta.pop('liquidation_price', None)
            self.active_positions[r['symbol']] = Position(
                symbol=r['symbol'], side=TradeSide(r['side']), entry_price=float(r['entry_price']),
                size=float(r['size']), leverage=r['leverage'], is_simulated=r['is_simulated'],
                stop_loss=float(r['stop_loss']) if r['stop_loss'] else None,
                current_price=float(r['current_price'] or r['entry_price']),
                liquidation_price=liq, opened_at=r['opened_at'],
                position_id=str(r['id']), metadata=meta)
        if self.dry_run:
            self.last_reconcile_at = utcnow()
            self.last_reconcile_count = len(self.active_positions)
            self._report_restart_capacity()

    async def _load_history(self) -> None:
        if not self.db_pool:
            return
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT symbol, exit_time, exit_reason, net_pnl, fees,
                       metadata->>'strategy' AS strategy
                FROM futures_trades
                WHERE is_simulated = $1 AND exchange = $2 AND network = $3
                  AND COALESCE(metadata->>'excluded', 'false') <> 'true'
                ORDER BY exit_time
                """, self.dry_run, self.exchange, self.network)
        today = utcnow().date()
        by_symbol: Dict[str, List[float]] = defaultdict(list)
        for r in rows:
            net = float(r['net_pnl'])
            self._history.append((r['exit_time'], net, float(r['fees'])))
            if r['exit_time'].date() == today:
                self.risk_metrics.record(net)
                if r['exit_reason'] != 'Signal':
                    self._stopped_out[r['symbol']] = today
            # Results of the retired intraday strategy say nothing about this one.
            if r['strategy'] == STRATEGY:
                by_symbol[r['symbol']].append(net)
        if self.risk_manager is not None:
            for symbol, pnls in by_symbol.items():
                self.risk_manager.seed_symbol_history(symbol, pnls)

    async def _flush_unsaved(self) -> None:
        """Write closed trades. A trade stays queued until the DB accepts it."""
        while self._unsaved and self.db_pool:
            t = self._unsaved[0]
            try:
                async with self.db_pool.acquire() as conn, conn.transaction():
                    await conn.execute(
                        """
                        INSERT INTO futures_trades (
                            id, symbol, side, entry_price, exit_price, size, notional_value,
                            leverage, pnl, pnl_pct, fees, net_pnl, exit_reason, entry_time,
                            exit_time, duration_seconds, is_simulated, exchange, network, metadata)
                        VALUES ($1::uuid, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14,
                                $15, $16, $17, $18, $19, $20::jsonb)
                        ON CONFLICT (id) DO NOTHING
                        """,
                        t.trade_id, t.symbol, t.side.value, t.entry_price, t.exit_price, t.size,
                        t.notional_value, t.leverage, t.gross_pnl, t.pnl_pct, t.fees, t.net_pnl,
                        t.close_reason[:50], t.opened_at, t.closed_at,
                        int((t.closed_at - t.opened_at).total_seconds()), t.is_simulated,
                        self.exchange, self.network,
                        json.dumps({**t.metadata, 'funding_usd': t.funding, 'accounting': 'v2'}))
                    await conn.execute(
                        "DELETE FROM futures_positions WHERE id = $1::uuid", t.trade_id)
            except Exception as e:
                self._log_throttled('save_trade', logging.ERROR,
                                    f"Saving {len(self._unsaved)} closed trade(s) failed, "
                                    f"will retry: {e}", 300)
                return
            self._unsaved.pop(0)

    # ----------------------------------------------- logging and alerts

    def _log_throttled(self, key: str, level: int, message: str, seconds: float) -> None:
        last = self._log_state.get(key, (None, -math.inf))[1]
        if time.monotonic() - last >= seconds:
            self._log_state[key] = (None, time.monotonic())
            logger.log(level, message)

    def _log_transition(self, key: str, state: Optional[str], on: str, off: str) -> None:
        # Numbers inside the reason change every trade; the words do not.
        state_key = state.split('(')[0] if state else None
        previous = self._log_state.get(key, (None, 0))[0]
        if state_key != previous:
            logger.log(logging.WARNING if state_key else logging.INFO, on if state_key else off)
        self._log_state[key] = (state_key, 0)

    async def _alert(self, pos: Position, trade: Optional[Trade] = None) -> None:
        if not (self.telegram_alerts and self.telegram_alerts.enabled):
            return
        try:
            if trade:
                await self.telegram_alerts.send_exit(trade, self.exchange)
            else:
                await self.telegram_alerts.send_entry(pos, self.exchange)
        except Exception as e:
            logger.warning(f"Telegram alert failed: {e}")

    # -------------------------------------------------------------- status

    def _performance(self) -> Dict[str, float]:
        nets = [n for _, n, _ in self._history]
        wins, losses = [n for n in nets if n > 0], [n for n in nets if n < 0]
        equity = peak = self.capital_allocation
        drawdown = drawdown_pct = 0.0
        for n in nets:
            equity += n
            peak = max(peak, equity)
            drawdown = max(drawdown, peak - equity)
            drawdown_pct = max(drawdown_pct, (peak - equity) / peak * 100)
        sharpe = sortino = 0.0
        if nets:
            daily: Dict[date, float] = defaultdict(float)
            for at, n, _ in self._history:
                daily[at.date()] += n
            first, last = min(daily), max(daily)
            series = [daily.get(first + timedelta(days=i), 0.0)
                      for i in range((last - first).days + 1)]
            if len(series) >= 30:  # fewer days say nothing about risk-adjusted return
                mean = sum(series) / len(series)
                std = math.sqrt(sum((x - mean) ** 2 for x in series) / len(series))
                down = math.sqrt(sum(min(x, 0.0) ** 2 for x in series) / len(series))
                sharpe = mean / std * math.sqrt(365) if std else 0.0
                sortino = mean / down * math.sqrt(365) if down else 0.0
        return {
            'trades': len(nets), 'wins': len(wins), 'losses': len(nets) - len(wins),
            'net': sum(nets), 'fees': sum(f for _, _, f in self._history),
            'profit_factor': sum(wins) / -sum(losses) if losses else 0.0,
            'avg_win': sum(wins) / len(wins) if wins else 0.0,
            'avg_loss': sum(losses) / len(losses) if losses else 0.0,
            'best': max(nets, default=0.0), 'worst': min(nets, default=0.0),
            'max_drawdown': drawdown, 'max_drawdown_pct': drawdown_pct,
            'sharpe': sharpe, 'sortino': sortino,
        }

    async def get_stats(self) -> Dict:
        p = self._performance()
        positions = list(self.active_positions.values())
        return {
            'mode': 'DRY_RUN' if self.dry_run else 'LIVE',
            'network': self.network.upper(),
            'exchange': self.exchange.upper(),
            'strategy': STRATEGY,
            'leverage': f"{self.leverage}x",
            'total_trades': p['trades'],
            'winning_trades': p['wins'],
            'losing_trades': p['losses'],
            'win_rate': f"{p['wins'] / p['trades'] * 100 if p['trades'] else 0:.1f}%",
            'total_pnl': f"${p['net']:.2f}",
            'net_pnl': f"${p['net']:.2f}",
            'total_fees': f"${p['fees']:.2f}",
            'unrealized_pnl': f"${sum(x.unrealized_pnl for x in positions):.2f}",
            'daily_pnl': f"${self.risk_metrics.daily_pnl:.2f}",
            'daily_trades': self.risk_metrics.daily_trades,
            'risk_level': self.risk_metrics.risk_level,
            'sharpe_ratio': round(p['sharpe'], 2),
            'sortino_ratio': round(p['sortino'], 2),
            'profit_factor': round(p['profit_factor'], 2),
            'max_drawdown': f"${p['max_drawdown']:.2f}",
            'max_drawdown_pct': f"{p['max_drawdown_pct']:.1f}%",
            'avg_win': f"${p['avg_win']:.2f}",
            'avg_loss': f"${p['avg_loss']:.2f}",
            'best_trade': f"${p['best']:.2f}",
            'worst_trade': f"${p['worst']:.2f}",
            'active_positions': len(positions),
            'entry_block_reason': self.entry_block_reason(),
            'signal_day': self._signal_day.isoformat() if self._signal_day else None,
            'signals': {s: round(x.score, 3) for s, x in self.signals.items()},
            'positions': [{
                'symbol': x.symbol, 'side': x.side.value, 'entry': x.entry_price,
                'current': x.current_price, 'pnl_pct': f"{x.unrealized_pnl_pct:.2f}%",
                'pnl_usd': f"${x.unrealized_pnl:.2f}"} for x in positions],
        }

    def positions_payload(self) -> List[Dict]:
        return [{
            'position_id': p.position_id, 'symbol': s, 'side': p.side.value,
            'entry_price': p.entry_price, 'current_price': p.current_price, 'size': p.size,
            'original_size': p.metadata.get('original_size', p.size),
            'notional_value': p.notional_value, 'leverage': p.leverage,
            'stop_loss': p.stop_loss, 'take_profit': None, 'tp_levels': [],
            'trailing_stop': None, 'trailing_stop_price': None,
            'liquidation_price': p.liquidation_price, 'unrealized_pnl': p.unrealized_pnl,
            'unrealized_pnl_pct': p.unrealized_pnl_pct, 'opened_at': p.opened_at.isoformat(),
            'is_simulated': p.is_simulated, 'score': p.metadata.get('score'),
            'funding_usd': p.metadata.get('funding_usd', 0.0),
            'exchange_stop': bool(p.metadata.get('stop_id')),
        } for s, p in self.active_positions.items()]

    async def get_health(self) -> Dict:
        fresh = self._last_market_data and time.monotonic() - self._last_market_data < 600
        return {
            'status': 'healthy' if self.is_running and fresh else 'degraded',
            'engine_running': self.is_running,
            'exchange_connected': bool(fresh),
            'last_error': self._last_error,
            'dry_run': self.dry_run,
            'testnet': self.testnet,
            'exchange': self.exchange,
            'network': self.network,
            'api_key_secret_name':
                f"{self.exchange.upper()}_{'TESTNET_' if self.testnet else ''}API_KEY",
            'api_key_fingerprint': self._fingerprint,
            'risk_can_trade': self.risk_metrics.can_trade,
            'active_positions': len(self.active_positions),
            'daily_pnl': self.risk_metrics.daily_pnl,
            'daily_loss_limit': self.risk_metrics.daily_loss_limit,
            'consecutive_losses': self.risk_metrics.consecutive_losses,
        }
