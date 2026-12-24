"""AI sentiment engine: one LLM verdict on market news, traded on perpetuals.

Every `analysis_interval` minutes the latest headlines are scored. A score past
`confidence_threshold` can open one position in `ai_symbols`, if the price tape
does not contradict it. Positions leave on take-profit, stop-loss, time limit or
a strong opposite score, and survive restarts. Paper and live share the code and
differ only in how an order is filled; each position remembers which it is.

Entries need `direct_trading`. LIVE entries additionally need DRY_RUN off in the
environment, ai_config.dry_run=false, exchange credentials and an approval from
the RiskManager. Timestamps are naive UTC, matching the TIMESTAMP columns.
"""
import asyncio
import json
import logging
import math
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.dry_run import is_global_kill_switch, is_module_paused, resolve_dry_run_env, should_skip_live
from modules.ai_analysis.ai_alerts import AITelegramAlerts, AITradeAlert
from modules.ai_analysis.core.ai_provider import AnalysisError, SentimentAnalyst, Verdict
from modules.ai_analysis.core.confirmation_signal import ConfirmationParams, evaluate_confirmation
from modules.ai_analysis.core.news import fetch_headlines
from modules.ai_analysis.core.prompt_bandit import PromptBandit
from modules.futures_trading.exchanges.perp_client import DAY_MS, PerpClient, surely_not_sent

logger = logging.getLogger("SentimentEngine")

SLIPPAGE = 0.0002
STOP_SLIPPAGE = 0.0010
MAX_LEVERAGE = 3
MONITOR_SECONDS = 30
RECONCILE_SECONDS = 120
FUNDING_SECONDS = 900
CONNECT_RETRY_SECONDS = 60
VERDICT_REUSE = timedelta(hours=2)
CALL_LOG_DAYS = 60


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def now_ms() -> int:
    return int(time.time() * 1000)


# ----------------------------------------------------------------- settings

def _bool(v: str) -> bool:
    text = str(v).strip().lower()
    if text in ('true', '1', 'yes', 'on'):
        return True
    if text in ('false', '0', 'no', 'off'):
        return False
    raise ValueError(v)


def _number(low: float, high: float, cast=float) -> Callable:
    def parse(v):
        x = float(v)
        if not math.isfinite(x):
            raise ValueError(v)
        return cast(max(low, min(high, x)))
    return parse


def _choice(*allowed: str) -> Callable:
    def parse(v):
        text = str(v).strip().lower()
        if text not in allowed:
            raise ValueError(v)
        return text
    return parse


def _threshold(v) -> float:
    x = float(v)  # the dashboard has stored both 0.35 and 35
    return _number(0.05, 1.0)(x / 100 if x > 1 else x)


def _symbols(v) -> Tuple[str, ...]:
    names = [s.strip().upper().split('/')[0].removesuffix('USDT') for s in str(v).split(',')]
    names = tuple(dict.fromkeys(n for n in names if n))
    if not names:
        raise ValueError(v)
    return names


def _text(v) -> str:
    if not str(v or '').strip():
        raise ValueError(v)
    return str(v).strip()


@dataclass
class Settings:
    """ai_config rows. A bad value keeps the previous one."""
    dry_run: bool = True
    direct_trading: bool = False
    ai_provider: str = 'openai'
    claude_model: str = ''
    openai_model: str = ''
    daily_budget_usd: float = 2.0
    analysis_interval: int = 15
    confidence_threshold: float = 0.35
    trade_amount_usd: float = 50.0
    ai_trade_amount_max_usd: float = 1000.0
    leverage: int = MAX_LEVERAGE
    futures_exchange: str = 'binance'
    take_profit_pct: float = 5.0
    stop_loss_pct: float = 2.0
    max_hold_hours: float = 48.0
    trade_cooldown: float = 60.0
    ai_symbols: Tuple[str, ...] = ('BTC', 'ETH', 'SOL')
    ai_max_positions: int = 3
    ai_max_positions_per_signal: int = 1
    ai_reversal_min_score: float = 0.5
    daily_loss_breaker_pct: float = 5.0
    daily_loss_limit: float = 0.0
    max_daily_trades: int = 10
    quorum_required: bool = False
    quorum_max_disagreement: float = 0.4
    bandit_enabled: bool = False
    bandit_epsilon: float = 0.1
    ai_confirmation_signal_enabled: bool = True
    ai_confirmation_min_confidence: float = 0.45
    ai_confirmation_momentum_weight: float = 0.5
    ai_confirmation_max_opposing_momentum: float = 0.3

    @property
    def amount(self) -> float:
        return min(self.trade_amount_usd, self.ai_trade_amount_max_usd)

    @property
    def loss_limit(self) -> float:
        """Realised loss in one UTC day after which nothing more is opened, USD."""
        by_pct = self.amount * self.ai_max_positions * self.daily_loss_breaker_pct / 100
        return min(by_pct, self.daily_loss_limit) if self.daily_loss_limit > 0 else by_pct

    def update(self, rows: Dict[str, str]) -> List[str]:
        """Apply rows; returns a description of each change."""
        changes = []
        for key, raw in rows.items():
            parse = PARSERS.get(key)
            if parse is None:
                continue
            try:
                value = parse(raw)
            except (TypeError, ValueError):
                if (key, raw) not in self._rejected:
                    self._rejected.add((key, raw))
                    logger.warning(f"ai_config.{key}: invalid value ignored, "
                                   f"keeping {getattr(self, key)!r}")
                continue
            if value != getattr(self, key):
                setattr(self, key, value)
                changes.append(f"{key}={value}")
        return changes

    _rejected: set = field(default_factory=set, repr=False)


PARSERS: Dict[str, Callable] = {
    'dry_run': _bool, 'direct_trading': _bool,
    'ai_provider': lambda v: {'claude': 'anthropic'}.get(
        c := _choice('openai', 'claude', 'anthropic', 'both')(v), c),
    'claude_model': _text, 'openai_model': _text,
    'daily_budget_usd': _number(0, 1000),
    'analysis_interval': _number(5, 240, int),
    'confidence_threshold': _threshold,
    'trade_amount_usd': _number(1, 100_000),
    'ai_trade_amount_max_usd': _number(1, 100_000),
    'leverage': _number(1, MAX_LEVERAGE, int),
    'futures_exchange': _choice('binance', 'bybit'),
    'take_profit_pct': _number(0.3, 100),
    'stop_loss_pct': lambda v: _number(0.3, 25)(abs(float(v))),  # stored with either sign
    'max_hold_hours': _number(0.5, 720),
    'trade_cooldown': _number(0, 10_080),
    'ai_symbols': _symbols,
    'ai_max_positions': _number(1, 50, int),
    'ai_max_positions_per_signal': _number(0, 50, int),
    'ai_reversal_min_score': _number(0, 1),
    'daily_loss_breaker_pct': _number(0.1, 100),
    'daily_loss_limit': _number(0, 1_000_000),
    'max_daily_trades': _number(1, 200, int),
    'quorum_required': _bool, 'quorum_max_disagreement': _number(0, 2),
    'bandit_enabled': _bool, 'bandit_epsilon': _number(0, 0.5),
    'ai_confirmation_signal_enabled': _bool,
    'ai_confirmation_min_confidence': _number(0, 1),
    'ai_confirmation_momentum_weight': _number(0, 1),
    'ai_confirmation_max_opposing_momentum': _number(0, 1),
}


@dataclass
class Position:
    trade_id: str
    symbol: str                       # 'BTC'
    side: str                         # 'buy' (long) or 'sell' (short)
    entry_price: float
    amount: float
    entry_time: datetime
    is_simulated: bool
    score: float = 0.0
    last_price: float = 0.0
    # state ('opening' until filled), entry_fee, funding_usd, last_funding_ms, stop_id
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def pair(self) -> str:
        return f"{self.symbol}/USDT"

    @property
    def is_long(self) -> bool:
        return self.side == 'buy'

    @property
    def sign(self) -> int:
        return 1 if self.is_long else -1

    @property
    def is_open(self) -> bool:
        return self.metadata.get('state', 'open') == 'open'

    @property
    def entry_usd(self) -> float:
        return self.entry_price * self.amount

    @property
    def hours_held(self) -> float:
        return (utcnow() - self.entry_time).total_seconds() / 3600

    def move_pct(self, price: float) -> float:
        """Price move in the position's favour, %."""
        return self.sign * (price / self.entry_price - 1) * 100

    def net_pnl(self, price: float, exit_fee: float = 0.0) -> float:
        return (self.sign * (price - self.entry_price) * self.amount
                - self.metadata.get('entry_fee', 0.0) - exit_fee
                + self.metadata.get('funding_usd', 0.0))


class SentimentEngine:
    def __init__(self, db_pool, analyst: SentimentAnalyst, exchange: Optional[PerpClient] = None,
                 risk_manager=None, credentials: Optional[Callable] = None):
        self.db_pool = db_pool
        self.analyst = analyst
        self.exchange = exchange
        self.risk_manager = risk_manager
        self.credentials = credentials      # async (exchange name) -> (key, secret)
        self.settings = Settings()
        self.telegram_alerts = AITelegramAlerts()
        self.bandit = PromptBandit()
        self.active_positions: Dict[str, Position] = {}  # by trade_id
        self.last_error: Optional[str] = None

        self._stop = asyncio.Event()
        self._book_lock = asyncio.Lock()
        self._next_connect = 0.0
        self._last_reconcile = 0.0
        self._missing: Counter = Counter()
        self._cooldowns: Dict[str, datetime] = {}
        self._throttle: Dict[str, float] = {}

        self._verdict: Optional[Verdict] = None
        self._verdict_headlines: frozenset = frozenset()
        self._verdict_at: Optional[datetime] = None
        self._verdict_opened = 0
        self._verdict_template: Optional[str] = None
        self._last_quorum_outcome: Optional[Dict] = None

        self._cycle = 0
        self._trades_opened = 0
        self._last_tick_at: Optional[datetime] = None
        self._last_signal_at: Optional[datetime] = None
        self._last_skip_reason: Optional[str] = None
        self._skip_reasons: Counter = Counter()
        self._signal_quality: Dict[str, Any] = {}
        self._last_daily_job: Optional[datetime] = None

    # -------------------------------------------------------- lifecycle

    @property
    def dry_run(self) -> bool:
        return resolve_dry_run_env() or self.settings.dry_run

    async def initialize(self) -> None:
        await self._load_settings(first=True)
        await self._load_positions()
        await self._load_history()
        logger.info(f"Engine ready: {'PAPER' if self.dry_run else 'LIVE'}, "
                    f"direct_trading={self.settings.direct_trading}, "
                    f"providers={self.analyst.providers or 'none'}, "
                    f"open positions={len(self.active_positions)}")

    async def run(self) -> None:
        monitor = asyncio.create_task(self._monitor_loop())
        try:
            while not self._stop.is_set():
                delay = self.settings.analysis_interval * 60
                try:
                    await self._analysis_cycle()
                    self.last_error = None
                except Exception as e:
                    self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
                    logger.error(f"Analysis cycle failed: {self.last_error}", exc_info=True)
                    delay = 60
                await self._sleep(delay)
        finally:
            # Let a fill or a booking in progress finish.
            self._stop.set()
            await asyncio.wait({monitor}, timeout=3)
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)

    def request_stop(self) -> None:
        self._stop.set()

    async def settle(self) -> None:
        """Wait until no order or booking is in progress."""
        async with self._book_lock:
            pass

    async def close(self) -> None:
        """Release connections. Open positions stay open and are restored on start."""
        if self.active_positions:
            logger.info(f"Keeping {len(self.active_positions)} open position(s)")
        await self.analyst.close()
        if self.exchange:
            await self.exchange.close()

    async def _sleep(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._stop.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    # --------------------------------------------------------- settings

    async def _load_settings(self, first: bool = False) -> None:
        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT key, value FROM config_settings WHERE config_type = 'ai_config'")
        except Exception as e:
            if first:
                raise
            logger.warning(f"Settings not refreshed: {e}")
            return
        changes = self.settings.update({r['key']: r['value'] for r in rows})
        if changes:
            logger.info(f"Settings: {', '.join(changes)}")
        s = self.settings
        if s.claude_model:
            self.analyst.models['anthropic'] = s.claude_model
        if s.openai_model:
            self.analyst.models['openai'] = s.openai_model
        self.analyst.daily_budget_usd = s.daily_budget_usd
        self.bandit.epsilon = s.bandit_epsilon

    async def _ensure_exchange(self) -> bool:
        """Connect market data, and the trading client when anything live needs it."""
        live = not self.dry_run or any(not p.is_simulated for p in self.active_positions.values())
        if self.exchange is None:
            # Open live positions decide the venue, whatever the setting says now.
            held = next((p.metadata.get('exchange', 'binance')
                         for p in self.active_positions.values() if not p.is_simulated), None)
            self.exchange = PerpClient(held or self.settings.futures_exchange)
        if self.exchange.connected and (self.exchange.live or not live):
            return True
        if time.monotonic() >= self._next_connect:
            self._next_connect = time.monotonic() + CONNECT_RETRY_SECONDS
            try:
                key, secret = '', ''
                if live and self.credentials:
                    key, secret = await self.credentials(self.exchange.exchange)
                await self.exchange.connect(live, key or '', secret or '')
                logger.info(f"Connected to {self.exchange.exchange} "
                            f"({'trading' if self.exchange.live else 'public data'})")
            except Exception as e:
                self._log_throttled('connect', logging.WARNING,
                                    f"{self.exchange.exchange} is not available: "
                                    f"{type(e).__name__}: {str(e)[:160]}", 1800)
        return self.exchange.connected

    # --------------------------------------------------------- analysis

    async def _analysis_cycle(self) -> None:
        self._cycle += 1
        await self._load_settings()
        self._last_tick_at = utcnow()
        logger.info(f"sentiment cycle tick: cycle={self._cycle} "
                    f"providers={len(self.analyst.providers)} "
                    f"direct_trading={self.settings.direct_trading} dry_run={self.dry_run} "
                    f"positions={len(self.active_positions)} trades={self._trades_opened}")
        await self._write_runtime_stats()
        await self._daily_job()

        if not self.analyst.providers:
            self._log_throttled('nokey', logging.WARNING,
                                "No ANTHROPIC_API_KEY or OPENAI_API_KEY; nothing to analyse", 3600)
            return
        headlines = await fetch_headlines()
        if not headlines:
            logger.warning("No usable headlines this cycle")
            return
        try:
            verdict = await self._verdict_for(headlines)
        except AnalysisError as e:
            self._record_skip('analysis_failed', 0.0, 0.0, extra={'err': e.code})
            return
        await self._store_sentiment(verdict)
        opened = await self._act_on(verdict)
        await self._persist_quorum_outcome(opened > 0)

    async def _verdict_for(self, headlines: List[str]) -> Verdict:
        """Score the headlines, or reuse the last verdict when none of them is new."""
        now = utcnow()
        if self._verdict and now - self._verdict_at < VERDICT_REUSE \
                and set(headlines) <= self._verdict_headlines:
            logger.info(f"No new headlines; keeping score {self._verdict.score:+.2f}")
            return self._verdict
        template, style = self.bandit.select() if self.settings.bandit_enabled else (None, '')
        verdict = await self._analyse(headlines, style)
        self._verdict, self._verdict_at = verdict, now
        self._verdict_headlines = frozenset(headlines)
        self._verdict_template = template
        self._verdict_opened = 0
        logger.info(f"Market sentiment {verdict.score:+.2f} (confidence {verdict.confidence:.2f}, "
                    f"{verdict.model}, ${verdict.cost_usd:.5f}): {verdict.reasoning[:200]}")
        return verdict

    async def _analyse(self, headlines: List[str], style: str) -> Verdict:
        s, have = self.settings, self.analyst.providers
        if s.ai_provider == 'both' or s.quorum_required:
            if len(have) > 1:
                return await self._quorum(headlines, style)
            self._log_throttled('quorum', logging.WARNING,
                                f"Quorum needs two providers; only {have[0]} has a key", 86_400)
        order = sorted(have, key=lambda p: p != s.ai_provider)
        error: Optional[AnalysisError] = None
        for provider in order:
            try:
                return await self.analyst.score(provider, headlines, style)
            except AnalysisError as e:
                error = e
                if e.code == 'budget_exhausted':
                    break
        raise error

    async def _quorum(self, headlines: List[str], style: str) -> Verdict:
        """Both providers must agree on direction and roughly on size, or the score is 0."""
        results = await asyncio.gather(
            *(self.analyst.score(p, headlines, style) for p in ('openai', 'anthropic')),
            return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                raise r
        a, b = results
        reason = None
        if a.score * b.score <= 0:
            reason = 'sign_disagreement'
        elif abs(a.score - b.score) > self.settings.quorum_max_disagreement:
            reason = 'magnitude_disagreement'
        score = 0.0 if reason else (a.score + b.score) / 2
        self._record_quorum_outcome(a.score, b.score, len(headlines), reason, score)
        return Verdict(score, min(a.confidence, b.confidence), b.reasoning, 'both',
                       f"{a.model}+{b.model}", a.cost_usd + b.cost_usd)

    def _record_quorum_outcome(self, openai_score: float, claude_score: float,
                               headlines_count: int, fail_reason: Optional[str],
                               final_score: float) -> None:
        self._last_quorum_outcome = {
            'timestamp': utcnow().isoformat() + 'Z',
            'openai_score': openai_score, 'claude_score': claude_score,
            'delta': abs(openai_score - claude_score),
            'max_disagreement': self.settings.quorum_max_disagreement,
            'passed': fail_reason is None, 'fail_reason': fail_reason,
            'final_score': final_score, 'headlines_count': headlines_count,
        }

    async def _persist_quorum_outcome(self, trade_fired: bool) -> None:
        outcome, self._last_quorum_outcome = self._last_quorum_outcome, None
        if outcome is None:
            return
        from ml.feature_store import write_feature_row
        outcome['trade_fired'] = trade_fired
        await write_feature_row(self.db_pool, token_address=None, chain='ai',
                                feature_vector={'quorum_v1': outcome},
                                metadata={'quorum_outcome': outcome})

    # ---------------------------------------------------------- entries

    async def _act_on(self, verdict: Verdict) -> int:
        """Reverse and open positions on a verdict. Returns how many were opened."""
        s, score = self.settings, verdict.score
        if score == 0:
            self._record_skip('zero_sentiment', verdict.confidence, score)
            return 0
        if s.direct_trading and s.ai_reversal_min_score > 0 \
                and abs(score) >= s.ai_reversal_min_score:
            for pos in list(self.active_positions.values()):
                if pos.is_open and pos.sign * score < 0:
                    await self._close_position(pos, f"REVERSAL (score {score:+.2f})")
        if not s.direct_trading:
            self._record_skip('direct_trading_off', verdict.confidence, score)
            return 0
        if abs(score) < s.confidence_threshold:
            self._record_skip('confidence_below_threshold', verdict.confidence, score,
                              extra={'threshold': f"{s.confidence_threshold:.2f}"})
            return 0
        blocked = await self._entry_block_reason()
        if blocked:
            self._record_skip(blocked, verdict.confidence, score)
            return 0

        opened = 0
        for symbol in s.ai_symbols:
            if self._stop.is_set():
                break
            if s.ai_max_positions_per_signal \
                    and self._verdict_opened >= s.ai_max_positions_per_signal:
                self._record_skip('signal_already_traded', verdict.confidence, score)
                break
            if len(self.active_positions) >= s.ai_max_positions:
                self._record_skip('position_cap', verdict.confidence, score)
                break
            reason = await self._symbol_block_reason(symbol, score)
            if reason is None:
                reason = await self._open_position(symbol, verdict)
            if reason:
                self._record_skip(reason, verdict.confidence, score, symbol=symbol)
                continue
            opened += 1
            self._verdict_opened += 1
            self._trades_opened += 1
            self._last_signal_at = utcnow()
        return opened

    async def _entry_block_reason(self) -> Optional[str]:
        if is_global_kill_switch() or is_module_paused('ai'):
            return 'paused'
        if not await self._ensure_exchange():
            return 'exchange_unavailable'
        if not self.dry_run and not self.exchange.live:
            return 'exchange_unavailable'
        midnight = datetime.combine(utcnow().date(), datetime.min.time())
        async with self.db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT COUNT(*) FILTER (WHERE entry_timestamp >= $1 AND status <> 'cancelled') AS n,
                       COALESCE(SUM(profit_loss)
                                FILTER (WHERE status = 'closed' AND exit_timestamp >= $1), 0) AS pnl
                FROM ai_trades
                WHERE is_simulated = $2 AND (entry_timestamp >= $1 OR exit_timestamp >= $1)
                """, midnight, self.dry_run)
        if row['n'] >= self.settings.max_daily_trades:
            return 'daily_trade_limit'
        if float(row['pnl']) <= -self.settings.loss_limit:
            return 'daily_loss_limit'
        return None

    async def _symbol_block_reason(self, symbol: str, score: float) -> Optional[str]:
        if any(p.symbol == symbol for p in self.active_positions.values()):
            return 'position_exists'
        if self._cooldowns.get(symbol, datetime.min) > utcnow():
            return 'cooldown_active'
        if not self.exchange.has_market(f"{symbol}/USDT"):
            return 'no_market'
        if self.settings.ai_confirmation_signal_enabled \
                and not await self._confirmed_by_tape(symbol, score):
            return 'confirmation_not_met'
        return None

    async def _confirmed_by_tape(self, symbol: str, score: float) -> bool:
        """Recent price and volume must not contradict the news. No data means no."""
        s = self.settings
        params = ConfirmationParams(
            min_confidence=s.ai_confirmation_min_confidence,
            momentum_weight=s.ai_confirmation_momentum_weight,
            max_opposing_momentum=s.ai_confirmation_max_opposing_momentum)
        try:
            rows = await self.exchange.get_closed_candles(f"{symbol}/USDT", '15m', 40)
        except Exception as e:
            logger.warning(f"{symbol}: no candles to confirm the signal: {type(e).__name__}")
            return False
        result = evaluate_confirmation(score, [r[4] for r in rows], [r[5] for r in rows], params)
        logger.info(f"[ai-confirm] {symbol}: agree={result.agree} combined={result.score:+.2f} "
                    f"conf={result.confidence:.2f} reason='{result.reason}'")
        return result.agree

    async def _open_position(self, symbol: str, verdict: Verdict) -> Optional[str]:
        """Open one position; returns the reason when it did not."""
        s, paper = self.settings, self.dry_run
        pair, side = f"{symbol}/USDT", 'buy' if verdict.score > 0 else 'sell'
        try:
            price = (await self.exchange.get_prices([pair])).get(pair)
        except Exception as e:
            logger.warning(f"{symbol}: price unavailable: {type(e).__name__}")
            price = None
        if not price:
            return 'no_price'
        amount = self.exchange.round_quantity(pair, s.amount, price)
        if amount <= 0:
            return 'below_exchange_minimum'
        if not paper:
            refusal = await self._live_refusal(symbol, amount * price)
            if refusal:
                return refusal

        pos = Position(
            trade_id=f"ai_{symbol.lower()}_{uuid.uuid4().hex[:12]}", symbol=symbol, side=side,
            entry_price=price, amount=amount, entry_time=utcnow(), is_simulated=paper,
            score=verdict.score, last_price=price,
            metadata={'state': 'opening', 'accounting': 'net', 'funding_usd': 0.0,
                      'last_funding_ms': now_ms(), 'model': verdict.model,
                      'template_id': self._verdict_template, 'stop_pct': s.stop_loss_pct,
                      'exchange': self.exchange.exchange})
        # Recorded before the order: after a crash in between, reconcile finds the row.
        try:
            await self._insert_trade(pos, verdict)
        except Exception as e:
            logger.error(f"{symbol}: entry aborted, it could not be recorded: {e}")
            return 'not_recorded'
        async with self._book_lock:
            self.active_positions[pos.trade_id] = pos
            if paper:
                pos.entry_price *= 1 + pos.sign * SLIPPAGE
                self._activate(pos)
                await self._save_trade(pos)
            elif not await self._fill_live(pos):
                return 'execution_failed'
        logger.info(f"AI Trade {'Simulated' if paper else 'Executed'}: "
                    f"{'LONG' if pos.is_long else 'SHORT'} {symbol} @ ${pos.entry_price:,.6g} "
                    f"${pos.entry_usd:.2f} (trade_id={pos.trade_id})")
        await self._write_calibration_open(pos, verdict)
        await self.telegram_alerts.send_entry_alert(self._alert(pos, 'entry', verdict))
        return None

    def _activate(self, pos: Position) -> None:
        pos.metadata['state'] = 'open'
        pos.metadata['entry_fee'] = pos.entry_usd * self.exchange.taker_fee

    async def _live_refusal(self, symbol: str, notional: float) -> Optional[str]:
        if should_skip_live(self.dry_run, module='ai', account=self.exchange.exchange):
            return 'paused'
        if self.risk_manager is None:
            logger.critical("LIVE entry refused: the RiskManager is not available")
            return 'risk_rejected'
        try:
            allowed, reason = await self.risk_manager.validate_trade(symbol, notional)
        except Exception as e:
            allowed, reason = False, f"validator error: {e}"
        if not allowed:
            logger.warning(f"RiskManager refused {symbol} ${notional:.2f}: {reason}")
            return 'risk_rejected'
        try:
            # Exchange positions are netted per symbol, so adding to one that
            # another module or the operator opened would merge the two.
            if await self.exchange.get_position(f"{symbol}/USDT"):
                return 'account_position_exists'
        except Exception as e:
            logger.warning(f"{symbol}: account state unavailable: {type(e).__name__}")
            return 'exchange_unavailable'
        return None

    async def _fill_live(self, pos: Position) -> bool:
        error, order = None, {}
        send = self.exchange.open_long if pos.is_long else self.exchange.open_short
        try:
            order = await send(pos.pair, pos.amount, self.settings.leverage)
        except Exception as e:
            error = e  # a timeout does not mean the order was not filled
        held, readable = await self._read_position(pos.pair, expect=error is None)
        if held is None and error is not None:
            logger.error(f"{pos.symbol}: entry order failed: {error}")
            if readable and surely_not_sent(error):
                await self._cancel(pos)
            return False  # otherwise reconcile settles the recorded intent
        if held:
            pos.entry_price, pos.amount = held['entry_price'] or pos.entry_price, held['size']
        elif order.get('average'):
            pos.entry_price = float(order['average'])
        self._activate(pos)
        await self._save_trade(pos)
        return await self._protect(pos, (held or {}).get('margin_type'))

    async def _protect(self, pos: Position, margin_type: Optional[str]) -> bool:
        """An exchange-held stop on isolated margin, or the position is closed."""
        if margin_type not in (None, 'ISOLATED'):
            logger.error(f"{pos.symbol}: filled on {margin_type} margin; closing")
            await self._close_live(pos, "CROSS_MARGIN")
            return False
        for attempt in range(3):
            try:
                pos.metadata['stop_id'] = await self.exchange.place_stop(
                    pos.pair, pos.is_long, self._stop_price(pos))
                await self._save_trade(pos)
                return True
            except Exception as e:
                logger.error(f"{pos.symbol}: exchange stop failed (attempt {attempt + 1}/3): {e}")
                await asyncio.sleep(1)
        await self._close_live(pos, "STOP_PLACEMENT_FAILED")
        return False

    def _stop_price(self, pos: Position) -> float:
        pct = pos.metadata.get('stop_pct') or self.settings.stop_loss_pct
        return pos.entry_price * (1 - pos.sign * pct / 100)

    async def _read_position(self, pair: str, expect: bool) -> Tuple[Optional[Dict], bool]:
        """(position or None, whether the exchange answered)."""
        for attempt in range(3):
            try:
                held = await self.exchange.get_position(pair)
                if held or not expect or attempt == 2:
                    return held, True
            except Exception as e:
                logger.warning(f"{pair}: position read failed: {type(e).__name__}")
            await asyncio.sleep(1)
        return None, False

    # ------------------------------------------------ monitoring, exits

    async def _monitor_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self._monitor_once()
            except Exception as e:
                self._log_throttled('monitor', logging.ERROR,
                                    f"Position monitor: {type(e).__name__}: {str(e)[:160]}", 600)
            await self._write_runtime_stats()
            await self._sleep(MONITOR_SECONDS)

    async def _monitor_once(self) -> None:
        if not self.active_positions or not await self._ensure_exchange():
            return
        if self.exchange.live and time.monotonic() - self._last_reconcile >= RECONCILE_SECONDS:
            try:
                await self._reconcile()
                self._last_reconcile = time.monotonic()
            except Exception as e:  # e.g. the database is down: exits still have to run
                self._log_throttled('reconcile', logging.ERROR,
                                    f"Reconcile failed: {type(e).__name__}: {str(e)[:160]}", 600)
        await self._process_close_flags()
        positions = [p for p in self.active_positions.values() if p.is_open]
        prices = await self.exchange.get_prices(sorted({p.pair for p in positions}))
        for pos in positions:
            price = prices.get(pos.pair)
            if pos.trade_id not in self.active_positions:
                continue
            if not price:
                self._log_throttled(f'price:{pos.pair}', logging.WARNING,
                                    f"{pos.pair}: no fresh price; exits are waiting", 600)
                continue
            pos.last_price = price
            if now_ms() - pos.metadata.get('last_funding_ms', 0) >= FUNDING_SECONDS * 1000:
                await self._settle_funding(pos)
            reason = self._exit_reason(pos, price)
            if reason:
                try:
                    await self._close_position(pos, reason)
                except Exception as e:  # must not keep the other positions from closing
                    self._log_throttled(f'exit:{pos.trade_id}', logging.ERROR,
                                        f"{pos.symbol}: {reason} close not booked, will retry: "
                                        f"{type(e).__name__}: {str(e)[:160]}", 600)
            else:
                await self._save_trade(pos)

    async def _process_close_flags(self) -> None:
        """The operator closes a position with logs/.close_ai_<trade_id>."""
        for flag in Path('logs').glob('.close_ai_*'):
            pos = self.active_positions.get(flag.name[len('.close_ai_'):])
            if pos is None:
                logger.warning(f"{flag.name}: no such open position")
            else:
                try:
                    closed = await self._close_position(pos, 'MANUAL_CLOSE')
                except Exception as e:
                    logger.error(f"{pos.symbol}: manual close not booked: {type(e).__name__}")
                    closed = False
                if not closed:
                    continue  # the flag stays, so the close is tried again
            flag.unlink(missing_ok=True)

    def _exit_reason(self, pos: Position, price: float) -> Optional[str]:
        move = pos.move_pct(price)
        if move >= self.settings.take_profit_pct:
            return f"TAKE_PROFIT ({move:+.2f}%)"
        # A live stop sits on the exchange at the distance set on entry.
        if move <= -(pos.metadata.get('stop_pct') or self.settings.stop_loss_pct):
            return f"STOP_LOSS ({move:+.2f}%)"
        if pos.hours_held >= self.settings.max_hold_hours:
            return f"TIME_EXIT ({pos.hours_held:.1f}h)"
        return None

    async def _settle_funding(self, pos: Position) -> None:
        since = pos.metadata.get('last_funding_ms') or int(
            pos.entry_time.replace(tzinfo=timezone.utc).timestamp() * 1000)
        until = now_ms()
        try:
            events = await self.exchange.get_funding_events(pos.pair, since, until)
        except Exception as e:
            logger.warning(f"{pos.symbol}: funding not updated: {type(e).__name__}")
            return
        # Longs pay a positive rate, shorts receive it.
        value = (pos.last_price or pos.entry_price) * pos.amount
        pos.metadata['funding_usd'] = (pos.metadata.get('funding_usd', 0.0)
                                       - pos.sign * value * sum(rate for _, rate in events))
        pos.metadata['last_funding_ms'] = until

    async def _close_position(self, pos: Position, reason: str) -> bool:
        """Close at market. False means the position is still open.

        A live position is always closed for real: neither a pause, the kill
        switch nor a switch back to paper trading may strand it.
        """
        if not await self._ensure_exchange():
            return False
        async with self._book_lock:
            if pos.trade_id not in self.active_positions or not pos.is_open:
                return False
            if not pos.is_simulated:
                return await self._close_live(pos, reason)
            price = (await self.exchange.get_prices([pos.pair])).get(pos.pair)
            if not price:
                logger.warning(f"{pos.symbol}: {reason} close waits for a fresh price")
                return False
            slip = STOP_SLIPPAGE if reason.startswith('STOP_LOSS') else SLIPPAGE
            price *= 1 - pos.sign * slip
            await self._book_close(pos, price, price * pos.amount * self.exchange.taker_fee, reason)
            return True

    async def _close_live(self, pos: Position, reason: str) -> bool:
        if not self.exchange.live:
            self._log_throttled(f'close:{pos.trade_id}', logging.ERROR,
                                f"{pos.symbol}: {reason} close needs exchange credentials; "
                                "the exchange stop remains", 600)
            return False
        remaining = pos.amount
        for _ in range(3):
            try:
                await self.exchange.close_market(pos.pair, pos.is_long, remaining)
            except Exception as e:
                logger.warning(f"{pos.symbol}: close order failed: {e}")  # or the stop was first
            held, readable = await self._read_position(pos.pair, expect=False)
            if not readable:
                break
            if held is None:
                await self._book_exchange_close(pos, reason)
                return True
            remaining = held['size']
        logger.error(f"{pos.symbol}: still open after a {reason} close; will retry")
        return False

    async def _book_exchange_close(self, pos: Position, reason: str) -> None:
        """The exchange position is gone: book it at the price it really got."""
        opened = int(pos.entry_time.replace(tzinfo=timezone.utc).timestamp() * 1000)
        fill = None
        try:
            # Both exchanges return only the 7 days after `since`.
            fill = await self.exchange.closing_fill(
                pos.pair, pos.is_long, max(opened, now_ms() - 6 * DAY_MS))
        except Exception as e:
            logger.warning(f"{pos.symbol}: closing fills unavailable: {type(e).__name__}")
        price = fill['price'] if fill else pos.last_price or pos.entry_price
        fee = (fill or {}).get('fee') or price * pos.amount * self.exchange.taker_fee
        if not fill:
            pos.metadata['exit_price_estimated'] = True
        if reason == 'CLOSED_ON_EXCHANGE' and abs(price / self._stop_price(pos) - 1) < 0.01:
            reason = f"STOP_LOSS ({pos.move_pct(price):+.2f}%)"
        await self.exchange.cancel_stop(pos.pair, pos.metadata.get('stop_id'))
        await self._book_close(pos, price, fee, reason)

    async def _book_close(self, pos: Position, price: float, exit_fee: float, reason: str) -> None:
        await self._settle_funding(pos)
        net = pos.net_pnl(price, exit_fee)
        net_pct = net / pos.entry_usd * 100
        fees = pos.metadata.get('entry_fee', 0.0) + exit_fee
        meta = {**pos.metadata, 'state': 'closed', 'fees_usd': round(fees, 6),
                'gross_pnl_usd': round(net + fees - pos.metadata['funding_usd'], 6)}
        # If this fails the row stays open in memory too, and the close is retried.
        async with self.db_pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    UPDATE ai_trades
                    SET status = 'closed', exit_price = $2, exit_usd = $3, profit_loss = $4,
                        profit_loss_pct = $5, exit_reason = $6, exit_timestamp = $7,
                        entry_price = $8, amount = $9, entry_usd = $10,
                        metadata = COALESCE(metadata, '{}'::jsonb) || $11::jsonb
                    WHERE trade_id = $1
                    """, pos.trade_id, price, price * pos.amount, net, net_pct, reason[:50],
                    utcnow(), pos.entry_price, pos.amount, pos.entry_usd, json.dumps(meta))
                await conn.execute(
                    """
                    UPDATE ai_confidence_calibration
                    SET realized_pnl_pct = $2, realized_won = $3, closed_at = NOW()
                    WHERE trade_id = $1
                    """, pos.trade_id, net_pct, net > 0)
        pos.metadata = meta
        self.active_positions.pop(pos.trade_id, None)
        self._missing.pop(pos.trade_id, None)
        self.bandit.record(pos.metadata.get('template_id'), net_pct)
        if not reason.startswith('REVERSAL'):
            self._cooldowns[pos.symbol] = utcnow() + timedelta(
                minutes=self.settings.trade_cooldown)
        logger.info(f"Position closed: {pos.symbol} | net ${net:+.2f} ({net_pct:+.2f}%), "
                    f"fees ${fees:.3f}, funding ${pos.metadata['funding_usd']:+.3f} | "
                    f"Reason: {reason}")
        alert = self._alert(pos, 'exit')
        alert.exit_price, alert.pnl_pct, alert.reason = price, net_pct, reason
        await self.telegram_alerts.send_exit_alert(alert)

    async def _reconcile(self) -> None:
        """Match live positions with the account."""
        held = await self.exchange.positions()
        async with self._book_lock:
            for pos in [p for p in self.active_positions.values() if not p.is_simulated]:
                row = held.get(pos.pair)
                if row and row['side'] == ('LONG' if pos.is_long else 'SHORT'):
                    self._missing.pop(pos.trade_id, None)
                    if not pos.is_open:
                        logger.warning(f"{pos.symbol}: recovered a fill from before the restart")
                        pos.entry_price = row['entry_price'] or pos.entry_price
                        pos.amount = row['size']
                        self._activate(pos)
                        await self._save_trade(pos)
                        await self._protect(pos, row['margin_type'])
                    elif not await self.exchange.has_stop(pos.pair):
                        logger.error(f"{pos.symbol}: exchange stop is missing; placing it again")
                        await self._protect(pos, None)
                    continue
                self._missing[pos.trade_id] += 1
                if self._missing[pos.trade_id] < 2:
                    continue
                if pos.is_open:
                    await self._book_exchange_close(pos, 'CLOSED_ON_EXCHANGE')
                else:
                    logger.warning(f"{pos.symbol}: recorded entry was never filled")
                    await self._cancel(pos)

    async def _cancel(self, pos: Position) -> None:
        async with self.db_pool.acquire() as conn:
            await conn.execute("UPDATE ai_trades SET status = 'cancelled' WHERE trade_id = $1",
                               pos.trade_id)
        self.active_positions.pop(pos.trade_id, None)
        self._missing.pop(pos.trade_id, None)

    def _alert(self, pos: Position, action: str, verdict: Optional[Verdict] = None) -> AITradeAlert:
        return AITradeAlert(
            symbol=pos.symbol, action=action, direction='long' if pos.is_long else 'short',
            entry_price=pos.entry_price, is_simulated=pos.is_simulated,
            confidence=verdict.confidence if verdict else None,
            provider=verdict.provider if verdict else None)

    # ------------------------------------------------------ persistence

    async def _insert_trade(self, pos: Position, verdict: Verdict) -> None:
        async with self.db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO ai_trades (
                    trade_id, token_symbol, chain, side, entry_price, amount, entry_usd,
                    sentiment_score, confidence_score, ai_provider, status, is_simulated,
                    entry_timestamp, metadata)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, 'open', $11, $12, $13::jsonb)
                """, pos.trade_id, pos.symbol, self.exchange.exchange, pos.side, pos.entry_price,
                pos.amount, pos.entry_usd, verdict.score, verdict.confidence, verdict.provider,
                pos.is_simulated, pos.entry_time, json.dumps(pos.metadata))

    async def _save_trade(self, pos: Position) -> None:
        """Store the current state of an open position, marked to market net of costs."""
        price = pos.last_price or pos.entry_price
        net = pos.net_pnl(price, price * pos.amount * self.exchange.taker_fee)
        extra = {'current_price': str(price), 'unrealized_pnl_usd': str(round(net, 4)),
                 'hours_held': f"{pos.hours_held:.2f}", 'monitor_updated_at': utcnow().isoformat()}
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE ai_trades
                    SET entry_price = $2, amount = $3, entry_usd = $4, profit_loss = $5,
                        profit_loss_pct = $6,
                        metadata = COALESCE(metadata, '{}'::jsonb) || $7::jsonb
                    WHERE trade_id = $1 AND status = 'open'
                    """, pos.trade_id, pos.entry_price, pos.amount, pos.entry_usd, net,
                    net / pos.entry_usd * 100, json.dumps({**pos.metadata, **extra}))
        except Exception as e:
            self._log_throttled('save', logging.WARNING, f"Position state not saved: {e}", 600)

    async def _load_positions(self) -> None:
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT trade_id, token_symbol, side, entry_price, amount, entry_timestamp,
                       is_simulated, sentiment_score, metadata
                FROM ai_trades WHERE status = 'open' ORDER BY entry_timestamp
                """)
        for r in rows:
            if not r['entry_price'] or not r['amount'] or r['side'] not in ('buy', 'sell'):
                logger.error(f"{r['trade_id']}: open row has no usable price or size; ignored")
                continue
            meta = r['metadata']
            meta = json.loads(meta) if isinstance(meta, str) else dict(meta or {})
            pos = Position(
                trade_id=r['trade_id'], symbol=r['token_symbol'], side=r['side'],
                entry_price=float(r['entry_price']), amount=float(r['amount']),
                entry_time=r['entry_timestamp'], is_simulated=r['is_simulated'],
                score=float(r['sentiment_score'] or 0), metadata=meta)
            if 'entry_fee' not in meta and pos.is_open:  # written before costs were tracked
                meta['entry_fee'] = pos.entry_usd * 0.0005
            meta.setdefault('funding_usd', 0.0)
            meta['accounting'] = 'net'
            if pos.is_simulated and not pos.is_open:
                meta['state'] = 'open'  # a paper order cannot be in flight
            self.active_positions[pos.trade_id] = pos

    async def _load_history(self) -> None:
        """Cooldowns and bandit statistics from closed trades."""
        async with self.db_pool.acquire() as conn:
            for r in await conn.fetch(
                    """
                    SELECT token_symbol, MAX(exit_timestamp) AS closed_at FROM ai_trades
                    WHERE status = 'closed' AND exit_timestamp > $1
                      AND COALESCE(exit_reason, '') NOT LIKE 'REVERSAL%'
                    GROUP BY token_symbol
                    """, utcnow() - timedelta(days=7)):
                self._cooldowns[r['token_symbol']] = r['closed_at'] + timedelta(
                    minutes=self.settings.trade_cooldown)
            for r in await conn.fetch(
                    """
                    SELECT metadata->>'template_id' AS template_id, profit_loss_pct FROM ai_trades
                    WHERE status = 'closed' AND metadata->>'template_id' IS NOT NULL
                      AND profit_loss_pct IS NOT NULL
                    """):
                self.bandit.record(r['template_id'], float(r['profit_loss_pct']))

    async def _store_sentiment(self, verdict: Verdict) -> None:
        """Keep every score next to the BTC price, so its predictive value can be measured."""
        price = None
        if await self._ensure_exchange():
            try:
                price = (await self.exchange.get_prices(['BTC/USDT'])).get('BTC/USDT')
            except Exception as e:
                logger.debug(f"BTC price: {e}")
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO sentiment_logs (score, source, metadata, timestamp) "
                    "VALUES ($1, $2, $3::jsonb, $4)",
                    verdict.score, verdict.provider,
                    json.dumps({'confidence': verdict.confidence, 'model': verdict.model,
                                'btc_price': price}), utcnow())
        except Exception as e:
            logger.error(f"Sentiment score not stored: {e}")

    async def _write_calibration_open(self, pos: Position, verdict: Verdict) -> None:
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO ai_confidence_calibration (
                        trade_id, provider, model, predicted_score, predicted_confidence,
                        quorum_required)
                    VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT (trade_id) DO NOTHING
                    """, pos.trade_id, verdict.provider, verdict.model, verdict.score,
                    verdict.confidence, self.settings.quorum_required)
        except Exception as e:
            logger.warning(f"Calibration row not written: {e}")

    async def _daily_job(self) -> None:
        """Prune the call log and measure how well past scores predicted BTC."""
        if self._last_daily_job and utcnow() - self._last_daily_job < timedelta(days=1):
            return
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute("DELETE FROM ai_analysis_logs WHERE created_at < $1",
                                   datetime.now(timezone.utc) - timedelta(days=CALL_LOG_DAYS))
                row = await conn.fetchrow(
                    """
                    WITH s AS (
                        SELECT timestamp AS t, score::float8 AS score,
                               (metadata->>'btc_price')::float8 AS price
                        FROM sentiment_logs
                        WHERE metadata->>'btc_price' IS NOT NULL AND timestamp > $1)
                    SELECT COUNT(*) AS n, COUNT(DISTINCT a.t::date) AS days,
                           corr(a.score, b.price / a.price - 1) AS corr
                    FROM s a CROSS JOIN LATERAL (
                        SELECT price FROM s WHERE s.t >= a.t + INTERVAL '24 hours'
                          AND s.t < a.t + INTERVAL '26 hours' ORDER BY s.t LIMIT 1) b
                    """, utcnow() - timedelta(days=90))
            self._last_daily_job = utcnow()
            self._signal_quality = {'scores': row['n'], 'days': row['days'],
                                    'corr_24h': None if row['corr'] is None
                                    else round(row['corr'], 3)}
            logger.info(f"Signal quality, score against the next 24h BTC return: "
                        f"{self._signal_quality} (scores overlap: judge by days, not count)")
        except Exception as e:
            logger.warning(f"Daily job failed: {type(e).__name__}: {str(e)[:160]}")

    async def _write_runtime_stats(self) -> None:
        def iso(t):
            return t.isoformat() + 'Z' if t else None
        stats = {
            'delegates_to': 'futures', 'cycle': self._cycle,
            'trades_executed': self._trades_opened,
            'provider_count': len(self.analyst.providers),
            'has_openai': 'openai' in self.analyst.providers,
            'has_anthropic': 'anthropic' in self.analyst.providers,
            'models': {p: self.analyst.models[p] for p in self.analyst.providers},
            'llm_spent_today_usd': round(self.analyst.spent_today, 5),
            'direct_trading': self.settings.direct_trading, 'dry_run': self.dry_run,
            'exchange_connected': bool(self.exchange and self.exchange.connected),
            'active_positions': len(self.active_positions),
            'last_tick_at': iso(self._last_tick_at), 'last_signal_at': iso(self._last_signal_at),
            'last_skip_reason': self._last_skip_reason, 'skips': dict(self._skip_reasons),
            'signal_quality': self._signal_quality, 'last_error': self.last_error,
        }
        if self.settings.bandit_enabled:
            stats['bandit'] = self.bandit.snapshot()
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO ai_runtime_stats (id, updated_at, stats)
                    VALUES (1, NOW(), $1::jsonb)
                    ON CONFLICT (id) DO UPDATE SET updated_at = NOW(), stats = EXCLUDED.stats
                    """, json.dumps(stats))
        except Exception as e:
            self._log_throttled('stats', logging.WARNING, f"Runtime stats not written: {e}", 600)

    # ---------------------------------------------------------- logging

    def _record_skip(self, reason: str, confidence: float, sentiment: float,
                     symbol: Optional[str] = None, extra: Optional[Dict] = None) -> None:
        """The dashboard parses this line; keep its shape."""
        self._skip_reasons[reason] += 1
        self._last_skip_reason = reason
        fields = ({'symbol': symbol} if symbol else {}) | (extra or {})
        logger.info(f"[ai-skip] reason={reason} conf={confidence:.2f} sentiment={sentiment:+.2f}"
                    + ''.join(f" {k}={v}" for k, v in fields.items()))

    def _log_throttled(self, key: str, level: int, message: str, seconds: float) -> None:
        now = time.monotonic()
        if now - self._throttle.get(key, -math.inf) >= seconds:
            self._throttle[key] = now
            logger.log(level, message)
