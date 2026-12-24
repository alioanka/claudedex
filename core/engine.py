"""
DEX trading engine: discover pairs, vet them, enter, monitor, exit.

Rules the code relies on:
  * Every position is backed by a row in `trades`. A paper position is opened
    only after its row was written; a live one gets its row before the
    transaction is sent, so a crash can never lose money that moved.
  * All booked PnL is net: LP fee, price impact, token tax and gas are in it.
  * Entry checks fail closed. Nothing on the entry side can stop an exit.
"""

import asyncio
import contextlib
import json
import logging
import sys
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

from core.allocation_guard import AllocationGuard
from core.dry_run import is_global_kill_switch, is_module_paused
from core.live_gate import entries_allowed
from core.risk_manager import RiskManager, RiskScore
from core.risk_manager import TradingOpportunity as SizingRequest
from data.collectors.dexscreener import DexScreenerCollector
from data.storage.database import DatabaseManager
from monitoring.alerts import AlertManager
from monitoring.logger import log_trade_entry, log_trade_exit
from trading import costs
from trading.portfolio import Portfolio

logger = logging.getLogger(__name__)

LOG_DIR = Path('logs')
CLOSE_FLAG_PREFIX = '.close_dex_'
BLACKLIST_FILE = Path('data/blacklists.json')
REPO_ROOT = Path(__file__).resolve().parent.parent


class BotState(Enum):
    INITIALIZING = "initializing"
    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class TradingOpportunity:
    pair: Dict
    score: float
    risk_score: RiskScore
    size_usd: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def chain(self) -> str:
        return self.pair['chain']

    @property
    def token_address(self) -> str:
        return self.pair['token_address']

    @property
    def symbol(self) -> str:
        return self.pair['token_symbol']


@dataclass
class ClosedPositionRecord:
    """Why and until when a token may not be bought again."""
    closed_at: datetime
    net_pnl: float
    reason: str = ''

    def is_cooled_down(self, after_win: timedelta, after_loss: timedelta) -> bool:
        wait = after_loss if self.net_pnl < 0 else after_win
        return _utcnow() - self.closed_at >= wait


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in ('true', '1', 'yes', 'on')


def _num(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default


def _jsonable(value: Any) -> Any:
    """Plain JSON types only; numpy and Decimal become float."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Decimal) or hasattr(value, 'item'):
        return float(value)
    return str(value)


def position_key(chain: str, token_address: str) -> str:
    """PulseChain carries Ethereum's contracts at the same addresses, so the
    chain is part of the identity. Solana addresses are case-sensitive."""
    chain = (chain or 'ethereum').lower()
    return f"{chain}:{token_address if chain == 'solana' else token_address.lower()}"


class TradingBotEngine:
    CHAINS = ('ethereum', 'bsc', 'polygon', 'arbitrum', 'base', 'optimism', 'avalanche',
              'solana', 'pulsechain', 'monad', 'fantom', 'cronos')

    # Rows the pydantic config models have no field for. They are read straight
    # from config_settings, otherwise editing them would change nothing.
    KNOB_DEFAULTS = {
        'max_round_trip_cost_pct': 0.04,
        'loss_reentry_cooldown_minutes': 360,
        'min_token_age_minutes': 15,
        'max_price_outage_minutes': 30,
        'block_unverified_contracts': True,
        'min_vol_liq_ratio': 0.05,
        'watchdog_fast_poll_seconds': 5,
        # An unmined transaction is sent again with a higher fee after this
        # long. Sales may climb to max_exit_gas_price gwei on mainnet and to
        # max_exit_fee_growth times their first fee elsewhere.
        'tx_replace_after_seconds': 45,
        'max_exit_gas_price': 300,
        'max_exit_fee_growth': 5,
    }
    MAX_VETTED_PER_CHAIN = 12     # token-safety sources allow ~30 calls a minute
    MAX_5M_MOVE_PCT = 50.0
    MAX_TOKENS = 1e11             # trades.amount is numeric(30,18)
    MAX_ENTRY_DRIFT = 0.05        # price may rise this much between signal and fill
    PERSIST_EVERY_S = 30.0
    MAX_EXIT_SLIPPAGE = 0.30

    def __init__(self, config: Dict, config_manager=None, chain_rpc_urls: Optional[Dict] = None,
                 mode: str = "production", *, db=None, collector=None, safety=None,
                 alerts=None, executor_factory=None):
        self.config = config or {}
        self.config_manager = config_manager
        self.chain_rpc_urls = chain_rpc_urls or {}
        self.mode = mode
        self.state = BotState.INITIALIZING
        self.stats: Dict[str, Any] = {
            'start_time': None, 'pairs_seen': 0, 'total_trades': 0,
            'successful_trades': 0, 'failed_trades': 0, 'closed_trades': 0,
            'total_profit': 0.0, 'last_discovery': None, 'last_rejections': {},
        }
        self.dry_run = bool(self.config.get('dry_run', True))
        self.knobs = dict(self.KNOB_DEFAULTS)

        self._owns_db = db is None
        self.db = db or DatabaseManager(self.config.get('database', {}))
        self.dex_collector = collector or DexScreenerCollector(
            (self.config.get('data_sources') or {}).get('dexscreener'))
        self.alert_manager = alerts or AlertManager(self.config, module='dex')
        self._executor_factory = executor_factory
        self._executors: Dict[str, Any] = {}

        self.active_positions: Dict[str, Dict] = {}
        self.recently_closed: Dict[str, ClosedPositionRecord] = {}
        self.blacklisted_tokens: set = set()
        self.portfolio_manager = Portfolio(
            self._cfg('portfolio', 'initial_balance', 400.0), self.active_positions,
            self.block_status)
        risk_config = {**self.config, **(self.config.get('risk_management') or {}),
                       **(self.config.get('portfolio') or {})}
        self.risk_manager = RiskManager(risk_config, portfolio_manager=self.portfolio_manager,
                                        collector=self.dex_collector, safety=safety)
        # Asked for LIVE entries only, so its refusals always count.
        self.risk_manager.set_allocation_guard(AllocationGuard(self.db, dry_run=False), 'dex')
        self.gas = costs.GasEstimator(self._gas_price_wei, self._native_usd_price)
        self.ensemble_predictor = None
        self._ml_checked = False

        self._entry_lock = asyncio.Lock()
        self._stop = asyncio.Event()
        self._wake_monitor = asyncio.Event()
        self._tasks: set = set()
        self._entries_day = None
        self._entries_today = 0
        self._last_native: Dict[str, Tuple[float, float]] = {}
        self._http: Optional[aiohttp.ClientSession] = None

    # ---- configuration --------------------------------------------------

    def _cfg(self, section: str, key: str, default: float) -> float:
        return _num((self.config.get(section) or {}).get(key), default)

    async def _load_knobs(self) -> None:
        rows = await self._fetch(
            "SELECT config_type, key, value FROM config_settings "
            "WHERE config_type IN ('trading', 'dex_module', 'dex_trading') "
            "AND key = ANY($1::text[]) ORDER BY config_type DESC", list(self.KNOB_DEFAULTS))
        for row in rows:
            default = self.KNOB_DEFAULTS[row['key']]
            self.knobs[row['key']] = (_truthy(row['value']) if isinstance(default, bool)
                                      else _num(row['value'], default))

    def _get_chain_weight(self, chain: str) -> float:
        """0 disables entries on the chain, (0,1) scales the size."""
        weights = (self.config.get('trading') or {}).get('chain_weights') or {}
        if isinstance(weights, str):
            try:
                weights = json.loads(weights)
            except ValueError:
                logger.error("trading.chain_weights is not valid JSON; entries disabled")
                return 0.0
        return min(max(_num(weights.get(chain, 1.0), 0.0), 0.0), 1.0)

    def _enabled_chains(self) -> List[str]:
        section = self.config.get('chain') or {}
        names = [c.strip().lower() for c in
                 str(section.get('enabled_chains') or 'ethereum,bsc,base').split(',')]
        return [c for c in names if c in self.CHAINS
                and _truthy(section.get(f'{c}_enabled', True))
                and self._get_chain_weight(c) > 0]

    def _position_sl_tp(self) -> Tuple[float, float]:
        stop = self._cfg('risk_management', 'stop_loss_pct', 0.12)
        target = self._cfg('risk_management', 'take_profit_pct', 0.24)
        return (stop if 0 < stop < 1 else 0.12), (target if 0 < target < 5 else 0.24)

    def _effective_dry_run(self) -> bool:
        from core.dry_run import should_skip_live
        return should_skip_live(self.dry_run, module='dex',
                                account=self.config.get('wallet_address'))

    # ---- lifecycle ------------------------------------------------------

    async def initialize(self):
        if self._owns_db:
            await self.db.connect()
        await self._load_knobs()
        await self.dex_collector.initialize()
        self._load_blacklists()
        await self._load_state()
        self.state = BotState.READY
        logger.info(
            "DEX engine ready: %s, chains=%s, $%.2f available of $%.2f, %d open position(s)",
            'DRY_RUN' if self.dry_run else 'LIVE', ','.join(self._enabled_chains()) or 'none',
            self.portfolio_manager.get_available_balance(), self.portfolio_manager.balance,
            len(self.active_positions))

    async def run(self):
        """Trade until stop(). Raises when a loop dies, so that the process
        exits and the orchestrator restarts it."""
        self.state = BotState.RUNNING
        self.stats['start_time'] = datetime.utcnow()  # naive UTC: the dashboard subtracts utcnow()
        loops = [asyncio.create_task(c, name=n) for c, n in (
            (self._monitor_loop(), 'dex_monitor'),
            (self._discovery_loop(), 'dex_discovery'),
            (self._close_flag_loop(), 'dex_close_flags'),
            (self._retrain_models(), 'dex_retrain'))]
        stopper = asyncio.create_task(self._stop.wait())
        try:
            done, _ = await asyncio.wait([*loops, stopper], return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task is not stopper:
                    task.result()
                    raise RuntimeError(f"{task.get_name()} ended unexpectedly")
        except Exception:
            self.state = BotState.ERROR
            raise
        finally:
            for task in (*loops, stopper):
                task.cancel()
            await asyncio.gather(*loops, stopper, return_exceptions=True)

    async def start(self):
        await self.run()

    async def stop(self):
        """Stop trading and release resources. Open positions stay open."""
        if self.state is BotState.STOPPED:
            return
        self.state = BotState.STOPPING
        self._stop.set()
        # A close in flight should get booked. A live one that does not make it
        # resumes from its row after the restart.
        if self._tasks:
            _, pending = await asyncio.wait(set(self._tasks), timeout=10)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        await self.save_state()
        await self.risk_manager.close()
        await self.dex_collector.close()
        if self._http is not None:
            await self._http.close()
        for executor in self._executors.values():
            await executor.cleanup()
        if self._owns_db:
            await self.db.disconnect()
        self.state = BotState.STOPPED

    shutdown = stop
    cleanup = stop

    def _spawn(self, coro, name: str) -> asyncio.Task:
        task = asyncio.create_task(coro, name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _pause(self, seconds: float) -> None:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)

    def _notify(self, kind: str, message: str) -> None:
        """Alerts are best effort; they must never delay or break trading."""
        async def send():
            try:
                await asyncio.wait_for(getattr(self.alert_manager, f'send_{kind}')(message), 20)
            except Exception as e:
                logger.warning("alert not sent: %s", e)
        self._spawn(send(), 'dex_alert')

    # ---- database -------------------------------------------------------

    async def _fetch(self, query: str, *args) -> List[Dict]:
        async with self.db.acquire() as conn:
            return [dict(r) for r in await conn.fetch(query, *args)]

    async def _load_state(self) -> None:
        """Restore positions, ledger and loss streak. Raises on a database
        error: trading on without knowing the open positions double-buys."""
        for row in await self._fetch(
                "SELECT id, trade_id, token_address, chain, entry_price, amount, usd_value, "
                "gas_fee, entry_timestamp, metadata FROM trades WHERE status = 'open' "
                "AND side = 'buy' AND lower(chain) = ANY($1::text[])", list(self.CHAINS)):
            position = self._position_from_row(row)
            key = position_key(position['chain'], position['token_address'])
            if key in self.active_positions:
                logger.warning("two open rows for %s; managing both", key)
                key = f"{key}#{row['id']}"
            position['key'] = key
            self.active_positions[key] = position

        closed = await self._fetch(
            "SELECT token_address, chain, profit_loss, exit_timestamp FROM trades "
            "WHERE status IN ('closed', 'failed') AND side = 'buy' "
            "AND lower(chain) = ANY($1::text[]) "
            "AND COALESCE(metadata->>'excluded', 'false') <> 'true' "
            "AND (COALESCE(metadata->>'is_dry_run', 'true') <> 'false') = $2 "
            "ORDER BY exit_timestamp NULLS FIRST", list(self.CHAINS), self.dry_run)
        self.portfolio_manager.realised = sum(float(r['profit_loss'] or 0) for r in closed)

        now = _utcnow()
        for row in closed:
            if row['exit_timestamp'] and now - row['exit_timestamp'] < timedelta(days=1):
                self.recently_closed[position_key(row['chain'], row['token_address'])] = \
                    ClosedPositionRecord(row['exit_timestamp'], float(row['profit_loss'] or 0))
        recent = [(float(r['profit_loss'] or 0), r['exit_timestamp']) for r in closed
                  if r['exit_timestamp'] and now - r['exit_timestamp'] < timedelta(days=1)]
        fresh_from = now - self.risk_manager.cooldown
        self.risk_manager.seed_closed_trades([t for t in recent if t[1] < fresh_from])
        # Losses older than the breaker's cooldown have been sat out already.
        self.risk_manager.consecutive_losses = 0
        self.risk_manager.seed_closed_trades([t for t in recent if t[1] >= fresh_from])
        if not self.dry_run and _truthy(
                (self.config.get('trading') or {}).get('live_reconcile_enabled', True)):
            self._spawn(self._reconcile_live_positions(), 'dex_reconcile')

    def _position_from_row(self, row: Dict) -> Dict:
        metadata = row['metadata'] or {}
        if not isinstance(metadata, dict):
            metadata = json.loads(metadata)
        stop, target = self._position_sl_tp()
        entry_price = float(row['entry_price'])
        market = _num(metadata.get('entry_market_price'), entry_price)
        return {
            'trade_id': row['trade_id'], 'id': row['id'],
            'token_address': row['token_address'],
            'token_symbol': metadata.get('token_symbol', 'UNKNOWN'),
            'chain': row['chain'].lower(),
            'pair_address': (metadata.get('pair_address')
                             or (metadata.get('pair') or {}).get('pair_address')),
            'entry_price': entry_price, 'entry_market_price': market,
            'amount': float(row['amount']),
            # usd_value has only two decimals; price * amount is exact.
            'entry_value': entry_price * float(row['amount']) or float(row['usd_value']),
            'entry_gas': float(row['gas_fee'] or 0),
            'entry_time': row['entry_timestamp'],
            'stop_loss_percentage': _num(metadata.get('stop_loss_percentage'), stop),
            'take_profit_percentage': _num(metadata.get('take_profit_percentage'), target),
            'sell_tax': _num((metadata.get('safety') or {}).get('sell_tax'), 0.0),
            'current_price': _num(metadata.get('current_price'), market),
            'liquidity_usd': _num(metadata.get('liquidity_usd'), 0.0),
            'max_profit_pct': _num(metadata.get('max_profit_pct'), 0.0),
            'pnl_percentage': 0.0, 'unrealized_pnl': 0.0,
            'last_price_at': time.monotonic(), 'persisted_at': 0.0,
            # Only an explicit False is real money.
            'is_dry_run': metadata.get('is_dry_run') is not False,
            'strategy': {'name': metadata.get('entry_strategy', 'momentum')},
            'entry_pending': bool((metadata.get('entry_tx') or {}).get('pending')),
            'metadata': metadata,
        }

    async def save_state(self) -> None:
        for position in list(self.active_positions.values()):
            await self._try_persist_mark(position)

    async def _try_persist_mark(self, position: Dict) -> None:
        """A database outage must not keep a position from being sold."""
        try:
            await self._persist_mark(position)
        except Exception as e:
            logger.warning("state of %s not saved: %s", position['trade_id'], e)

    async def _persist_mark(self, position: Dict) -> None:
        """Mark-to-market for the dashboard and for restarts."""
        await self.db.update_trade(position['trade_id'], {
            'profit_loss': float(position['unrealized_pnl']),
            'profit_loss_percentage': float(max(min(position['pnl_percentage'], 99999), -99999)),
            'metadata': _jsonable(position['metadata'])})
        position['persisted_at'] = time.monotonic()

    def _load_blacklists(self) -> None:
        try:
            data = json.loads(BLACKLIST_FILE.read_text())
            self.blacklisted_tokens = {str(t).lower() for t in data.get('tokens', [])}
        except FileNotFoundError:
            pass
        except (ValueError, OSError, AttributeError) as e:
            logger.error("blacklist file unreadable: %s", e)

    # ---- chain prices ---------------------------------------------------

    async def _native_usd_price(self, chain: str) -> Optional[float]:
        from trading.executors.base_executor import CHAINS
        spec = CHAINS.get(chain)
        if spec is None:
            return None
        price = await self.dex_collector.get_token_price(spec.wrapped_native, chain)
        if price:
            self._last_native[chain] = (price, time.monotonic())
        return price or None

    async def _gas_price_wei(self, chain: str) -> Optional[int]:
        urls = self.chain_rpc_urls.get(chain) or []
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8, connect=4))
        for url in urls[:3]:
            try:
                async with self._http.post(url, json={
                        'jsonrpc': '2.0', 'id': 1, 'method': 'eth_gasPrice', 'params': []}) as r:
                    return int((await r.json(content_type=None))['result'], 16)
            except Exception as e:  # never log the URL: it embeds an API key
                logger.debug("gas price RPC failed on %s: %s", chain, type(e).__name__)
        return None

    # ---- discovery ------------------------------------------------------

    async def _discovery_loop(self) -> None:
        interval = max(30.0, self._cfg('chain', 'discovery_interval_seconds', 300))
        while not self._stop.is_set():
            try:
                await self._load_knobs()
                await self._discover_once()
            except Exception as e:
                logger.error("discovery cycle failed: %s", e, exc_info=True)
            await self._pause(interval)

    async def _entry_block(self) -> Optional[str]:
        """Why no entry at all is possible right now."""
        if is_global_kill_switch():
            return 'kill switch'
        if is_module_paused('dex'):
            return 'module paused'
        slots = min(self._cfg('portfolio', 'max_concurrent_positions', 4),
                    self._cfg('portfolio', 'max_positions', 40))
        if len(self.active_positions) >= slots:
            return f'{len(self.active_positions)} of {int(slots)} position slots in use'
        ok, reason = self.risk_manager.check_circuit_breakers(
            await self.risk_manager._get_current_metrics())
        if not ok:
            return f'circuit breaker: {reason}'
        limit = self._cfg('risk_management', 'daily_loss_limit_usd', 40)
        if limit > 0 and self.risk_manager.realised_today <= -limit:
            return f'daily loss limit ${limit:.0f}'
        if not await self._check_daily_entry_budget():
            return 'daily entry budget used'
        if self.portfolio_manager.get_available_balance() < \
                self._cfg('portfolio', 'min_position_size_usd', 5):
            return 'no capital available'
        return None

    async def _check_daily_entry_budget(self) -> bool:
        cap = int(self._cfg('trading', 'max_trades_per_day', 100))
        if cap <= 0:
            return True
        today = _utcnow().date()
        if self._entries_day != today:
            midnight = datetime.combine(today, datetime.min.time(), timezone.utc)
            rows = await self._fetch(
                "SELECT COUNT(*) AS n FROM trades WHERE side = 'buy' AND entry_timestamp >= $1 "
                "AND lower(chain) = ANY($2::text[])", midnight, list(self.CHAINS))
            self._entries_day, self._entries_today = today, int(rows[0]['n'])
        return self._entries_today < cap

    async def _discover_once(self) -> List[TradingOpportunity]:
        blocked = await self._entry_block()
        if blocked:
            logger.info("no discovery: %s", blocked)
            return []
        rejected: Counter = Counter()
        found: List[TradingOpportunity] = []
        limit = int(self._cfg('chain', 'max_pairs_per_chain', 50))
        for chain in self._enabled_chains():
            try:
                pairs = await self.dex_collector.get_new_pairs(chain, limit)
            except Exception as e:
                logger.error("discovery on %s failed: %s", chain, e)
                continue
            self.stats['pairs_seen'] += len(pairs)
            before = len(found)
            found += await self._analyze_pairs(pairs, rejected)
            logger.info("%s: %d pairs, %d opportunities", chain, len(pairs), len(found) - before)

        found.sort(key=lambda o: o.score, reverse=True)
        entered = 0
        for opportunity in found:
            if await self._entry_block():
                break
            try:
                reason = await self._execute_opportunity(opportunity)
            except Exception as e:
                logger.error("entry of %s failed: %s", opportunity.symbol, e, exc_info=True)
                reason = 'entry error'
            if reason:
                rejected[reason.split(':')[0]] += 1
                logger.info("%s not entered: %s", opportunity.symbol, reason)
            else:
                entered += 1
        self.stats['last_discovery'] = _utcnow().isoformat()
        self.stats['last_rejections'] = dict(rejected)
        logger.info("discovery done: %d opportunities, %d entered, rejected: %s",
                    len(found), entered, dict(rejected) or 'none')
        return found

    async def _analyze_pairs(self, pairs: List[Dict], rejected: Counter) -> List[TradingOpportunity]:
        """Market gates are free, token-safety lookups are not: vet only the
        most active survivors."""
        survivors = []
        for pair in pairs:
            reason = self._market_reject(pair)
            if reason:
                rejected[reason] += 1
            else:
                survivors.append(pair)
        out = []
        for pair in survivors[:self.MAX_VETTED_PER_CHAIN]:
            try:
                opportunity, reason = await self._analyze_opportunity(pair)
            except Exception as e:
                logger.error("analysis of %s failed: %s", pair.get('token_symbol'), e, exc_info=True)
                opportunity, reason = None, 'analysis error'
            if opportunity:
                out.append(opportunity)
            else:
                rejected[reason.split(':')[0]] += 1
                logger.debug("%s rejected: %s", pair['token_symbol'], reason)
        if len(survivors) > self.MAX_VETTED_PER_CHAIN:
            rejected['not vetted this cycle'] += len(survivors) - self.MAX_VETTED_PER_CHAIN
        return out

    def _market_reject(self, pair: Dict) -> Optional[str]:
        chain, liquidity = pair['chain'], pair['liquidity_usd']
        key = position_key(chain, pair['token_address'])
        if any(k.split('#')[0] == key for k in self.active_positions):
            return 'already held'
        record = self.recently_closed.get(key)
        if record and not record.is_cooled_down(
                timedelta(minutes=self._cfg('risk_management', 'position_cooldown_minutes', 30)),
                timedelta(minutes=self.knobs['loss_reentry_cooldown_minutes'])):
            return 'cooldown'
        if pair['token_address'].lower() in self.blacklisted_tokens:
            return 'blacklisted'
        if pair['price_usd'] <= 0:
            return 'no price'
        if self._cfg('portfolio', 'max_position_size_usd', 10) / pair['price_usd'] >= self.MAX_TOKENS:
            return 'price too small to book'
        if liquidity < self._cfg('chain', f'{chain}_min_liquidity', 3000):
            return 'low liquidity'
        if pair['volume_24h'] < liquidity * self.knobs['min_vol_liq_ratio']:
            return 'ghost pool'
        age = pair.get('age_minutes')
        if age is None or age < self.knobs['min_token_age_minutes']:
            return 'too new or age unknown'
        if abs(pair.get('price_change_5m') or 0) > self.MAX_5M_MOVE_PCT:
            return 'price spike'
        return None

    async def _analyze_opportunity(
            self, pair: Dict) -> Tuple[Optional[TradingOpportunity], str]:
        """(opportunity, '') or (None, reason)."""
        chain = pair['chain']
        safety = await self.risk_manager.safety.check(pair['token_address'], chain)
        if safety.verified is False and self.knobs['block_unverified_contracts']:
            unsafe = 'unverified contract'
        else:
            unsafe = safety.reject_reason(live=not self.dry_run)
        # Paper trading records what live would refuse, except confirmed traps.
        if unsafe and (not self.dry_run or safety.blockers):
            return None, f'token safety: {unsafe}'
        risk = await self.risk_manager.analyze_token(pair['token_address'], chain=chain, pair=pair)
        score = self._calculate_opportunity_score(pair, risk)
        minimum = self._cfg('trading', 'solana_min_opportunity_score' if chain == 'solana'
                            else 'min_opportunity_score', 0.25)
        if score < minimum:
            return None, f'score: {score:.3f} below {minimum}'

        if not self.dry_run:
            reason = self._live_unsupported(pair)
            if reason:
                return None, f'not tradable live: {reason}'

        size = await self._calculate_position_size(pair, risk)
        if size <= 0:
            return None, 'size below minimum'
        cost = await self._round_trip_cost(pair, size, safety)
        if cost > self.knobs['max_round_trip_cost_pct']:
            return None, f'round-trip cost: {cost:.1%}'

        ml = await self._ml_predict_opportunity(pair, risk)
        if ml and ml['rug_probability'] > 0.5:
            return None, f"ML rug veto: {ml['rug_probability']:.2f}"
        return TradingOpportunity(pair, score, risk, size, {
            'safety': safety.as_metadata(), 'unverified': safety.verified is False,
            'would_block_live': unsafe, 'expected_round_trip_cost': round(cost, 5),
            'ml_source': 'ensemble' if ml else 'none', 'ml': ml}), ''

    @staticmethod
    def _calculate_opportunity_score(pair: Dict, risk_score: Optional[RiskScore]) -> float:
        """0..1. Ranks activity and safety; it does not predict returns."""
        if risk_score is None:
            return 0.0
        liquidity, volume = pair['liquidity_usd'], pair['volume_24h']
        if liquidity <= 0:
            return 0.0
        turnover = volume / liquidity
        momentum = min(max((pair.get('price_change_5m') or 0) / 20, 0.0), 1.0)
        age = pair.get('age_hours')
        freshness = max(0.0, 1 - age / 24) if age is not None else 0.0
        return (0.30 * min(volume / 250_000, 1)
                + 0.35 * (0.6 * min(liquidity / 50_000, 1) + 0.4 * min(turnover / 2, 1))
                + 0.10 * momentum
                + 0.20 * (1 - risk_score.overall_risk)
                + 0.05 * freshness)

    async def _calculate_position_size(self, pair: Dict, risk: RiskScore) -> float:
        stop, _ = self._position_sl_tp()
        size = float(await self.risk_manager.calculate_position_size(SizingRequest(
            pair['token_address'], pair['chain'], pair['price_usd'], pair['liquidity_usd'],
            risk), stop)) * self._get_chain_weight(pair['chain'])
        return size if size >= self._cfg('portfolio', 'min_position_size_usd', 5) else 0.0

    def _lp_fee(self) -> float:
        return self._cfg('trading', 'dex_fee_bps', 30) / 10_000

    async def _round_trip_cost(self, pair: Dict, size: float, safety) -> float:
        return costs.round_trip_cost(
            size, pair['liquidity_usd'],
            await self.gas.usd(pair['chain'], costs.BUY_GAS_UNITS),
            await self.gas.usd(pair['chain'], costs.SELL_GAS_UNITS),
            safety.buy_tax or 0.0, safety.sell_tax or 0.0, self._lp_fee())

    @staticmethod
    def _live_unsupported(pair: Dict) -> Optional[str]:
        """The executor swaps wrapped native against the token on one V2 router."""
        from trading.executors.base_executor import CHAINS
        spec = CHAINS.get(pair['chain'])
        if spec is None:
            return f"no live executor for {pair['chain']}"
        if pair['quote_address'].lower() != spec.wrapped_native.lower():
            return 'pool is not quoted in the native token'
        if any(label in ('v3', 'v4', 'clmm', 'dlmm') for label in pair['labels']):
            return 'concentrated-liquidity pool'
        return None

    # ---- machine learning (optional veto) -------------------------------

    async def _load_ensemble(self) -> None:
        """Use the ensemble only when trained AND better than a coin flip."""
        self._ml_checked = True
        self.ensemble_predictor = None
        if not _truthy((self.config.get('general') or {}).get('ml_enabled', False)):
            return
        rows = await self._fetch("SELECT value FROM config_settings WHERE "
                                 "config_type = 'ml_models' AND key = 'ensemble_version'")
        try:
            auc = float(json.loads(rows[0]['value'])['cv_metrics']['rug_label']['auc_mean'])
        except (IndexError, KeyError, TypeError, ValueError):
            logger.info("ML: no validated ensemble recorded; trading without it")
            return
        floor = self._cfg('ml_models', 'ml_quality_auc_floor', 0.6)
        if auc < floor:
            logger.warning("ML: rug AUC %.3f is below %.2f; ensemble ignored", auc, floor)
            return
        # Imported here: the ML stack costs hundreds of MB.
        from ml.models.ensemble_model import EnsemblePredictor
        predictor = await asyncio.to_thread(EnsemblePredictor, str(REPO_ROOT / 'models'))
        if predictor.is_trained:
            self.ensemble_predictor = predictor
            logger.info("ML: ensemble active as rug veto (AUC %.3f)", auc)

    async def _ml_predict_opportunity(self, pair: Dict, risk: RiskScore) -> Optional[Dict]:
        """Prediction of a validated ensemble, else None. Never a guess."""
        if not self._ml_checked:
            await self._load_ensemble()
        if self.ensemble_predictor is None:
            return None
        from ml.feature_builder import build_ml_feature_dict
        result = await self.ensemble_predictor.predict_decoupled(
            pair['token_address'], pair['chain'], build_ml_feature_dict(pair, risk, None))
        if result.get('error'):
            logger.warning("ML prediction failed: %s", result['error'])
            return None
        return {k: float(result[k]) for k in ('pump_probability', 'rug_probability', 'confidence')}

    async def _retrain_models(self) -> None:
        """Run scripts/train_ensemble.py on a schedule (off by default)."""
        cfg = self.config.get('ml_models') or {}
        while not self._stop.is_set():
            await self._pause(max(1.0, _num(cfg.get('ml_retrain_interval_hours'), 24)) * 3600)
            if self._stop.is_set() or not _truthy(cfg.get('ml_retrain_enabled', False)):
                continue
            days = int(_num(cfg.get('ml_retrain_days'), 90))
            try:
                rows = await self._fetch(
                    "SELECT COUNT(*) AS n FROM trades WHERE status = 'closed' "
                    "AND exit_timestamp > NOW() - make_interval(days => $1)", days)
                if rows[0]['n'] < _num(cfg.get('ml_retrain_min_trades'), 50):
                    logger.info("retraining skipped: only %d closed trades", rows[0]['n'])
                    continue
                process = await asyncio.create_subprocess_exec(
                    sys.executable, str(REPO_ROOT / 'scripts' / 'train_ensemble.py'),
                    '--days', str(days),
                    cwd=str(REPO_ROOT), stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT)
                try:
                    output, _ = await asyncio.wait_for(process.communicate(), 1800)
                finally:
                    if process.returncode is None:
                        process.kill()
                logger.info("retraining ended with %s", process.returncode)
                if process.returncode == 0:
                    self._ml_checked = False
                else:
                    logger.warning("retraining output: %s", output.decode()[-1500:])
            except Exception as e:
                logger.error("retraining failed: %s", e)

    # ---- entry ----------------------------------------------------------

    async def _execute_opportunity(self, opportunity: TradingOpportunity) -> Optional[str]:
        """Enter. Returns the reason when it did not."""
        async with self._entry_lock:
            pair = opportunity.pair
            key = position_key(opportunity.chain, opportunity.token_address)
            if key in self.active_positions:
                return 'already held'
            reason = await self._final_safety_checks(opportunity)
            if reason:
                return reason
            fresh = await self.dex_collector.get_pair_data(pair['pair_address'], pair['chain'])
            if not fresh or fresh['price_usd'] <= 0:
                return 'no fresh quote'
            if fresh['price_usd'] > pair['price_usd'] * (1 + self.MAX_ENTRY_DRIFT):
                return 'price ran away'
            if fresh['liquidity_usd'] < pair['liquidity_usd'] * 0.8:
                return 'liquidity is being pulled'
            opportunity.pair = pair = {**pair, **fresh, 'chain': pair['chain']}
            position = self._new_position(key, opportunity)
            if self.dry_run:
                return await self._enter_paper(position, opportunity)
            return await self._enter_live(position, opportunity)

    async def _final_safety_checks(self, opportunity: TradingOpportunity) -> Optional[str]:
        """Last look before money is committed; the only gate live entries
        cannot get around."""
        if is_global_kill_switch() or is_module_paused('dex'):
            return 'trading halted'
        if self.dry_run:
            return None
        if self._effective_dry_run():
            return 'live execution is switched off'
        ok, reason = await entries_allowed('dex', live=True)
        if not ok:
            return f'live gate: {reason}'
        if opportunity.metadata.get('unverified') and self.knobs['block_unverified_contracts']:
            return 'contract is not verified'
        ok, reason = await self.risk_manager.validate_trade(
            opportunity.token_address, opportunity.size_usd, chain=opportunity.chain)
        return None if ok else f'risk manager: {reason}'

    def _new_position(self, key: str, opportunity: TradingOpportunity) -> Dict:
        pair = opportunity.pair
        stop, target = self._position_sl_tp()
        metadata = {
            'token_symbol': pair['token_symbol'], 'is_dry_run': self.dry_run,
            'entry_strategy': 'momentum', 'opportunity_score': round(opportunity.score, 4),
            'pair': {k: v for k, v in pair.items() if not isinstance(v, (list, dict))},
            'pair_address': pair['pair_address'],
            # Kept whole: scripts/train_ensemble.py learns from it.
            'risk_score': {**asdict(opportunity.risk_score),
                           'overall_risk': opportunity.risk_score.overall_risk},
            'entry_market_price': pair['price_usd'], 'current_price': pair['price_usd'],
            'liquidity_usd': pair['liquidity_usd'],
            'stop_loss_percentage': stop, 'take_profit_percentage': target,
            **opportunity.metadata,
        }
        return {
            'key': key, 'trade_id': f"dex_{uuid.uuid4().hex[:16]}",
            'token_address': pair['token_address'], 'token_symbol': pair['token_symbol'],
            'chain': pair['chain'], 'pair_address': pair['pair_address'],
            'entry_price': pair['price_usd'], 'entry_market_price': pair['price_usd'],
            'amount': 0.0, 'entry_value': opportunity.size_usd, 'entry_gas': 0.0,
            'entry_time': _utcnow(), 'stop_loss_percentage': stop,
            'take_profit_percentage': target,
            'sell_tax': _num((metadata.get('safety') or {}).get('sell_tax'), 0.0),
            'current_price': pair['price_usd'], 'liquidity_usd': pair['liquidity_usd'],
            'max_profit_pct': 0.0, 'pnl_percentage': 0.0, 'unrealized_pnl': 0.0,
            'last_price_at': time.monotonic(), 'persisted_at': time.monotonic(),
            'is_dry_run': self.dry_run, 'strategy': {'name': 'momentum'},
            'entry_pending': False, 'metadata': metadata,
        }

    async def _save_entry(self, position: Dict, risk: RiskScore, slippage: float = 0.0) -> None:
        ml = position['metadata'].get('ml') or {}
        await self.db.save_trade({
            'trade_id': position['trade_id'], 'token_address': position['token_address'],
            'chain': position['chain'], 'side': 'buy',
            'entry_price': position['entry_price'], 'amount': position['amount'],
            'usd_value': position['entry_value'], 'gas_fee': position['entry_gas'],
            'slippage': slippage, 'strategy': 'momentum', 'risk_score': risk.overall_risk,
            'ml_confidence': ml.get('confidence', 0.0),
            'entry_timestamp': position['entry_time'], 'status': 'open',
            'metadata': _jsonable(position['metadata'])})

    async def _enter_paper(self, position: Dict, opportunity: TradingOpportunity) -> Optional[str]:
        pair, safety = opportunity.pair, opportunity.metadata['safety']
        fill = costs.buy_fill(
            pair['price_usd'], opportunity.size_usd, pair['liquidity_usd'],
            await self.gas.usd(pair['chain'], costs.BUY_GAS_UNITS),
            safety.get('buy_tax') or 0.0, self._lp_fee())
        position.update(entry_price=fill.price, amount=fill.amount, entry_gas=fill.gas_usd)
        position['metadata']['entry_fill'] = fill.as_metadata()
        try:
            await self._save_entry(position, opportunity.risk_score, fill.slippage)
        except Exception as e:
            logger.error("paper entry not recorded, dropped: %s", e)
            return 'database error'
        self._opened(position)
        return None

    def _opened(self, position: Dict) -> None:
        self.active_positions[position['key']] = position
        self._entries_today += 1
        self.stats['total_trades'] += 1
        self._mark(position)
        self._announce_entry(position)
        self._wake_monitor.set()

    def _announce_entry(self, position: Dict) -> None:
        kind = 'PAPER' if position['is_dry_run'] else 'LIVE'
        text = (f"{kind} BUY {position['token_symbol']} on {position['chain']}: "
                f"${position['entry_value']:.2f} at ${position['entry_price']:.10g} "
                f"(gas ${position['entry_gas']:.4f})")
        logger.info(text)
        log_trade_entry(position['chain'].upper(), position['token_symbol'],
                        position['token_address'], position['trade_id'], position['entry_price'],
                        position['amount'], position['entry_value'], kind.lower())
        self._notify('trade_alert', text)

    # ---- live execution -------------------------------------------------

    async def _executor(self, chain: str):
        if chain not in self._executors:
            factory = self._executor_factory
            if factory is None:
                from trading.executors.base_executor import TradeExecutor as factory
            executor = factory({
                'chain': chain, 'DRY_RUN': self.dry_run,
                'rpc_urls': self.chain_rpc_urls.get(chain) or [],
                'private_key': (self.config.get('security') or {}).get('private_key'),
                'max_gas_price': self._cfg('gas_price', 'max_gas_price', 50),
                **{k: self.knobs[k] for k in ('tx_replace_after_seconds', 'max_exit_gas_price',
                                              'max_exit_fee_growth')}})
            await executor.initialize()
            self._executors[chain] = executor
        return self._executors[chain]

    async def _enter_live(self, position: Dict, opportunity: TradingOpportunity) -> Optional[str]:
        from trading.executors.base_executor import TradeOrder
        chain, pair = position['chain'], opportunity.pair
        native_usd = await self._native_usd_price(chain)
        if not native_usd:
            return 'native price unknown'
        executor = await self._executor(chain)
        native = opportunity.size_usd / native_usd
        gas_usd = await self.gas.usd(chain, costs.BUY_GAS_UNITS + costs.SELL_GAS_UNITS)
        # Never spend the gas needed to get out again.
        needed = native + 2 * gas_usd / native_usd
        balance = await executor.native_balance()
        if balance < needed:
            return f'wallet balance: {balance:.5f} native, {needed:.5f} needed'

        position['metadata']['native_usd'] = native_usd
        position['closing'] = True   # nothing to sell until the buy is mined

        async def on_broadcast(tx_hash: str, deadline_ts: int, record: Dict) -> None:
            if position['metadata'].get('entry_tx'):
                return await self._track_replacement(position, 'entry_tx')(
                    tx_hash, deadline_ts, record)
            position['metadata']['entry_tx'] = {'tx_hash': tx_hash, 'deadline_ts': deadline_ts,
                                                'pending': True, 'record': record}
            await self._save_entry(position, opportunity.risk_score)
            self.active_positions[position['key']] = position

        result = await executor.execute(TradeOrder(
            token_address=position['token_address'], side='buy', native_amount=native,
            token_amount=opportunity.size_usd / pair['price_usd'],
            slippage=min(max(self._cfg('trading', 'live_entry_slippage_pct', 0.05), 0.001), 0.5),
        ), on_broadcast)
        return await self._book_live_entry(position, result)

    def _track_replacement(self, position: Dict, slot: str):
        """Broadcast hook for the later versions of a transaction."""
        async def on_broadcast(tx_hash: str, deadline_ts: int, record: Dict) -> None:
            position['metadata'][slot].update(tx_hash=tx_hash, record=record)
            saved = await self._store(position, {})
            # Losing track of a mined buy would lose the tokens. A sale must
            # not wait for the database.
            if not saved and slot == 'entry_tx':
                raise RuntimeError('the replacement could not be recorded')
        return on_broadcast

    async def _book_live_entry(self, position: Dict, result) -> Optional[str]:
        """Apply the outcome of a buy, fresh or picked up after a restart."""
        metadata, key = position['metadata'], position['key']
        if result.pending:
            position['closing'] = False
            position['entry_pending'] = True
            return f'buy pending: {result.tx_hash}'
        position['entry_pending'] = False
        native_usd = _num(metadata.get('native_usd'), 0.0)
        gas_usd = result.gas_native * native_usd
        if result.success:
            value = result.native_amount * native_usd
            expected = position['entry_value'] / position['entry_market_price']
            position.update(amount=result.token_amount, entry_value=value,
                            entry_price=value / result.token_amount, entry_gas=gas_usd)
            metadata['entry_tx'] = {'tx_hash': result.tx_hash}
            await self._store(position, {
                'entry_price': position['entry_price'], 'amount': result.token_amount,
                'usd_value': value, 'gas_fee': gas_usd,
                'slippage': max(min(1 - result.token_amount / expected, 9.0), -9.0)
                if expected else 0.0})
            position['closing'] = False
            self.risk_manager.update_trade_metrics({'success': True, 'slippage_bps': None})
            self._opened(position)
            return None

        if not result.skipped:
            self.stats['failed_trades'] += 1
            self.risk_manager.update_trade_metrics({'success': False})
        if result.tx_hash and result.error == 'mined, but no fill found in the receipt':
            position['closing'] = False
            await self._needs_attention(position, 'the buy was mined but its fill is unreadable')
            return result.error
        self.active_positions.pop(key, None)
        if metadata.get('entry_tx'):
            metadata['entry_tx'] = {'tx_hash': result.tx_hash, 'error': result.error}
            position['amount'] = 0.0
            await self._store(position, {
                'status': 'failed', 'gas_fee': gas_usd, 'profit_loss': -gas_usd,
                'profit_loss_percentage': 0.0, 'exit_timestamp': _utcnow()})
            self.portfolio_manager.book(-gas_usd)
        self._notify('warning', f"Live buy of {position['token_symbol']} failed: {result.error}")
        return f'buy failed: {result.error}'

    async def _store(self, position: Dict, updates: Dict) -> bool:
        """Write to the trade row; on failure keep the update and let the
        monitor retry, because the money has already moved."""
        merged = {**(position.pop('unsaved', None) or {}), **updates}
        try:
            await self.db.update_trade(position['trade_id'], {
                **merged, 'metadata': _jsonable(position['metadata'])})
            return True
        except Exception as e:
            position['unsaved'] = merged
            logger.error("trade %s not saved, will retry: %s", position['trade_id'], e)
            return False

    async def _needs_attention(self, position: Dict, reason: str) -> None:
        """Stop automatic exits of a position the bot can no longer judge."""
        if position['metadata'].get('needs_attention') == reason:
            return
        position['metadata']['needs_attention'] = reason
        await self._store(position, {})
        self._notify('critical', f"{position['token_symbol']} on {position['chain']} "
                                       f"(trade {position['trade_id']}): {reason}. Check the wallet.")

    async def _reconcile_live_positions(self) -> None:
        """Compare restored live positions with the wallet. Never closes any."""
        for position in list(self.active_positions.values()):
            metadata = position['metadata']
            if position['is_dry_run'] or position['entry_pending'] or metadata.get('exit_tx'):
                continue
            try:
                executor = await self._executor(position['chain'])
                held = await executor.token_balance(position['token_address'])
            except Exception as e:
                logger.warning("cannot reconcile %s: %s", position['token_symbol'], e)
                continue
            if held < position['amount'] * 0.01:
                await self._needs_attention(position, 'the wallet no longer holds these tokens')

    # ---- monitoring -----------------------------------------------------

    async def _monitor_loop(self) -> None:
        normal = max(2.0, self._cfg('position_management', 'position_update_interval_seconds', 10))
        while not self._stop.is_set():
            near_stop = False
            try:
                near_stop = await self._monitor_once()
            except Exception as e:
                logger.error("position monitor failed: %s", e, exc_info=True)
            delay = min(normal, max(2.0, self.knobs['watchdog_fast_poll_seconds'])) \
                if near_stop else normal
            self._wake_monitor.clear()
            waiters = [asyncio.create_task(self._stop.wait()),
                       asyncio.create_task(self._wake_monitor.wait())]
            try:
                await asyncio.wait(waiters, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for waiter in waiters:
                    waiter.cancel()

    async def _monitor_once(self) -> bool:
        """Refresh every position and start the exits that are due. Exits run
        as tasks: one waiting for its receipt must not delay the others."""
        by_chain: Dict[str, List[Dict]] = {}
        for position in list(self.active_positions.values()):
            if position.get('closing'):
                continue
            if position.get('unsaved') is not None:
                await self._store(position, {})
            if self._in_flight(position):
                if time.monotonic() < position.get('retry_exit_at', 0):
                    continue
                position['closing'] = True
                self._spawn(self._settle(position), f"dex_settle_{position['trade_id']}")
                continue
            by_chain.setdefault(position['chain'], []).append(position)

        near_stop = False
        for chain, positions in by_chain.items():
            quotes = await self.dex_collector.get_pairs_data(
                [p['pair_address'] for p in positions if p['pair_address']], chain)
            for position in positions:
                quote = quotes.get((position['pair_address'] or '').lower())
                try:
                    near_stop |= await self._check_position(position, quote)
                except Exception as e:
                    logger.error("check of %s failed: %s", position['trade_id'], e, exc_info=True)
        return near_stop

    async def _check_position(self, position: Dict, quote: Optional[Dict]) -> bool:
        if not self._accept_quote(position, quote):
            await self._handle_missing_price(position)
            return False
        self._mark(position)
        if time.monotonic() - position['persisted_at'] >= self.PERSIST_EVERY_S:
            await self._try_persist_mark(position)
        if position['metadata'].get('needs_attention'):
            return False
        should_exit, reason = self._check_exit_conditions(position)
        if should_exit:
            self._start_close(position, reason)
            return False
        stop = -self._stop_trigger(position) * 100
        band = self._cfg('risk_management', 'sl_fast_poll_band_pct', 0.04) * 100
        return position['move_percentage'] <= stop + band

    @staticmethod
    def _accept_quote(position: Dict, quote: Optional[Dict]) -> bool:
        """Take over a quote. A jump of 3x either way, or a pool reported as
        empty, has to show up twice before anything is sold on it."""
        if not quote or quote['price_usd'] <= 0:
            return False
        price, liquidity, last = quote['price_usd'], quote['liquidity_usd'], position['current_price']
        odd = liquidity <= 0 or (last > 0 and not last / 3 < price < last * 3)
        previous = position.pop('odd_quote', None)
        if odd:
            confirmed = previous is not None and 0.7 < price / previous[0] < 1.43 \
                and (liquidity <= 0) == (previous[1] <= 0)
            if not confirmed:
                position['odd_quote'] = (price, liquidity)
                return True  # keep managing on the last good quote
        position.update(current_price=price, liquidity_usd=liquidity,
                        last_price_at=time.monotonic())
        position['metadata'].update(current_price=price, liquidity_usd=liquidity,
                                    _last_price_update=_utcnow().isoformat())
        for flag in ('price_stale', 'price_stale_reason'):
            position['metadata'].pop(flag, None)
        return True

    def _mark(self, position: Dict) -> None:
        """Net value if sold now, and the gross price move that drives exits."""
        fill = self._exit_fill(position, 0.0)
        result = costs.net_pnl(position['entry_value'], fill.value_usd, position['entry_gas'])
        position['unrealized_pnl'] = result['profit_loss']
        position['pnl_percentage'] = result['profit_loss_percentage']
        entry = position['entry_market_price']
        position['move_percentage'] = (position['current_price'] / entry - 1) * 100 if entry else 0.0
        position['max_profit_pct'] = max(position['max_profit_pct'], position['move_percentage'])
        position['metadata']['max_profit_pct'] = round(position['max_profit_pct'], 4)

    def _exit_fill(self, position: Dict, gas_usd: float) -> costs.Fill:
        return costs.sell_fill(position['current_price'], position['amount'],
                               position['liquidity_usd'], gas_usd, position['sell_tax'],
                               self._lp_fee())

    def _stop_trigger(self, position: Dict) -> float:
        """The stop fires a little early because the fill comes later."""
        stop = position['stop_loss_percentage']
        buffer = self._cfg('risk_management', 'sl_trigger_buffer_pct', 0.02)
        return stop - min(max(buffer, 0.0), stop / 2)

    def _check_exit_conditions(self, position: Dict) -> Tuple[bool, str]:
        move, peak = position['move_percentage'], position['max_profit_pct']
        if move <= -self._stop_trigger(position) * 100:
            return True, 'stop_loss'
        if move >= position['take_profit_percentage'] * 100:
            return True, 'take_profit'
        section = self.config.get('position_management') or {}
        if (_truthy(section.get('trailing_stop_enabled', True))
                and peak >= self._cfg('position_management', 'trailing_stop_activation', 10)):
            trail = self._cfg('position_management', 'trailing_stop_percent', 6)
            for level, tighter in ((50, 2.0), (30, 3.0), (15, 5.0)):
                if peak >= level:
                    trail = min(trail, tighter)
                    break
            if move <= peak - trail:
                return True, 'trailing_stop'
        held = (_utcnow() - position['entry_time']).total_seconds() / 60
        if held >= self._cfg('position_management', 'max_hold_time_minutes', 60):
            return True, 'time_limit'
        return False, ''

    async def _handle_missing_price(self, position: Dict) -> None:
        """The pair is gone, or the feed is."""
        silent_min = (time.monotonic() - position['last_price_at']) / 60
        limit = max(1.0, self.knobs['max_price_outage_minutes'])
        if silent_min < min(5.0, limit):
            return
        metadata = position['metadata']
        if not metadata.get('price_stale'):
            metadata['price_stale'] = True
            metadata['price_stale_reason'] = f'no price for {silent_min:.0f} minutes'
            logger.warning("%s: %s", position['token_symbol'], metadata['price_stale_reason'])
            await self._try_persist_mark(position)
        if silent_min < limit:
            return
        if not self.dex_collector.price_feed_up():
            if position['is_dry_run']:
                return   # nothing at risk; wait for the feed
            if not position.get('blind_alerted'):
                position['blind_alerted'] = True
                self._notify('critical', f"No price source for live position "
                                   f"{position['token_symbol']}; selling it.")
            self._start_close(position, 'price_feed_down')
            return
        # The API answers but no longer lists the pool. Follow a migration to
        # another pool; without one the tokens are worth nothing.
        try:
            others = await self.dex_collector.get_token_pairs(
                position['token_address'], position['chain'], strict=True)
        except ConnectionError:
            return   # unknown is not "gone"; asked again at the next check
        usable = [p for p in others if p['liquidity_usd'] > 0 and p['price_usd'] > 0
                  and p['token_address'].lower() == position['token_address'].lower()]
        if usable:
            position['pair_address'] = metadata['pair_address'] = usable[0]['pair_address']
            self._accept_quote(position, usable[0])
            return
        position.update(current_price=0.0, liquidity_usd=0.0)
        self._start_close(position, 'pool_vanished')

    # ---- exit -----------------------------------------------------------

    def _start_close(self, position: Dict, reason: str) -> None:
        if position.get('closing') or time.monotonic() < position.get('retry_exit_at', 0):
            return
        self._spawn(self._close_position(position, reason), f"dex_close_{position['trade_id']}")

    async def _close_position(self, position: Dict, reason: str) -> bool:
        """Close once. Concurrent callers get False while a close is running."""
        if position.get('closing') or position['key'] not in self.active_positions:
            return False
        position['closing'] = True
        try:
            if position['is_dry_run']:
                gas = await self.gas.usd(position['chain'], costs.SELL_GAS_UNITS)
                fill = self._exit_fill(position, gas)
                return await self._book_exit(position, reason, fill.value_usd, gas,
                                             {'exit_fill': fill.as_metadata()})
            return await self._close_live(position, reason)
        except Exception as e:
            logger.error("close of %s failed: %s", position['trade_id'], e, exc_info=True)
            self._delay_exit(position)
            return False
        finally:
            position['closing'] = False

    async def close_position(self, token_address: str, reason: str = 'manual') -> bool:
        """Close by position key, trades.id, trade_id or token address."""
        wanted = str(token_address).lower()
        matches = [p for k, p in list(self.active_positions.items())
                   if wanted in (k.lower(), str(p.get('id')), p['trade_id'].lower(),
                                 p['token_address'].lower())]
        if not matches:
            return False
        return all([await self._close_position(p, reason) for p in matches])

    async def _book_exit(self, position: Dict, reason: str, proceeds: float, gas_usd: float,
                         extra: Dict) -> bool:
        """Record a finished sale. False when a paper close could not be saved:
        it stays open and is tried again."""
        gas = position['entry_gas'] + gas_usd
        result = costs.net_pnl(position['entry_value'], proceeds, gas)
        pnl, pct = result['profit_loss'], result['profit_loss_percentage']
        metadata = position['metadata']
        metadata.update(extra, close_reason=reason, closed_simulated=position['is_dry_run'],
                        gross_pnl=round(position['entry_market_price'] and
                                        (position['current_price'] - position['entry_market_price'])
                                        * position['amount'], 6))
        updates = {
            'exit_price': proceeds / position['amount'] if position['amount'] else 0.0,
            'exit_timestamp': _utcnow(), 'gas_fee': gas, 'profit_loss': pnl,
            'profit_loss_percentage': pct, 'status': 'closed'}
        saved = await self._store(position, updates)
        if not saved:
            if position['is_dry_run']:
                position.pop('unsaved', None)
                self._delay_exit(position)
                return False
            # Sold on-chain. Retry the bookkeeping, never the sale.
            self._spawn(self._save_until_done(position), f"dex_save_{position['trade_id']}")
            self._notify('critical', f"{position['token_symbol']} was sold but the database "
                                           f"write failed; retrying (tx {metadata.get('exit_tx')}).")

        self.active_positions.pop(position['key'], None)
        self.portfolio_manager.book(pnl)
        self.recently_closed[position_key(position['chain'], position['token_address'])] = \
            ClosedPositionRecord(_utcnow(), pnl, reason)
        if len(self.recently_closed) > 5000:
            for old in list(self.recently_closed)[:1000]:
                del self.recently_closed[old]
        self.stats['closed_trades'] += 1
        self.stats['successful_trades'] += pnl > 0
        self.stats['total_profit'] += pnl
        self.risk_manager.update_trade_metrics({'success': True, 'profit': pnl})

        minutes = int((_utcnow() - position['entry_time']).total_seconds() / 60)
        text = (f"{'PAPER' if position['is_dry_run'] else 'LIVE'} SELL {position['token_symbol']} "
                f"on {position['chain']}: {reason}, net ${pnl:+.2f} ({pct:+.2f}%) after "
                f"{minutes} min")
        logger.info(text)
        log_trade_exit(position['chain'].upper(), position['token_symbol'], position['trade_id'],
                       position['entry_price'], updates['exit_price'], pnl, pct, reason, minutes)
        self._notify('trade_alert', text)
        return True

    async def _save_until_done(self, position: Dict) -> None:
        delay = 5
        while not self._stop.is_set() and not await self._store(position, {}):
            await self._pause(delay)
            delay = min(delay * 2, 300)

    def _delay_exit(self, position: Dict) -> None:
        failures = position['exit_failures'] = position.get('exit_failures', 0) + 1
        position['retry_exit_at'] = time.monotonic() + min(5 * 2 ** failures, 300)

    @staticmethod
    def _in_flight(position: Dict) -> bool:
        """A transaction of this position may still land; _settle follows it."""
        return bool(position['entry_pending'] or position['metadata'].get('exit_tx')
                    or position['metadata'].get('approval_tx'))

    async def _close_live(self, position: Dict, reason: str) -> bool:
        from trading.executors.base_executor import TradeOrder
        if self._in_flight(position):
            logger.warning("%s: not sold again (%s), its last transaction is not mined yet",
                           position['token_symbol'], reason)
            return False
        if self.dry_run or is_global_kill_switch():
            self._delay_exit(position)
            if not position.get('halted_alerted'):
                position['halted_alerted'] = True
                self._notify('critical', f"{position['token_symbol']} should be sold "
                                   f"({reason}) but live execution is switched off.")
            return False
        chain = position['chain']
        # A slightly old native price only colours the report; the sale itself
        # must not wait for a price feed.
        native_usd = await self._native_usd_price(chain) or (
            self._last_native.get(chain, (0, 0))[0]
            or _num(position['metadata'].get('native_usd'), 0.0))
        failures = position.get('exit_failures', 0)
        base = min(max(self._cfg('trading', 'live_exit_slippage_pct', 0.05), 0.001), 0.5)
        order = TradeOrder(
            token_address=position['token_address'], side='sell',
            token_amount=position['amount'],
            # Router quotes ignore the token's own transfer tax.
            slippage=max(base, min(base * (1 + failures) + position['sell_tax'],
                                   self.MAX_EXIT_SLIPPAGE)))

        async def on_broadcast(tx_hash: str, deadline_ts: int, record: Dict) -> None:
            slot = 'approval_tx' if record and record['kind'] == 'approval' else 'exit_tx'
            position['metadata'][slot] = {
                'tx_hash': tx_hash, 'deadline_ts': deadline_ts, 'reason': reason,
                'native_usd': native_usd, 'record': record}
            await self._store(position, {})

        result = await (await self._executor(chain)).execute(order, on_broadcast)
        if result.approval_pending:
            return False   # metadata.approval_tx makes the monitor settle it
        position['metadata'].pop('approval_tx', None)
        return await self._book_live_exit(position, reason, native_usd, result)

    async def _book_live_exit(self, position: Dict, reason: str, native_usd: float,
                              result) -> bool:
        metadata = position['metadata']
        gas_usd = result.gas_native * native_usd
        if result.success:
            return await self._book_exit(position, reason, result.native_amount * native_usd,
                                         gas_usd, {'exit_tx': {'tx_hash': result.tx_hash}})
        if result.pending:   # metadata.exit_tx makes the monitor settle it
            if gas_usd:      # the approval is mined and paid already
                position['entry_gas'] += gas_usd
                await self._store(position, {'gas_fee': position['entry_gas']})
            return False
        metadata.pop('exit_tx', None)
        position['entry_gas'] += gas_usd    # a reverted sale still costs gas
        self._delay_exit(position)
        await self._store(position, {'gas_fee': position['entry_gas']})
        if result.tx_hash and result.error == 'mined, but no fill found in the receipt':
            await self._needs_attention(position, 'the sale was mined but its fill is unreadable')
        elif result.error == 'wallet holds none of this token':
            await self._needs_attention(position, 'the wallet no longer holds these tokens')
        elif not result.skipped:
            self.risk_manager.update_trade_metrics({'success': False})
            if position['exit_failures'] in (1, 3) or position['exit_failures'] % 10 == 0:
                self._notify('critical', f"Sale of {position['token_symbol']} failed "
                                   f"{position['exit_failures']}x: {result.error}. Retrying.")
        return False

    async def _settle(self, position: Dict) -> None:
        """Follow up a transaction that was still unmined when last seen."""
        try:
            metadata = position['metadata']
            executor = await self._executor(position['chain'])
            if position['entry_pending']:
                tx = metadata['entry_tx']
                result = await executor.settle(
                    'buy', position['token_address'], tx['tx_hash'], tx['deadline_ts'],
                    tx.get('record'), self._track_replacement(position, 'entry_tx'))
                await self._book_live_entry(position, result)
            elif metadata.get('approval_tx'):
                tx = metadata['approval_tx']
                gas = await executor.settle_approval(
                    tx['record'], self._track_replacement(position, 'approval_tx'))
                if gas is not None:   # decided, so go on with the sale
                    metadata.pop('approval_tx')
                    position['entry_gas'] += gas * tx['native_usd']
                    await self._store(position, {'gas_fee': position['entry_gas']})
                    await self._close_live(position, tx['reason'])
            else:
                tx = metadata['exit_tx']
                result = await executor.settle(
                    'sell', position['token_address'], tx['tx_hash'], tx['deadline_ts'],
                    tx.get('record'), self._track_replacement(position, 'exit_tx'))
                await self._book_live_exit(position, tx['reason'], tx['native_usd'], result)
        except Exception as e:
            logger.warning("cannot settle %s yet: %s", position['trade_id'], e)
            self._delay_exit(position)
        finally:
            position['closing'] = False

    async def emergency_close_all_positions(self) -> Dict[str, bool]:
        positions = list(self.active_positions.values())
        results = await asyncio.gather(
            *(self._close_position(p, 'emergency_exit') for p in positions))
        return {p['trade_id']: ok for p, ok in zip(positions, results, strict=True)}

    # ---- dashboard interface --------------------------------------------

    async def _close_flag_loop(self) -> None:
        """The dashboard asks for a close with logs/.close_dex_<trades.id>."""
        while not self._stop.is_set():
            for flag in list(LOG_DIR.glob(f'{CLOSE_FLAG_PREFIX}*')):
                await self._process_close_flag(flag)
            await self._pause(5)

    async def _process_close_flag(self, flag: Path) -> None:
        wanted = flag.name[len(CLOSE_FLAG_PREFIX):]
        try:
            if wanted.isdigit():
                rows = await self._fetch(
                    "SELECT trade_id FROM trades WHERE id = $1 AND status = 'open'", int(wanted))
                position = next((p for p in self.active_positions.values()
                                 if rows and p['trade_id'] == rows[0]['trade_id']), None)
                if position is None:
                    logger.warning("close request %s: no such open position", wanted)
                elif position['entry_pending']:
                    return   # keep the flag until the buy is decided
                else:
                    position['retry_exit_at'] = 0
                    self._spawn(self._close_position(position, 'manual_dashboard'),
                                f'dex_manual_{wanted}')
            else:
                logger.warning("ignored malformed close flag")
            flag.unlink(missing_ok=True)
        except Exception as e:   # keep the flag and try again
            logger.error("close request %s failed: %s", wanted, e)

    async def _sync_positions(self) -> None:
        await self._monitor_once()

    def block_status(self) -> Dict:
        breaker = self.risk_manager.get_circuit_breaker_status()
        reasons = [breaker['reason']] if breaker['is_blocked'] else []
        if is_module_paused('dex'):
            reasons.append('module paused')
        if is_global_kill_switch():
            reasons.append('kill switch')
        slots = int(self._cfg('portfolio', 'max_concurrent_positions', 4))
        return {
            'can_trade': not reasons, 'reasons': reasons,
            'positions_count': len(self.active_positions), 'max_positions': slots,
            'balance': round(self.portfolio_manager.balance, 2),
            'available_balance': round(self.portfolio_manager.get_available_balance(), 2),
            'consecutive_losses': self.risk_manager.consecutive_losses,
            'hours_until_reset': breaker['hours_until_reset']}

    async def get_stats(self) -> Dict:
        closed = self.stats['closed_trades']
        return {
            **self.stats, 'state': self.state.value, 'dry_run': self.dry_run,
            'active_positions': len(self.active_positions),
            'win_rate': self.stats['successful_trades'] / closed * 100 if closed else 0.0,
            'equity_usd': round(self.portfolio_manager.get_portfolio_value(), 2),
            'price_feed_up': self.dex_collector.price_feed_up(300),
            'collector': self.dex_collector.get_stats(),
            **{k: v for k, v in self.block_status().items() if k in ('can_trade', 'reasons')}}
