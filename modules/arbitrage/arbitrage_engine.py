"""Spatial arbitrage between Uniswap-V2 style pools of one EVM chain.

One tick reads every pool in a single multicall, sizes the best round trip per
token exactly, subtracts all costs and either records a paper trade or, with
every live switch open, sends one atomic flash-loan transaction.
"""
import asyncio
import json
import logging
import os
import statistics
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from core.dry_run import is_global_kill_switch, is_module_paused, should_skip_live
from modules.arbitrage.arbitrage_alerts import send_alert
from modules.arbitrage.chain_config import CHAINS, STABLES, TOKEN_DECIMALS, ChainConfig
from modules.arbitrage.evm_rpc import EvmRpc, RpcError
from modules.arbitrage.flash_loan import FlashLoanExecutor, PreparedTx, Refused
from modules.arbitrage.settings import ArbSettings, as_bool
from modules.arbitrage.v2_quotes import Pool, PoolBook, Route, best_route, eth_price_usd

PERSIST_INTERVAL_S = 60        # the dashboard calls the module down after 180 s
REPORT_INTERVAL_S = 3600
PAIR_REFRESH_S = 24 * 3600
GAS_PRICE_TTL_S = 30
MAX_BACKOFF_S = 300
# When nothing has come near break-even for this long, one look a minute is enough.
IDLE_AFTER_S = 1800
IDLE_SCAN_S = 60
IDLE_MARGIN_BPS = 20
# Unknown to the node after this long, a transaction was dropped or never sent.
DROPPED_AFTER_S = 900
# A lagging node can miss the receipt of a transaction another node has mined.
RECEIPT_GRACE_S = 120


@dataclass(frozen=True)
class Costing:
    """Everything a round trip costs, in WETH wei."""
    gross: int
    flash_fee: int
    gas: int
    slippage: int

    @property
    def net(self) -> int:
        return self.gross - self.flash_fee - self.gas - self.slippage


async def save_runtime_stats(db_pool, chain: str, stats: Dict[str, Any]) -> None:
    async with db_pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO arbitrage_runtime_stats (chain, updated_at, stats)
            VALUES ($1, NOW(), $2::jsonb)
            ON CONFLICT (chain) DO UPDATE SET updated_at = NOW(), stats = EXCLUDED.stats
            """, chain, json.dumps(stats, default=str))


class EVMArbitrageEngine:
    CHAIN = 'ethereum'
    LOGGER_NAME = 'EVMArbitrageEngine'

    def __init__(self, config: Dict[str, Any], db_pool):
        self.chain: ChainConfig = CHAINS[self.CHAIN]
        self.chain_name = self.chain.name
        self.chain_id = self.chain.chain_id
        self.chain_config = {'default_slippage_pct': self.chain.slippage_pct,
                             'flash_loan_fee_pct': self.chain.flash_fee_pct}
        self.logger = logging.getLogger(self.LOGGER_NAME)
        self.db_pool = db_pool
        self.config = dict(config)
        self.settings = ArbSettings.load(self.config, self.chain_name)
        self.rpc = EvmRpc(self.chain.rpc_provider, self.chain_id, self.chain.rpc_env_keys)
        self.book = self._new_book()
        self.risk_manager = None           # live stays shut until one is attached
        self.executor: Optional[FlashLoanExecutor] = None
        self.wallet_address: Optional[str] = None
        self.is_running = False
        self.last_loop_at: Optional[float] = None

        self._pairs_at: Optional[float] = None
        self._gas_price: Tuple[float, float] = (0.0, float('-inf'))   # wei, read at
        self._gas_samples: deque = deque(maxlen=40)
        self._eth_usd: Optional[float] = None
        self._gas_spend: deque = deque()   # (time, usd) of live broadcasts
        self._pending: Optional[dict] = None
        self._open_paper: Dict[str, float] = {}   # key -> last seen
        self._last_attempt: Dict[str, float] = {}
        self._near_seen: Dict[tuple, float] = {}
        self._near_misses: deque = deque(maxlen=20)
        self._near_miss_counters: Counter = Counter()
        self._margins: deque = deque(maxlen=2000)  # (time, bps short of break-even)
        self._best_seen: Optional[Tuple[float, str]] = None
        self._stats = Counter(scans=0, opportunities_found=0, opportunities_executed=0)
        self._last_tick_at: Optional[datetime] = None
        self._last_error: Optional[str] = None
        self._last_error_at: Optional[datetime] = None
        self._persisted_at = self._reported_at = time.monotonic()

        self._realized_slip_cache: Dict[str, Tuple[float, float, int]] = {}
        self._realized_slip_refreshed_at: Optional[datetime] = None
        self._realized_slip_ttl_s = 3600
        self._realized_slip_min_samples = 5

    # -- setup -------------------------------------------------------------

    def _new_book(self) -> PoolBook:
        routers = {venue: address for venue, address in self.chain.routers.items()
                   if as_bool(self.config.get(self.chain.venue_flags.get(venue, '')), True)}
        return PoolBook(self.chain.tokens, [t for t in self.chain.tokens if t != 'WETH'],
                        routers, self.chain.factories)

    def apply_config(self, config: Dict[str, Any]) -> None:
        """Take over settings changed on the dashboard."""
        if config == self.config:
            return
        self.config = dict(config)
        self.settings = ArbSettings.load(self.config, self.chain_name)
        book = self._new_book()
        if book.routers != self.book.routers:
            self.book, self._pairs_at = book, None
        self.logger.info("[%s] settings changed: %s", self.chain_name.upper(), self._mode())

    def set_risk_manager(self, risk_manager) -> None:
        self.risk_manager = risk_manager

    def _mode(self) -> str:
        return 'LIVE' if self.settings.live else 'paper'

    async def _secret(self, name: str) -> Optional[str]:
        from security.secrets_manager import secrets
        try:
            value = await secrets.get_async(name) or os.getenv(name)
        except Exception as e:
            self.logger.warning("Secret %s unreadable: %s", name, type(e).__name__)
            return None
        if value and value.startswith('gAAAAAB'):
            self.logger.error("%s could not be decrypted (wrong or missing encryption key)", name)
            return None
        return value or None

    async def initialize(self) -> None:
        key = await self._secret('PRIVATE_KEY')
        if key:
            try:
                from eth_account import Account
                self.wallet_address = Account.from_key(key).address
            except Exception:
                self.logger.error("PRIVATE_KEY is not a valid EVM key")
        await self._load_pending()
        self.logger.info("[%s] %d tokens on %s, %s mode", self.chain_name.upper(),
                         len(self.book.symbols), ', '.join(self.book.routers), self._mode())

    async def _load_executor(self) -> FlashLoanExecutor:
        if self.executor is None:
            key = await self._secret('PRIVATE_KEY')
            receiver = None
            for name in self.chain.receiver_keys:
                receiver = receiver or await self._secret(name)
            if not key or not receiver:
                raise Refused(f"PRIVATE_KEY and {self.chain.receiver_keys[0]} are required")
            try:
                self.executor = FlashLoanExecutor(self.rpc, self.chain, key, receiver)
            except Exception as e:
                # Never echo the message: it can quote the key.
                raise Refused(f"unusable key or receiver address ({type(e).__name__})") from None
        return self.executor

    async def live_balance_usd(self) -> Optional[float]:
        """The gas wallet: all a flash-loan arbitrage can lose."""
        if self.executor is None or not self._eth_usd:
            return None
        return await self.executor.balance_wei() / 1e18 * self._eth_usd

    # -- loop --------------------------------------------------------------

    async def run(self) -> None:
        self.is_running = True
        failures = 0
        while self.is_running:
            self.last_loop_at = time.monotonic()
            try:
                if self._pending:
                    try:
                        await self._settle_pending()
                    except Refused as e:
                        self._near_miss('unsettled', detail=str(e))
                if is_global_kill_switch() or is_module_paused('arbitrage'):
                    delay = 5.0
                else:
                    await self._scan()
                    delay = self._delay()
                failures = 0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                failures += 1
                self._last_error = f"{type(e).__name__}: {e}" if isinstance(
                    e, (RpcError, ValueError)) else type(e).__name__
                self._last_error_at = datetime.now()
                delay = min(MAX_BACKOFF_S, self.chain.min_scan_interval_s * 2 ** min(failures, 6))
                if failures in (1, 5) or failures % 50 == 0:
                    self.logger.warning("[%s] scan failed (%d in a row): %s, next try in %.0fs",
                                        self.chain_name.upper(), failures, self._last_error, delay)
                if not isinstance(e, RpcError):
                    self.logger.exception("[%s] scan error", self.chain_name.upper())
            await self._housekeeping()
            await asyncio.sleep(delay)

    def _delay(self) -> float:
        fast = max(self.chain.min_scan_interval_s, self.settings.scan_interval_s)
        now = time.monotonic()
        recent = [margin for at, margin in self._margins if now - at < IDLE_AFTER_S]
        watched = self._margins and now - self._margins[0][0] >= IDLE_AFTER_S
        if watched and recent and max(recent) < -IDLE_MARGIN_BPS:
            return max(fast, IDLE_SCAN_S)
        return fast

    async def _scan(self) -> None:
        now = time.monotonic()
        if self._pairs_at is None or now - self._pairs_at > PAIR_REFRESH_S:
            dropped = await self.book.resolve(self.rpc)
            self._pairs_at = now
            if dropped:
                self.logger.error("[%s] venues ignored, router and factory do not match: %s",
                                  self.chain_name.upper(), ', '.join(dropped))
            self.logger.info("[%s] %d pools on %d venues", self.chain_name.upper(),
                             len(self.book.pairs), len({v for _, v in self.book.pairs}))
        books = await self.book.read(self.rpc)
        self._last_tick_at = datetime.now()
        self._stats['scans'] += 1
        self._eth_usd = eth_price_usd(books, {s: TOKEN_DECIMALS[s] for s in STABLES})
        if not self._eth_usd:
            self._near_miss('no_eth_price', detail='no deep stablecoin pool readable')
            return
        await self._refresh_gas_price()

        routes = []
        for token, pools in books.items():
            route = self._route(token, pools)
            if route:
                routes.append((self._costing(route), route))
        if not routes:
            self._near_miss('no_comparable_pools', detail='fewer than two deep pools per token')
            return
        self._note_distribution([r for _, r in routes])
        best_cost, best = max(routes, key=lambda item: (item[0].net if item[1].amount else
                                                        float('-inf'), item[1].edge_bps))
        self._forget_closed_gaps()
        if best.amount == 0:
            self._near_miss('no_gap', best)
            return
        if best_cost.net <= 0 or best_cost.net < best.amount * self._threshold():
            self._near_miss('below_threshold', best, best_cost)
            return
        await self._take(best, best_cost)

    def _route(self, token: str, pools: Dict[str, Pool]) -> Optional[Route]:
        """Best route over pools deep enough to trust."""
        floor = self.settings.min_pool_tvl_usd
        deep = {venue: pool for venue, pool in pools.items()
                if 2 * pool.weth / 1e18 * self._eth_usd >= floor}
        if len(deep) < 2:
            return None
        cap = int(self.settings.max_loan_eth * 1e18)
        route = best_route(token, deep, cap, self.chain.flash_fee_pct)
        if route.edge_bps > self.settings.max_edge_bps:
            self._near_miss('implausible_gap', route)
            return None
        return route

    # -- costs -------------------------------------------------------------

    async def _refresh_gas_price(self) -> None:
        now = time.monotonic()
        if now - self._gas_price[1] < GAS_PRICE_TTL_S:
            return
        try:
            price = float(int(await self.rpc.call('eth_gasPrice', []), 16))
        except (RpcError, ValueError):
            price = self.chain.fallback_gas_gwei * 1e9
        self._gas_price = (price, now)
        self._gas_samples.append(price)

    def _gas_wei(self) -> int:
        return int(self._gas_price[0] * self.chain.gas_limit + self.chain.l1_fee_eth * 1e18)

    def _gas_spike(self) -> float:
        """1.0 in calm gas, up to 2.5 while the price is far above its median."""
        if len(self._gas_samples) < 5:
            return 1.0
        ratio = self._gas_samples[-1] / max(1.0, statistics.median(self._gas_samples))
        return min(2.5, max(1.0, 1.0 + (ratio - 1.2) * 1.5 / 1.8))

    def _threshold(self) -> float:
        return self.settings.min_profit_frac * self._gas_spike()

    def _slippage_frac(self, route: Route) -> float:
        learned = self.get_realized_slippage(route.buy, route.sell, f"{route.token}/WETH",
                                             use_p90=True)
        return self.chain.slippage_pct if learned is None else learned

    def _costing(self, route: Route) -> Costing:
        return Costing(
            gross=route.weth_returned - route.amount,
            flash_fee=int(route.amount * self.chain.flash_fee_pct),
            gas=self._gas_wei(),
            slippage=int(route.amount * self._slippage_frac(route)))

    def _breakeven_bps(self) -> float:
        """Gap needed at the configured loan size before anything is earned."""
        gas_frac = self._gas_wei() / (self.settings.max_loan_eth * 1e18)
        return (gas_frac + self.chain.flash_fee_pct + self.chain.slippage_pct) * 10_000

    # -- acting ------------------------------------------------------------

    def _live(self) -> bool:
        return self.settings.live and not should_skip_live(
            self.settings.dry_run, module='arbitrage', account=self.wallet_address)

    async def _take(self, route: Route, cost: Costing) -> None:
        key = f"{route.buy}->{route.sell}|{route.token}"
        now = time.monotonic()
        if not self._live():
            # A gap stays visible for many ticks but could be taken only once.
            fresh = key not in self._open_paper
            self._open_paper[key] = now
            if fresh:
                self._stats['opportunities_found'] += 1
                await self._record_paper(route, cost)
            return
        if now - self._last_attempt.get(key, float('-inf')) < self.settings.cooldown_s:
            self._near_miss('cooldown', route, cost)
            return
        self._last_attempt[key] = now
        self._stats['opportunities_found'] += 1
        try:
            await self._execute(route, cost)
        except Refused as e:
            self._near_miss('refused', route, cost, detail=str(e))
            self.logger.warning("[%s] %s not sent: %s", self.chain_name.upper(), key, e)

    def _forget_closed_gaps(self) -> None:
        horizon = time.monotonic() - 3 * max(IDLE_SCAN_S, self.settings.scan_interval_s)
        self._open_paper = {k: at for k, at in self._open_paper.items() if at > horizon}
        self._near_seen = {k: at for k, at in self._near_seen.items() if at > horizon - 300}

    async def _execute(self, route: Route, cost: Costing) -> None:
        if self._pending:
            raise Refused("previous transaction is not settled")
        if self.db_pool is None:
            raise Refused("no database to journal the trade")
        executor = await self._load_executor()
        gas_usd = cost.gas / 1e18 * self._eth_usd
        if await self._live_trades_today() >= self.settings.max_daily_trades:
            raise Refused("max_daily_trades reached")
        if self._gas_spent_hour() + gas_usd > self.settings.gas_budget_usd_hour:
            raise Refused("hourly gas budget used up")
        if self.risk_manager is None:
            raise Refused("no risk manager")
        # The loan is repaid or the transaction reverts: gas is the money at risk.
        allowed, reason = await self.risk_manager.validate_trade(
            self.chain.tokens[route.token], gas_usd, chain=self.chain_name)
        if not allowed:
            raise Refused(f"risk manager: {reason}")
        tx = await executor.prepare(route, self.settings.max_gas_gwei, self.settings.max_tip_gwei)
        if not self._live():
            raise Refused("live trading was switched off")

        # Journal first: a crash after the broadcast must not lose the trade.
        self._pending = await self._journal(route, cost, tx)
        self._gas_spend.append((time.time(), gas_usd))
        try:
            await executor.broadcast(tx)
        except Exception as e:
            # It may have reached the network all the same; the receipt decides.
            self.logger.warning("[%s] broadcast of %s unconfirmed: %s", self.chain_name.upper(),
                                tx.tx_hash, e if isinstance(e, RpcError) else type(e).__name__)
        self.logger.info("[%s] sent %s: %s %s->%s, loan %.4f WETH", self.chain_name.upper(),
                         tx.tx_hash, route.token, route.buy, route.sell, route.amount / 1e18)
        deadline = time.monotonic() + self.settings.receipt_timeout_s
        while self._pending and time.monotonic() < deadline:
            await asyncio.sleep(3)
            await self._settle_pending()

    async def _settle_pending(self) -> None:
        """Book the pending transaction once the chain has decided it."""
        row = self._pending
        executor = await self._load_executor()
        result = await executor.outcome(row['tx_hash'])
        if result is None:
            now = time.time()
            if await executor.nonce_used(row['nonce']):
                dead = now - row.setdefault('nonce_used_since', now) > RECEIPT_GRACE_S
            else:
                dead = (now - row['sent_at'] > DROPPED_AFTER_S
                        and not await executor.is_known(row['tx_hash']))
            if not dead:
                return
            # The receipt can appear between the two reads.
            result = await executor.outcome(row['tx_hash'])
        if result is None:
            status, pnl_wei, note = 'dropped', 0, 'never mined'
        elif result.success:
            status, pnl_wei, note = 'closed', result.profit_wei - result.gas_cost_wei, 'filled'
        else:
            status, pnl_wei, note = 'failed', -result.gas_cost_wei, 'reverted, gas lost'
        pnl_usd = pnl_wei / 1e18 * row['eth_usd']
        pct = pnl_usd / row['entry_usd'] * 100 if row['entry_usd'] else 0.0
        extra = {'outcome': note}
        if result is not None:
            extra.update(gas_cost=result.gas_cost_wei / 1e18 * row['eth_usd'],
                         contract_profit_eth=result.profit_wei / 1e18)
        async with self.db_pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE arbitrage_trades
                SET status = $2, profit_loss = $3, profit_loss_pct = $4,
                    exit_usd = entry_usd + $3, exit_price = entry_price * (1 + $4 / 100.0),
                    exit_timestamp = NOW(), metadata = metadata || $5::jsonb
                WHERE trade_id = $1 AND status = 'pending'
                """, row['trade_id'], status, pnl_usd, pct, json.dumps(extra))
        self._pending = None
        if status == 'closed':
            self._stats['opportunities_executed'] += 1
        if self.risk_manager is not None and result is not None:
            self.risk_manager.update_trade_metrics(
                {'success': result.success, 'profit': pnl_usd})
        self.logger.info("[%s] %s %s: $%.2f", self.chain_name.upper(), row['tx_hash'], note, pnl_usd)
        if result is not None:
            await send_alert(f"Arbitrage {self.chain_name}: {note}",
                             f"Net result ${pnl_usd:.2f}", row['tx_hash'])

    def _gas_spent_hour(self) -> float:
        horizon = time.time() - 3600
        while self._gas_spend and self._gas_spend[0][0] < horizon:
            self._gas_spend.popleft()
        return sum(usd for _, usd in self._gas_spend)

    # -- database ----------------------------------------------------------

    async def _live_trades_today(self) -> int:
        async with self.db_pool.acquire() as conn:
            return await conn.fetchval(
                """
                SELECT COUNT(*) FROM arbitrage_trades
                WHERE NOT is_simulated AND entry_timestamp >= date_trunc('day', NOW())
                """)

    async def _insert(self, route: Route, cost: Costing, *, status: str, simulated: bool,
                      pnl_usd: float, tx_hash: str, extra: dict) -> str:
        trade_id = f"arb_{uuid.uuid4().hex[:12]}"
        amount = route.amount / 1e18
        entry_usd = amount * self._eth_usd
        gross_pct = cost.gross / route.amount * 100
        pnl_pct = pnl_usd / entry_usd * 100

        def usd(wei: int) -> float:
            return wei / 1e18 * self._eth_usd

        meta = {
            'dry_run': self.settings.dry_run, 'chain': self.chain_name, 'chain_id': self.chain_id,
            'token_symbol': route.token, 'pair_symbol': f"{route.token}/WETH",
            'gross_profit_pct': gross_pct, 'flash_loan_cost': usd(cost.flash_fee),
            'slippage_cost': usd(cost.slippage), 'slippage_pct': cost.slippage / route.amount,
            'gas_cost': usd(cost.gas),
            'total_costs': usd(cost.flash_fee + cost.slippage + cost.gas),
            'edge_bps': round(route.edge_bps, 2), **extra,
        }
        async with self.db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO arbitrage_trades (
                    trade_id, token_address, chain, buy_dex, sell_dex, side,
                    entry_price, exit_price, amount, amount_eth, entry_usd, exit_usd,
                    profit_loss, profit_loss_pct, spread_pct, status, is_simulated,
                    entry_timestamp, exit_timestamp, tx_hash, eth_price_at_trade, metadata
                ) VALUES ($1, $2, $3, $4, $5, 'buy', $6, $7, $8, $8, $9, $10, $11, $12, $13,
                          $14, $15, NOW(), NOW(), $16, $6, $17::jsonb)
                """,
                trade_id, self.chain.tokens[route.token], self.chain_name, route.buy, route.sell,
                self._eth_usd, self._eth_usd * (1 + pnl_pct / 100), amount, entry_usd,
                entry_usd + pnl_usd, pnl_usd, pnl_pct, gross_pct, status, simulated, tx_hash,
                json.dumps(meta))
        return trade_id

    async def _record_paper(self, route: Route, cost: Costing) -> None:
        net_usd = cost.net / 1e18 * self._eth_usd
        self.logger.info(
            "[%s] paper trade %s %s->%s: loan %.4f WETH, gross %.1f bps, net $%.2f",
            self.chain_name.upper(), route.token, route.buy, route.sell, route.amount / 1e18,
            cost.gross / route.amount * 10_000, net_usd)
        if self.db_pool:
            await self._insert(route, cost, status='closed', simulated=True, pnl_usd=net_usd,
                               tx_hash='DRY_RUN', extra={'assumes_uncontested_fill': True})

    async def _journal(self, route: Route, cost: Costing, tx: PreparedTx) -> dict:
        extra = {'nonce': tx.nonce, 'sent_at': time.time(), 'wallet': self.executor.address,
                 'min_profit_eth': tx.min_profit_wei / 1e18}
        trade_id = await self._insert(route, cost, status='pending', simulated=False, pnl_usd=0.0,
                                      tx_hash=tx.tx_hash, extra=extra)
        return {'trade_id': trade_id, 'tx_hash': tx.tx_hash, 'nonce': tx.nonce,
                'sent_at': extra['sent_at'], 'eth_usd': self._eth_usd,
                'entry_usd': route.amount / 1e18 * self._eth_usd}

    async def _load_pending(self) -> None:
        if not self.db_pool:
            return
        async with self.db_pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT trade_id, tx_hash, entry_usd, eth_price_at_trade, metadata
                FROM arbitrage_trades
                WHERE chain = $1 AND status = 'pending' AND NOT is_simulated
                ORDER BY entry_timestamp LIMIT 1
                """, self.chain_name)
        if row:
            meta = row['metadata']
            meta = json.loads(meta) if isinstance(meta, str) else meta
            self._pending = {
                'trade_id': row['trade_id'], 'tx_hash': row['tx_hash'], 'nonce': meta['nonce'],
                'sent_at': meta['sent_at'], 'eth_usd': float(row['eth_price_at_trade']),
                'entry_usd': float(row['entry_usd'])}
            self.logger.warning("[%s] settling %s from before the restart",
                                self.chain_name.upper(), row['tx_hash'])

    # -- learned slippage --------------------------------------------------

    @staticmethod
    def _slip_key(buy_dex: str, sell_dex: str, pair_symbol: str) -> str:
        return f"{buy_dex}->{sell_dex}|{pair_symbol}"

    def get_realized_slippage(self, buy_dex: str, sell_dex: str, pair_symbol: str, *,
                              use_p90: bool = False) -> Optional[float]:
        """Slippage of our own fills on this route; None until there are enough."""
        entry = self._realized_slip_cache.get(self._slip_key(buy_dex, sell_dex, pair_symbol))
        if not entry or entry[2] < self._realized_slip_min_samples:
            return None
        return entry[1] if use_p90 else entry[0]

    async def _refresh_realized_slippage(self) -> None:
        """What fills over the last week lost against their quote.

        Paper rows are left out: their slippage is the assumption itself.
        """
        now = datetime.now()
        if not self.db_pool or (
                self._realized_slip_refreshed_at is not None
                and (now - self._realized_slip_refreshed_at).total_seconds()
                < self._realized_slip_ttl_s):
            return
        self._realized_slip_refreshed_at = now
        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT buy_dex, sell_dex, spread_pct, profit_loss_pct,
                           entry_usd, metadata, entry_timestamp
                    FROM arbitrage_trades
                    WHERE chain = $1 AND NOT is_simulated AND status = 'closed'
                      AND entry_timestamp > NOW() - INTERVAL '7 days' AND entry_usd > 0
                    """, self.chain_name)
                buckets: Dict[str, List[Tuple[float, datetime]]] = {}
                for row in rows:
                    meta = row['metadata'] or {}
                    meta = json.loads(meta) if isinstance(meta, str) else meta
                    pair = meta.get('pair_symbol') or meta.get('token_symbol') or ''
                    token, _, base = pair.partition('/')
                    if not pair or token == base:
                        continue
                    gas_frac = float(meta.get('gas_cost') or 0) / float(row['entry_usd'])
                    lost = (float(row['spread_pct']) - float(row['profit_loss_pct'])) / 100 \
                        - float(self.chain_config['flash_loan_fee_pct']) - gas_frac
                    if lost < 0:
                        continue
                    key = self._slip_key(row['buy_dex'], row['sell_dex'], pair)
                    buckets.setdefault(key, []).append((lost, row['entry_timestamp']))
                cache = {}
                for key, samples in buckets.items():
                    values = sorted(value for value, _ in samples)
                    n = len(values)
                    cache[key] = (values[n // 2], values[min(n - 1, int(0.9 * n))], n)
                    times = [at for _, at in samples]
                    dex_pair, pair = key.split('|', 1)
                    await conn.execute(
                        """
                        INSERT INTO arb_realized_slippage (
                            chain, dex_pair, pair_symbol, sample_count,
                            median_pct, p90_pct, window_start, window_end, updated_at
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())
                        ON CONFLICT (chain, dex_pair, pair_symbol) DO UPDATE
                        SET sample_count = EXCLUDED.sample_count,
                            median_pct = EXCLUDED.median_pct, p90_pct = EXCLUDED.p90_pct,
                            window_start = EXCLUDED.window_start,
                            window_end = EXCLUDED.window_end, updated_at = NOW()
                        """, self.chain_name, dex_pair, pair, n, *map(float, cache[key][:2]),
                        min(times), max(times))
            self._realized_slip_cache = cache
        except Exception as e:
            self.logger.warning("[%s] realized slippage not refreshed: %s",
                                self.chain_name.upper(), e)

    # -- reporting ---------------------------------------------------------

    def _near_miss(self, reason: str, route: Optional[Route] = None,
                   cost: Optional[Costing] = None, detail: str = '') -> None:
        """Count every one, list the same one at most every five minutes."""
        self._near_miss_counters[reason] += 1
        key = (reason, route.token if route else None)
        now = time.monotonic()
        if now - self._near_seen.get(key, float('-inf')) < 300:
            return
        self._near_seen[key] = now
        entry = {'ts': datetime.now().isoformat(), 'chain': self.chain_name, 'reason': reason,
                 'detail': detail}
        if route:
            entry.update(pair=f"{route.token}/WETH", buy_dex=route.buy, sell_dex=route.sell,
                         profit_bps=round(route.edge_bps, 2),
                         threshold_bps=round(self._breakeven_bps(), 2))
        if cost and self._eth_usd:
            entry['gas_usd'] = round(cost.gas / 1e18 * self._eth_usd, 4)
            entry['detail'] = detail or f"net ${cost.net / 1e18 * self._eth_usd:.2f}"
        self._near_misses.appendleft(entry)

    def _note_distribution(self, routes: List[Route]) -> None:
        best = max(routes, key=lambda r: r.edge_bps)
        margin = best.edge_bps - self._breakeven_bps()
        self._margins.append((time.monotonic(), margin))
        if self._best_seen is None or best.edge_bps > self._best_seen[0]:
            self._best_seen = (best.edge_bps, f"{best.token} {best.buy}->{best.sell}")

    def _report(self) -> None:
        now = time.monotonic()
        hour = sorted(m for at, m in self._margins if now - at < REPORT_INTERVAL_S)
        if hour and self._best_seen:
            self.logger.info(
                "[%s] SPREAD DISTRIBUTION 1h: %d scans, best gap vs break-even median %.1f bps, "
                "max %.1f bps; widest gap %.1f bps (%s), break-even %.1f bps; rejected %s",
                self.chain_name.upper(), len(hour), statistics.median(hour), hour[-1],
                self._best_seen[0], self._best_seen[1], self._breakeven_bps(),
                dict(self._near_miss_counters))
        else:
            self.logger.warning("[%s] no price comparison in the last hour (last error: %s)",
                                self.chain_name.upper(), self._last_error)
        self._best_seen = None

    async def _housekeeping(self) -> None:
        now = time.monotonic()
        if now - self._reported_at >= REPORT_INTERVAL_S:
            self._reported_at = now
            self._report()
            await self._refresh_realized_slippage()
        if self._stats['scans'] <= 1 or now - self._persisted_at >= PERSIST_INTERVAL_S:
            self._persisted_at = now
            await self.persist_stats()

    async def persist_stats(self) -> None:
        if not self.db_pool:
            return
        try:
            await save_runtime_stats(self.db_pool, self.chain_name, self.snapshot())
        except Exception as e:
            self.logger.warning("[%s] runtime stats not saved: %s", self.chain_name.upper(), e)

    def snapshot(self) -> Dict[str, Any]:
        spent, budget = self._gas_spent_hour(), self.settings.gas_budget_usd_hour
        failed_at = self.rpc.last_failure_at
        return {
            'chain': self.chain_name, 'chain_name': self.chain_name, 'chain_id': self.chain_id,
            'mode': self._mode(), 'wallet_address': self.wallet_address,
            'shadow_mode': self.settings.shadow_mode,
            'live_execution_enabled': self.settings.live_execution_enabled,
            'pending_tx': self._pending and self._pending['tx_hash'],
            'scans': self._stats['scans'],
            'opportunities_found': self._stats['opportunities_found'],
            'opportunities_executed': self._stats['opportunities_executed'],
            'pools': len(self.book.pairs), 'eth_price_usd': self._eth_usd,
            'breakeven_bps': round(self._breakeven_bps(), 2) if self._gas_samples else None,
            'best_margin_bps': round(self._margins[-1][1], 2) if self._margins else None,
            'min_net_spread_bps': round(self.settings.min_profit_frac * 10_000, 2),
            'min_profit_threshold_base': self.settings.min_profit_frac,
            'min_profit_threshold_effective': self._threshold(),
            'gas_spike_multiplier': self._gas_spike(),
            'gas_spend_usd_hour': spent, 'gas_budget_usd_per_hour': budget,
            'gas_budget_ratio': spent / budget if budget > 0 else 0.0,
            'gas_window_age_s': time.time() - self._gas_spend[0][0] if self._gas_spend else 0.0,
            'near_misses': list(self._near_misses),
            'near_miss_counters': dict(self._near_miss_counters), 'dormant_pairs': {},
            'realized_slip_keys': len(self._realized_slip_cache),
            'realized_slip_trusted_keys': sum(
                n >= self._realized_slip_min_samples for *_, n in self._realized_slip_cache.values()),
            'last_tick_at': self._last_tick_at and self._last_tick_at.isoformat(),
            'last_error': self._last_error,
            'last_error_at': self._last_error_at and self._last_error_at.isoformat(),
            'rpc_health': {
                'endpoint_host': self.rpc.endpoint_host, 'infra_fail_count': self.rpc.failures,
                'last_infra_fail_at': failed_at and datetime.fromtimestamp(failed_at).isoformat(),
                'auth_failing': bool(failed_at and time.time() - failed_at < 900),
            },
        }

    async def stop(self) -> None:
        self.is_running = False
        await self.persist_stats()
        await self.rpc.close()


class ETHArbitrageEngine(EVMArbitrageEngine):
    CHAIN = 'ethereum'
    LOGGER_NAME = 'ETHArbitrageEngine'


class ARBArbitrageEngine(EVMArbitrageEngine):
    CHAIN = 'arbitrum'
    LOGGER_NAME = 'ARBArbitrageEngine'


class BaseArbitrageEngine(EVMArbitrageEngine):
    CHAIN = 'base'
    LOGGER_NAME = 'BaseArbitrageEngine'
