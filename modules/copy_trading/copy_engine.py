"""Copy-trading engine: watch leader wallets and mirror their swaps.

One loop per ``copy_poll_interval_s``: poll the leaders, mirror new trades, work
through pending entries and exits, then the slower housekeeping jobs. Entries
pass every gate; an exit passes none and is retried until it is through.
"""
import asyncio
import json
import logging
import os
import time
from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

from config.rpc_provider import RPCProvider
from core.dry_run import is_global_kill_switch, is_module_paused
from modules.base_module import (
    BaseModule,
    ModuleConfig,
    ModuleMetrics,
    ModuleStatus,
    ModuleType,
)
from modules.copy_trading.chains import (
    DEFAULT_EVM_CHAIN,
    EVM_CHAINS,
    EVM_DEX_ROUTING,
    EVM_STABLECOIN_ADDRESSES,
    STABLECOIN_MINTS,
)
from modules.copy_trading.copy_settings import CopySettings, parse_settings, parse_targets
from modules.copy_trading.executor import (
    CopyTradeExecutor,
    Fill,
    evm_slippage_ladder,
    solana_slippage_ladder,
)
from modules.copy_trading.leader_tx import (
    LeaderTrade,
    is_plain_evm_transfer,
    parse_evm_trades,
    parse_solana_trades,
)
from modules.copy_trading.positions import Position, PositionStore
from modules.copy_trading.solana_rpc import RpcError

logger = logging.getLogger("CopyTradingEngine")

ETHERSCAN_V2_API = "https://api.etherscan.io/v2/api"
BASE58 = frozenset('123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz')

# Hard per-trade fuse on Solana, whatever the settings say.
MAX_SOL_PER_COPY = 0.1
# EVM copies follow the leader's size at this ratio, up to the cap.
EVM_COPY_RATIO = 0.10
# Entry plus exit gas above this share of the position cannot be earned back.
MAX_ROUND_TRIP_FEE_PCT = 5.0
# Sells of almost everything count as a full exit; smaller parts are mirrored
# only when the part is worth its own transaction.
FULL_EXIT_FRACTION = 0.9
MIN_PARTIAL_EXIT_USD = 2.0
SIGNATURES_PER_POLL = 25
IDLE_LEADER_POLL_S = 600.0
SOLANA_TX_DEAD_S = 180.0
# Our swaps carry a two-minute deadline, so one unmined for this long cannot fill.
EVM_TX_DEAD_S = 1800.0
WRITE_OFF_AFTER_S = 86_400.0
DEGRADED_SWEEP_RETRY_HOURS = 4.0  # nothing external answered
STOP_GRACE_S = 20.0
EVM_MIN_SIGNAL_AGE_S = 90.0       # Etherscan indexes up to ~30 s late


class SeenSet:
    """Bounded memory of handled transactions."""

    def __init__(self, limit: int = 5000):
        self._items: "OrderedDict[str, None]" = OrderedDict()
        self._limit = limit

    def __contains__(self, key: str) -> bool:
        return key in self._items

    def add(self, key: str) -> None:
        self._items[key] = None
        while len(self._items) > self._limit:
            self._items.popitem(last=False)


class CopyTradingEngine(BaseModule):
    def __init__(self, config: Dict, db_pool):
        super().__init__(ModuleConfig(
            name="copy_trading",
            module_type=ModuleType.COPY_TRADING,
            enabled=bool(config.get('copy_trading_enabled', True)),
            custom_settings=config,
        ))
        self.db_pool = db_pool
        self.config_dict = config
        self.dry_run = os.getenv('DRY_RUN', 'true').lower() not in ('false', '0', 'no', 'off')
        self.settings = CopySettings()
        self.max_active_positions = self.settings.max_active_positions
        self.targets: List[str] = []
        self.executor: Optional[CopyTradeExecutor] = None
        self.store: Optional[PositionStore] = PositionStore(db_pool) if db_pool else None

        self._seen = SeenSet()
        self._cursors: Dict[str, str] = {}
        self._next_poll: Dict[str, float] = {}
        self._last_activity: Dict[str, float] = {}
        self._last_copy: Dict[Tuple[str, str], float] = {}
        self._buy_lock = asyncio.Lock()
        self._exit_lock = asyncio.Lock()
        self._stop_event = asyncio.Event()
        self._loop_task: Optional[asyncio.Task] = None
        self._http: Optional[aiohttp.ClientSession] = None
        self._last_run: Dict[str, float] = {}
        self._last_warning: Dict[str, float] = {}
        self._below_stop: set = set()
        self._helius_rps: Optional[float] = None
        self._started_at = 0.0
        self._last_cycle_at = 0.0
        self._last_error: Optional[str] = None

        self._replay_decisions: deque = deque(maxlen=500)
        self._decisions: Counter = Counter()
        self._window: Counter = Counter()
        self._background: Dict[str, asyncio.Task] = {}

    # ---- life cycle -----------------------------------------------------

    async def initialize(self) -> bool:
        if self.executor is not None:
            return True
        self.status = ModuleStatus.INITIALIZING
        executor = CopyTradeExecutor(self.dry_run, db_pool=self.db_pool)
        try:
            await self._load_settings()
            await executor.initialize()
            try:
                from core.risk_manager import RiskManager
                risk = RiskManager(config=self.config_dict or {})
                await risk.initialize()
                executor.set_risk_manager(risk)
                if self.db_pool:
                    risk.seed_closed_trades(await self.store.recent_live_results())
                    from core.allocation_guard import AllocationGuard
                    risk.set_allocation_guard(
                        AllocationGuard(self.db_pool, dry_run=self.dry_run), 'copy_trading')
            except Exception as e:
                logger.error("RiskManager unavailable, live buys will be refused: %s", e)
        except Exception as e:
            logger.exception("Copy trading failed to initialise")
            self.error_message = str(e)
            self.status = ModuleStatus.ERROR
            await executor.close()
            return False
        self.executor = executor
        await self._persist_execution_wallets()
        return True

    async def start(self) -> bool:
        if not await self.initialize():
            return False
        self._running = True
        self._stop_event.clear()
        self._loop_task = asyncio.current_task()
        self.status = ModuleStatus.RUNNING
        self.start_time = datetime.now()
        self._started_at = time.time()
        logger.info("Copy trading started (%s), %d leader wallet(s)",
                    'DRY RUN' if self.dry_run else 'LIVE', len(self.targets))
        while self._running:
            await self.run_cycle()
            try:
                await asyncio.wait_for(self._stop_event.wait(), self.settings.copy_poll_interval_s)
            except asyncio.TimeoutError:
                pass
        return True

    async def run_cycle(self) -> None:
        """One pass. A failing step is logged and never stops the others:
        above all, exits must run even when polling is broken."""
        steps = [
            self._load_settings,
            self._process_close_flag_files,
            self._monitor_solana_wallets,
            self._monitor_evm_wallets,
            self._settle_pending_entries,
            self._protective_exits,
            self._follow_leader_exits,
            self._process_exits,
            self._maybe_refresh_leaders,
        ]
        for step in steps:
            try:
                await step()
            except Exception as e:
                self._last_error = f'{step.__name__}: {type(e).__name__}'
                logger.exception("Copy cycle step %s failed", step.__name__)
        self._start_background('discovery', self._maybe_run_discovery_v3)
        self._start_background('shadow', self._maybe_tick_shadow_sim)
        self._window['cycles'] += 1
        self._last_cycle_at = time.time()
        self._log_stats()

    def _start_background(self, name: str, job) -> None:
        """Discovery takes minutes; it must not delay the next exit."""
        task = self._background.get(name)
        if task is not None and not task.done():
            return

        async def run():
            try:
                await job()
            except Exception as e:
                self._last_error = f'{name}: {type(e).__name__}'
                logger.exception("Copy background job %s failed", name)
        self._background[name] = asyncio.create_task(run(), name=f'copy-{name}')

    async def stop(self) -> bool:
        self._running = False
        self._stop_event.set()
        self.status = ModuleStatus.STOPPING
        if self._loop_task is not None and self._loop_task is not asyncio.current_task():
            # An order may be out: let the cycle write its outcome first.
            await asyncio.wait({self._loop_task}, timeout=STOP_GRACE_S)
        for task in self._background.values():
            task.cancel()
        await asyncio.gather(*self._background.values(), return_exceptions=True)
        if self._http is not None:
            await self._http.close()
            self._http = None
        if self.executor is not None:
            if self.executor.risk_manager is not None:
                await self.executor.risk_manager.close()
            await self.executor.close()
        self.status = ModuleStatus.STOPPED
        self.stop_time = datetime.now()
        logger.info("Copy trading stopped")
        return True

    async def process_opportunity(self, opportunity: Dict) -> Optional[Dict]:
        """Signals come from the leaders' wallets, not from outside."""
        return None

    async def get_metrics(self) -> ModuleMetrics:
        await self.update_metrics()
        return self.metrics

    async def get_positions(self) -> List[Dict]:
        if not self.store:
            return []
        return [{
            'trade_id': p.trade_id, 'chain': p.chain, 'token_address': p.token,
            'source_wallet': p.leader, 'entry_price': p.entry_price, 'entry_usd': p.entry_usd,
            'amount': p.tokens, 'entry_timestamp': p.opened_at, 'is_simulated': p.simulated,
        } for p in await self.store.open_positions()]

    def status_snapshot(self) -> Dict[str, Any]:
        """Served on /status."""
        now = time.time()
        return {
            'mode': 'dry_run' if self.dry_run else 'live',
            'targets': len(self.targets),
            'idle_leaders': sum(1 for t in self.targets if self._is_idle(t)),
            'last_cycle_age_s': round(now - self._last_cycle_at, 1) if self._last_cycle_at else None,
            'decisions': dict(self._decisions.most_common(20)),
            'last_error': self._last_error,
        }

    def _due(self, job: str, interval_s: float) -> bool:
        now = time.monotonic()
        if job in self._last_run and now - self._last_run[job] < interval_s:
            return False
        self._last_run[job] = now
        return True

    def _warn(self, key: str, message: str, every_s: float = 3600.0) -> None:
        now = time.monotonic()
        if now - self._last_warning.get(key, float('-inf')) >= every_s:
            self._last_warning[key] = now
            logger.warning(message)

    def _log_stats(self) -> None:
        if not self._due('stats', 300):
            return
        reasons = ', '.join(f'{r}={n}' for r, n in self._window.most_common() if r != 'cycles')
        logger.info("Copy stats: cycles=%d leaders=%d (idle %d) | %s", self._window['cycles'],
                    len(self.targets), sum(1 for t in self.targets if self._is_idle(t)),
                    reasons or 'no leader trades seen')
        self._window.clear()

    # ---- settings and targets -------------------------------------------

    async def _load_settings(self) -> None:
        if not self.db_pool:
            return
        rows = await self.db_pool.fetch(
            "SELECT key, value FROM config_settings WHERE config_type = 'copytrading_config'")
        values = {r['key']: r['value'] for r in rows}
        self.settings = parse_settings(values)
        self.max_active_positions = self.settings.max_active_positions
        targets = parse_targets(values.get('target_wallets') or '')
        if targets != self.targets:
            self.targets = targets
            logger.info("Watching %d leader wallet(s)", len(targets))
            for target in targets:
                if not self._is_solana_address(target) and not self._is_evm_address(target):
                    logger.warning("Leader %r is neither a Solana nor an EVM address", target[:20])

    @staticmethod
    def _is_solana_address(address: str) -> bool:
        address = address.split('@')[0]
        return 32 <= len(address) <= 44 and all(c in BASE58 for c in address)

    @staticmethod
    def _is_evm_address(address: str) -> bool:
        address = address.split('@')[0]
        return address.startswith('0x') and len(address) == 42

    @staticmethod
    def _parse_evm_wallet(target: str) -> Tuple[str, Optional[str]]:
        """'0x...@chain' -> (address, chain); chain is None when unknown."""
        address, _, hint = target.partition('@')
        hint = hint.lower().strip() or DEFAULT_EVM_CHAIN
        for name, info in EVM_CHAINS.items():
            if hint == name or hint in info['aliases']:
                return address, name
        return address, None

    def _target_chain_addr(self, target: str) -> Tuple[Optional[str], str]:
        if self._is_solana_address(target):
            return 'solana', target.split('@')[0]
        address, chain = self._parse_evm_wallet(target)
        return chain, address

    def _record_activity(self, target: str, epoch_s: float) -> None:
        self._last_activity[target] = max(epoch_s, self._last_activity.get(target, 0.0))

    def _is_idle(self, target: str) -> bool:
        seen = self._last_activity.get(target)
        return seen is not None and time.time() - seen > self.settings.copy_dead_leader_days * 86400

    def _poll_due(self, target: str) -> bool:
        """Leaders without a trade for days are polled rarely, so they do not
        eat the RPC quota the active ones need."""
        now = time.monotonic()
        if now < self._next_poll.get(target, 0.0):
            return False
        self._next_poll[target] = now + (IDLE_LEADER_POLL_S if self._is_idle(target) else 0.0)
        return True

    # ---- Solana leaders -------------------------------------------------

    async def _monitor_solana_wallets(self) -> None:
        wallets = [t for t in self.targets if self._is_solana_address(t) and self._poll_due(t)]
        if not wallets:
            return
        if self._due('solana_rpc', 3600) and not await RPCProvider.get_rpc('SOLANA_RPC'):
            logger.warning("No SOLANA_RPC endpoint configured; watching depends on Helius alone")
        await self._pace_helius()
        holding = {p.leader for p in await self.store.open_positions()} if self.store else set()
        gate = asyncio.Semaphore(self.settings.copy_max_concurrent_wallets)

        async def poll(target: str) -> None:
            async with gate:
                try:
                    await self._poll_solana_wallet(target, target.split('@')[0] in holding)
                except RpcError as e:
                    self._window['rpc_error'] += 1
                    self._warn('solana_poll', f"Solana leader polling fails: {e}", 300)
                except Exception as e:
                    self._last_error = f'solana leader: {type(e).__name__}'
                    logger.exception("Solana leader %s failed", target[:10])
        await asyncio.gather(*(poll(w) for w in wallets))

    async def _pace_helius(self) -> None:
        rps = self.settings.copy_helius_rps
        if rps == self._helius_rps:
            return
        try:
            from config.pool_engine import PoolEngine
            pool = await PoolEngine.get_instance()
            pool.configure_rate_limiter('HELIUS_API', rps, burst=max(1.0, rps))
            self._helius_rps = rps
        except Exception as e:
            logger.debug("Helius pacing not applied: %s", e)

    async def _poll_solana_wallet(self, target: str, holding: bool) -> None:
        """Plain RPC on purpose: 1 credit per poll and 1 per new transaction,
        where Helius' enhanced endpoint takes 100 credits for every poll."""
        wallet = target.split('@')[0]
        first_look = wallet not in self._cursors
        cursor = self._cursors.get(wallet)
        options: Dict[str, Any] = {'limit': SIGNATURES_PER_POLL, 'commitment': 'confirmed'}
        if cursor:
            options['until'] = cursor
        found = await self.executor.rpc.call('getSignaturesForAddress', [wallet, options]) or []
        for info in found:
            if info.get('blockTime'):
                self._record_activity(target, float(info['blockTime']))
                break
        max_age = (self.settings.copy_cursor_lookback_minutes * 60 if first_look
                   else self.settings.signal_age_limit_s)

        unread = False
        for info in reversed(found):  # oldest first, so a buy precedes its sell
            signature = info.get('signature')
            if not signature:
                continue
            if signature not in self._seen and info.get('err') is None:
                age = time.time() - float(info.get('blockTime') or time.time())
                fresh = age <= max_age
                # Too old to follow into a position, but a sell we slept
                # through still has to close ours.
                if fresh or holding:
                    try:
                        tx = await self.executor.rpc.get_transaction(signature)
                    except RpcError as e:
                        logger.debug("getTransaction: %s", e)
                        tx = None
                    if tx is None and age < SOLANA_TX_DEAD_S:
                        unread = True   # not indexed yet: look again next cycle
                        continue
                    if not await self._mirror_all(
                            parse_solana_trades(tx, wallet) if tx else [], fresh):
                        unread = unread or age < SOLANA_TX_DEAD_S
                        if unread:
                            continue
                else:
                    self._decide('solana', wallet, signature, 'skipped', 'signal_stale')
            self._seen.add(signature)
            if not unread:
                self._cursors[wallet] = signature
        if not found:
            self._cursors.setdefault(wallet, '')

    # ---- EVM leaders ----------------------------------------------------

    async def _monitor_evm_wallets(self) -> None:
        targets = [t for t in self.targets if self._is_evm_address(t) and self._poll_due(t)]
        if not targets:
            return
        if not await RPCProvider.get_api_key('ETHERSCAN_API'):
            self._warn('etherscan', "No ETHERSCAN_API_KEY, EVM leaders are not watched")
            return
        holding = {p.leader.lower() for p in await self.store.open_positions()} if self.store else set()
        for target in targets:
            address, chain = self._parse_evm_wallet(target)
            if chain is None:
                self._warn(f'chain:{target}', f"Unknown chain in leader {target[:20]}, not watched")
                continue
            if chain not in EVM_DEX_ROUTING:
                self._warn(f'venue:{chain}',
                           f"{chain} leaders cannot be copied: no V2 router configured", 86400)
                continue
            try:
                await self._poll_evm_wallet(target, address, chain, address.lower() in holding)
            except RpcError as e:
                self._window['etherscan_error'] += 1
                self._warn(f'etherscan:{chain}', f"Etherscan polling on {chain} fails: {e}")
            except Exception as e:
                self._last_error = f'evm leader: {type(e).__name__}'
                logger.exception("EVM leader %s failed", target[:10])

    async def _poll_evm_wallet(self, target: str, address: str, chain: str, holding: bool) -> None:
        txs = await self._etherscan(chain, action='txlist', address=address, page=1, offset=10,
                                    startblock=0, endblock=99999999, sort='desc')
        if txs:
            self._record_activity(target, float(txs[0].get('timeStamp') or 0))
        max_age = max(EVM_MIN_SIGNAL_AGE_S, self.settings.signal_age_limit_s)
        transfers: Optional[List[dict]] = None
        for tx in reversed(txs):
            tx_hash = tx.get('hash') or ''
            if not tx_hash or tx_hash in self._seen:
                continue
            age = time.time() - float(tx.get('timeStamp') or 0)
            fresh = age <= max_age
            relevant = (str(tx.get('from', '')).lower() == address.lower()
                        and str(tx.get('isError', '0')) != '1' and not is_plain_evm_transfer(tx))
            if relevant and (fresh or holding):
                if transfers is None:
                    transfers = await self._etherscan(
                        chain, action='tokentx', address=address, page=1, offset=100, sort='desc')
                rows = [t for t in transfers if t.get('hash') == tx_hash]
                if not rows and age < EVM_MIN_SIGNAL_AGE_S:
                    continue  # token transfers are indexed later than the transaction
                trades = parse_evm_trades(chain, address, tx, rows)
                if rows and not trades:
                    # Native coin paid out by a router only shows as internal.
                    internal = await self._etherscan(chain, action='txlistinternal', txhash=tx_hash)
                    trades = parse_evm_trades(chain, address, tx, rows, internal)
                if not await self._mirror_all(trades, fresh) and age < SOLANA_TX_DEAD_S:
                    continue
            self._seen.add(tx_hash)

    async def _etherscan(self, chain: str, **params) -> List[dict]:
        """Rows of one account query; raises RpcError when they are unknown."""
        if self._http is None:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12))
        problem = 'no API key available'
        for _ in range(2):
            key = await RPCProvider.get_api_key('ETHERSCAN_API')
            if not key:
                break
            await RPCProvider.acquire_rate_limit('ETHERSCAN_API')
            try:
                async with self._http.get(ETHERSCAN_V2_API, params={
                        'chainid': EVM_CHAINS[chain]['chain_id'], 'module': 'account',
                        'apikey': key[0], **params}) as resp:
                    limited = resp.status == 429
                    data = await resp.json(content_type=None) if resp.status == 200 else {}
                    problem = f'HTTP {resp.status}'
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                raise RpcError(type(e).__name__) from None
            result = data.get('result')
            if isinstance(result, list):
                await RPCProvider.report_key_success(key[1])
                return result
            if isinstance(result, str) and result:
                # e.g. "Free API access is not supported for this chain"
                problem = result[:120]
            limited = limited or 'rate limit' in problem.lower()
            if not limited:
                break
            await RPCProvider.report_key_rate_limit(key[1], 60)
        raise RpcError(problem)

    # ---- mirroring ------------------------------------------------------

    def _decide(self, chain: str, wallet: str, tx_hash: str, decision: str, reason: str,
                **extra) -> None:
        """Record why a leader trade was or was not copied."""
        self._replay_decisions.append({
            'ts': datetime.now(timezone.utc).isoformat(), 'chain': chain, 'wallet': wallet,
            'tx_hash': tx_hash, 'decision': decision, 'reason': reason, 'extra': extra or None})
        key = reason.split(':')[0]
        self._decisions[key] += 1
        self._window[key] += 1
        log = logger.debug if reason == 'signal_stale' else logger.info
        log("[replay] %s wallet=%s tx=%s decision=%s reason=%s%s", chain, wallet[:10],
            tx_hash[:14], decision, reason, f' extra={extra}' if extra else '')

    def get_replay_decisions(self, limit: int = 100) -> List[Dict]:
        ring = list(self._replay_decisions)
        return ring[-limit:] if limit and limit > 0 else ring

    async def _mirror_all(self, trades: List[LeaderTrade], fresh: bool) -> bool:
        """False when a trade could not be handled and should be read again."""
        try:
            for trade in trades:
                await self._mirror(trade, fresh)
            return True
        except Exception as e:
            self._last_error = f'mirror: {type(e).__name__}'
            logger.exception("Mirroring %s failed", trades[0].tx_hash[:16])
            return False

    async def _mirror(self, trade: LeaderTrade, fresh: bool) -> None:
        if trade.token in STABLECOIN_MINTS or trade.token.lower() in EVM_STABLECOIN_ADDRESSES:
            self._decide(trade.chain, trade.wallet, trade.tx_hash, 'skipped',
                         'stablecoin_not_tradeable')
            return
        if trade.side == 'sell':
            await self._mirror_sell(trade)
        elif not fresh:
            self._decide(trade.chain, trade.wallet, trade.tx_hash, 'skipped', 'signal_stale')
        else:
            async with self._buy_lock:  # leaders are polled in parallel; the caps are shared
                await self._mirror_buy(trade)

    async def _mirror_buy(self, trade: LeaderTrade) -> None:
        refusal = await self._refuse_buy(trade)
        usd = 0.0
        if not refusal:
            usd, refusal = await self._size_buy(trade)
        if not refusal:
            refusal = await self._over_exposed(trade, usd)
        if refusal:
            self._decide(trade.chain, trade.wallet, trade.tx_hash, 'skipped', refusal)
            return

        native_price = await self.executor.price_fetcher.native_usd(trade.chain)
        leader_price = trade.price_usd(native_price)
        premium = self.settings.copy_max_entry_premium_pct
        meta: Dict[str, Any] = {
            'decimals': trade.decimals, 'leader_price': leader_price,
            'leader_time': trade.timestamp, 'intended_usd': round(usd, 4)}
        simulated = self.executor.is_simulated(trade.chain)
        if simulated:
            meta['live_gate'] = await self._live_gate_verdict(trade)
        trade_id = await self.store.create_pending(trade, usd, simulated, meta)

        async def on_send(tx_hash: str) -> None:
            await self.store.save_entry_tx(trade_id, tx_hash)
        fill = await self.executor.buy(
            trade.chain, trade.token, usd, trade.decimals,
            self.settings.copy_solana_buy_slippage_bps if trade.chain == 'solana'
            else int(self.settings.copy_evm_slippage_pct * 100),
            max_price=leader_price * (1 + premium / 100) if leader_price and premium else None,
            simulated=simulated, on_send=on_send)
        if not simulated and self.executor.risk_manager is not None and (fill.success or fill.tx_hash):
            self.executor.risk_manager.update_trade_metrics({'success': fill.success or fill.pending})

        if fill.success:
            await self.store.mark_open(trade_id, fill, meta)
            self._last_copy[(trade.chain, trade.wallet.lower())] = time.monotonic()
            self._decide(trade.chain, trade.wallet, trade.tx_hash,
                         'simulated' if fill.simulated else 'copied', 'bought',
                         token=trade.token, usd=round(fill.value_usd, 2), source=fill.source)
            await self._record_slippage(trade.chain, trade.wallet, trade.token, 'buy',
                                        trade.tx_hash, fill, leader_price, trade.time)
        elif fill.pending:
            meta['entry_tx'] = fill.tx_hash
            # Merged, not replaced: the leader's sell may have stored an exit meanwhile.
            await self.store.merge_meta(trade_id, meta)
            self._last_copy[(trade.chain, trade.wallet.lower())] = time.monotonic()
            self._decide(trade.chain, trade.wallet, trade.tx_hash, 'pending', 'unconfirmed')
        else:
            await self.store.mark_failed(trade_id, fill)
            self._decide(trade.chain, trade.wallet, trade.tx_hash, 'rejected',
                         f'buy_failed: {fill.error}', token=trade.token)

    async def _refuse_buy(self, trade: LeaderTrade) -> Optional[str]:
        """Reason not to follow a buy. A failing check refuses."""
        if self.store is None:
            return 'no_database'
        if is_global_kill_switch():
            return 'kill_switch'
        if is_module_paused('copy_trading') or is_module_paused('copytrading'):
            return 'paused'
        if trade.chain != 'solana' and trade.chain not in EVM_DEX_ROUTING:
            return 'unsupported_chain'
        since = time.monotonic() - self._last_copy.get(
            (trade.chain, trade.wallet.lower()), float('-inf'))
        if since < self.settings.copy_wallet_cooldown_s:
            return 'cooldown'
        if await self.store.already_copied(trade.tx_hash):
            return 'already_copied'
        benched = await self._probation_reason(trade.chain, trade.wallet)
        if benched:
            return f'probation: {benched}'
        if await self._at_leader_position_cap(trade.wallet):
            return 'leader_position_cap'
        if await self._at_position_cap():
            return 'position_cap'
        return None

    async def _size_buy(self, trade: LeaderTrade) -> Tuple[float, Optional[str]]:
        """(USD to spend, reason not to)."""
        prices = self.executor.price_fetcher
        native_price = await prices.native_usd(trade.chain)
        if not native_price:
            return 0.0, 'no_native_price'
        usd = self.settings.max_copy_amount
        usd *= await self._get_leader_kelly(trade.chain, trade.wallet)
        usd *= await self._get_score_multiplier(trade.chain, trade.wallet)
        if trade.chain == 'solana':
            usd = min(usd, MAX_SOL_PER_COPY * native_price)
        else:
            leader_usd = trade.value_usd(native_price)
            if leader_usd is None:
                price = (await prices.token_prices(trade.chain, [trade.token])).get(trade.token)
                leader_usd = trade.amount * price if price else 0.0
            usd = min(usd, leader_usd * EVM_COPY_RATIO)
        if usd <= 0:
            return 0.0, 'amount_too_small'
        round_trip = 2 * await self.executor.network_fee(trade.chain) * native_price
        if round_trip > usd * MAX_ROUND_TRIP_FEE_PCT / 100:
            return 0.0, 'fees_too_high'
        return usd, None

    async def _over_exposed(self, trade: LeaderTrade, usd: float) -> Optional[str]:
        cap = self.settings.cross_module_exposure_cap_usd
        if not self.settings.cross_module_exposure_check_enabled or cap <= 0:
            return None
        from modules.copy_trading.exposure_aggregator import get_exposure_usd
        existing = await get_exposure_usd(trade.chain, trade.token, self.db_pool)
        return 'cross_module_cap' if existing + usd > cap else None

    async def _live_gate_verdict(self, trade: LeaderTrade) -> Optional[str]:
        """What the live token check would have said, kept with a paper trade so
        paper results can be read with and without the trades LIVE would refuse."""
        risk = self.executor.risk_manager
        if risk is None:
            return None
        try:
            safety = await asyncio.wait_for(risk.safety.check(trade.token, trade.chain), 6)
            return safety.reject_reason(live=True)
        except Exception as e:
            return f'unchecked: {type(e).__name__}'

    async def _at_position_cap(self) -> bool:
        if not self.db_pool or self.max_active_positions <= 0:
            return False
        return await self.store.count_active() >= self.max_active_positions

    async def _at_leader_position_cap(self, wallet: str) -> bool:
        cap = self.settings.copy_max_open_per_leader
        return cap > 0 and await self.store.count_active(wallet) >= cap

    async def _mirror_sell(self, trade: LeaderTrade) -> None:
        def decide(decision, reason, **extra):
            self._decide(trade.chain, trade.wallet, trade.tx_hash, decision, reason, **extra)
        held = await self.store.held_from(trade.chain, trade.token, trade.wallet) if self.store else []
        held = [p for p in held if not p.exit]
        if not held:
            decide('skipped', 'leader_sold_we_dont_hold')
            return
        if await self.store.exit_already_mirrored(trade.tx_hash):
            decide('skipped', 'already_copied')
            return
        # Bought after this sell: it is not about our position.
        if trade.timestamp:
            held = [p for p in held if (p.meta.get('leader_time') or 0) <= trade.timestamp]
        native_price = await self.executor.price_fetcher.native_usd(trade.chain)
        leader_price = trade.price_usd(native_price)
        fraction = trade.sold_fraction if trade.sold_fraction is not None else 1.0
        for position in held:
            part = position
            if position.status == 'pending' and fraction < FULL_EXIT_FRACTION:
                decide('skipped', 'partial_sell_of_unsettled_buy')
                continue
            if fraction < FULL_EXIT_FRACTION and position.tokens:
                if position.entry_usd * fraction < MIN_PARTIAL_EXIT_USD:
                    decide('skipped', 'partial_sell_too_small')
                    continue
                part = await self.store.split(position, fraction)
            await self.store.request_exit(part, 'leader_sold', trade.tx_hash, leader_price)
            decide('exiting', 'leader_sold', trade_id=part.trade_id)
        await self._process_exits()

    # ---- entries in flight ----------------------------------------------

    async def _settle_pending_entries(self) -> None:
        """Resolve buys whose confirmation was not seen."""
        for position in await self.store.pending_entries() if self.store else ():
            tx_hash = position.meta.get('entry_tx')
            age = position.age.total_seconds()
            try:
                if tx_hash:
                    await self._settle_entry(position, tx_hash, age)
                elif age > 300:
                    await self._settle_interrupted_entry(position)
            except RpcError as e:
                logger.debug("pending entry %s: %s", position.trade_id, e)

    async def _settle_entry(self, position: Position, tx_hash: str, age: float) -> None:
        state = await self.executor.transaction_state(position.chain, tx_hash)
        if state == 'unknown':
            if position.chain == 'solana' and age > SOLANA_TX_DEAD_S:
                await self.store.mark_failed(position.trade_id, Fill(False, False, error='expired'))
            elif age > EVM_TX_DEAD_S:
                await self._settle_interrupted_entry(position)
            return
        fill = await self.executor.measure(position.chain, tx_hash, position.token, True)
        if fill.success and fill.native_price:
            await self.store.mark_open(position.trade_id, fill, position.meta)
            logger.info("Buy %s confirmed late", position.trade_id)
        elif not fill.success and not fill.pending:
            await self.store.mark_failed(position.trade_id, fill)

    async def _settle_interrupted_entry(self, position: Position) -> None:
        """The process died between writing the row and learning the outcome."""
        if not position.simulated:
            raw = await self.executor.token_balance(position.chain, position.token)
            others = [p for p in await self.store.open_positions()
                      if p.token == position.token and not p.simulated]
            if raw > 0 and not others:
                decimals = await self.executor.token_decimals(position.chain, position.token)
                native_price = await self.executor.price_fetcher.native_usd(position.chain)
                if not native_price:
                    return
                position.meta['recovered'] = True
                tokens, price = raw / 10 ** decimals, position.meta.get('leader_price')
                if price:  # the rest of a larger balance was not bought by us
                    tokens = min(tokens, 1.2 * position.entry_usd / price)
                await self.store.mark_open(position.trade_id, Fill(
                    True, False, None, tokens, position.entry_usd / native_price,
                    0.0, native_price, source='recovered'), position.meta)
                logger.warning("Recovered interrupted buy %s from the wallet balance",
                               position.trade_id)
                return
        await self.store.mark_failed(position.trade_id, Fill(False, False, error='interrupted'))

    # ---- exits ----------------------------------------------------------

    async def _process_close_flag_files(self) -> None:
        """Close requests from the dashboard: logs/.close_copy_<trade_id>."""
        if not self.store:
            return
        for flag in sorted(Path('logs').glob('.close_copy_*')):
            trade_id = flag.name[len('.close_copy_'):]
            position = await self.store.by_id(trade_id) if trade_id else None
            if position is None or position.status != 'open':
                logger.warning("Close request for %s: no such open position", trade_id)
            elif not position.exit:
                await self.store.request_exit(position, 'manual')
            # The request now lives in the row, so the file can go.
            flag.unlink(missing_ok=True)

    async def _protective_exits(self) -> None:
        """Get out of positions the leader never closes, and publish the open
        result of real ones, which the shared loss breaker counts."""
        stop, max_hours = self.settings.copy_stop_loss_pct, self.settings.copy_max_hold_hours
        if not self.store or not self._due('protect', 60):
            return
        positions = [p for p in await self.store.open_positions() if not p.exit or not p.simulated]
        prices: Dict[str, Dict[str, float]] = {}
        priced = [p for p in positions if p.tokens and (stop > 0 or not p.simulated)]
        for chain in {p.chain for p in priced}:
            prices[chain] = await self.executor.price_fetcher.token_prices(
                chain, [p.token for p in priced if p.chain == chain])
        below = set()
        for p in positions:
            price = prices.get(p.chain, {}).get(p.token)
            if price and p.tokens and not p.simulated:
                await self.store.save_mark(p, p.tokens * price - p.entry_usd)
            if p.exit:
                continue
            if max_hours > 0 and p.age.total_seconds() > max_hours * 3600:
                await self.store.request_exit(p, 'max_hold')
            elif stop > 0 and price and p.tokens and price <= p.entry_price * (1 - stop / 100):
                # Two readings in a row, so one bad print cannot sell us out.
                if p.trade_id in self._below_stop:
                    await self.store.request_exit(p, 'stop_loss')
                else:
                    below.add(p.trade_id)
        self._below_stop = below

    async def _follow_leader_exits(self) -> None:
        """Close mirrors whose leader no longer holds the token. Catches sells
        the monitor missed and tokens the leader moved away."""
        if not self.store or not self._due('reconcile', self.settings.copy_reconcile_minutes * 60):
            return
        by_leader: Dict[Tuple[str, str], List[Position]] = {}
        for p in await self.store.open_positions():
            if not p.exit and p.age.total_seconds() > 300:
                by_leader.setdefault((p.chain, p.leader), []).append(p)
        for (chain, leader), positions in by_leader.items():
            try:
                if chain == 'solana':
                    held = await self.executor.rpc.held_mints(leader)
                    gone = [p for p in positions if p.token not in held]
                else:
                    gone = [p for p in positions if await self.executor.token_balance(
                        chain, p.token, leader) == 0]
            except Exception as e:
                logger.debug("holdings of %s unavailable: %s", leader[:10], type(e).__name__)
                continue
            for p in gone:
                logger.info("Leader %s no longer holds %s, closing %s",
                            leader[:10], p.token[:12], p.trade_id)
                await self.store.request_exit(p, 'leader_exited')

    async def _process_exits(self) -> None:
        if not self.store:
            return
        async with self._exit_lock:
            now = time.time()
            for position in await self.store.open_positions():
                if position.exit and position.exit.get('next_try', 0) <= now:
                    await self._attempt_exit(position)

    async def _attempt_exit(self, position: Position) -> None:
        state = position.exit
        if position.tokens is None:
            await self.store.close_unpriced(position, 'token quantity was never recorded')
            logger.warning("Closed %s without a result: its token quantity is unknown",
                           position.trade_id)
            return
        if state.get('tx'):
            fill = await self._resolve_exit_tx(position)
            if fill is None:
                return
        else:
            attempts = int(state['attempts'])

            async def on_send(tx_hash: str) -> None:
                state['tx'], state['sent_at'] = tx_hash, time.time()
                await self.store.save_meta(position)
            slippage = (solana_slippage_ladder(self.settings.copy_solana_sell_slippage_bps, attempts)
                        if position.chain == 'solana' else
                        int(evm_slippage_ladder(self.settings.copy_evm_slippage_pct, attempts) * 100))
            fill = await self.executor.sell(
                position.chain, position.token, position.tokens, position.decimals, slippage,
                position.simulated, on_send)
        await self._apply_exit(position, fill)

    async def _resolve_exit_tx(self, position: Position) -> Optional[Fill]:
        """Outcome of an exit already sent; None while it is still open."""
        state = position.exit
        try:
            landed = await self.executor.transaction_state(position.chain, state['tx'])
        except Exception as e:
            logger.debug("exit state of %s: %s", position.trade_id, type(e).__name__)
            return None
        if landed == 'confirmed':
            return await self.executor.measure(position.chain, state['tx'], position.token, False)
        if landed == 'failed':
            tx_hash = state.pop('tx')
            fill = await self.executor.measure(position.chain, tx_hash, position.token, False)
            fill.success = fill.pending = False
            return fill
        limit = SOLANA_TX_DEAD_S if position.chain == 'solana' else EVM_TX_DEAD_S
        if time.time() - state['sent_at'] > limit:
            state.pop('tx')
            return Fill(False, False, error='sell expired unconfirmed')
        return None

    async def _apply_exit(self, position: Position, fill: Fill) -> None:
        state = position.exit
        if fill.success and fill.native_price > 0:
            await self._book_exit(position, fill)
            return
        if fill.success or fill.pending:
            # Landed but not yet priced or readable: settle it, never resend.
            state.setdefault('sent_at', time.time())
            state['tx'] = fill.tx_hash
            await self.store.save_meta(position)
            return
        if fill.error and 'live orders are blocked' in fill.error:
            self._warn(f'blocked:{position.trade_id}',
                       f"Exit of {position.trade_id} waits: {fill.error}")
            return

        state['attempts'] = attempts = int(state['attempts']) + 1
        state['last_error'] = fill.error
        state.pop('tx', None)
        state.pop('sent_at', None)
        if not fill.simulated:
            state['burnt_usd'] = (state.get('burnt_usd', 0.0)
                                  + fill.fee_native * fill.native_price)
        state['next_try'] = time.time() + min(600, 15 * 2 ** min(attempts, 6))
        if fill.error == 'no on-chain balance' and attempts >= 3:
            await self.store.close_unpriced(position, 'tokens are no longer in the wallet')
            logger.error("Closed %s: its tokens are no longer in the wallet", position.trade_id)
            return
        if fill.no_market:
            state.setdefault('no_market_since', time.time())
            if position.simulated and time.time() - state['no_market_since'] > WRITE_OFF_AFTER_S:
                await self._book_exit(position, Fill(True, True, source='write_off'))
                return
        else:
            state.pop('no_market_since', None)
        await self.store.save_meta(position)
        log = logger.warning if position.simulated else logger.error
        log("Exit of %s failed (attempt %d): %s", position.trade_id, attempts, fill.error)

    async def _book_exit(self, position: Position, fill: Fill) -> None:
        state = position.exit
        proceeds = fill.value_usd - state.get('burnt_usd', 0.0)  # gas of reverted attempts
        exit_price = max(0.0, proceeds) / position.tokens
        pnl = await self.store.close(position, proceeds, exit_price, fill.tx_hash, {
            'exit_reason': state['reason'], 'exit_fill_source': fill.source,
            'exit_fee_usd': round(fill.fee_native * fill.native_price, 6)})
        pct = pnl / position.entry_usd * 100 if position.entry_usd > 0 else 0.0
        self._decisions['closed'] += 1
        self._window['closed'] += 1
        logger.info("Closed %s (%s, %s): %+.2f USD (%+.1f%%)", position.trade_id,
                    state['reason'], 'paper' if position.simulated else 'live', pnl, pct)
        if not position.simulated and self.executor.risk_manager is not None:
            self.executor.risk_manager.update_trade_metrics({'success': True, 'profit': pnl})
        if (self.settings.probation_gate_enabled
                and pct <= -self.settings.probation_loss_pct_threshold):
            await self._set_probation(position.chain, position.leader, f'loss_{pct:.1f}pct')
        await self._record_slippage(position.chain, position.leader, position.token, 'sell',
                                    state.get('source_tx'), fill, state.get('leader_price'), None,
                                    our_price=exit_price)

    async def _record_slippage(self, chain: str, leader: str, token: str, side: str,
                               leader_tx: Optional[str], fill: Fill,
                               leader_price: Optional[float], leader_time: Optional[datetime],
                               our_price: Optional[float] = None) -> None:
        if not self.settings.slippage_tracking_enabled or not leader_price:
            return
        from modules.copy_trading.slippage_tracker import SlippageObservation, persist_observation
        await persist_observation(self.db_pool, SlippageObservation(
            chain=chain, leader_wallet=leader, token_address=token, side=side,
            leader_tx_hash=leader_tx, our_tx_hash=fill.tx_hash,
            leader_fill_price_usd=leader_price, our_fill_price_usd=our_price or fill.token_price,
            leader_fill_ts=leader_time, our_fill_ts=datetime.now(timezone.utc),
            is_simulated=fill.simulated, notes={'source': fill.source}))

    # ---- leader scores --------------------------------------------------

    async def _leader_row(self, chain: str, wallet: str):
        return await self.db_pool.fetchrow(
            "SELECT score, kelly_fraction, last_scored_at, on_probation, probation_until, "
            "probation_reason FROM copy_leader_scores "
            "WHERE chain = $1 AND lower(wallet_address) = lower($2)", chain, wallet)

    async def _get_leader_kelly(self, chain: str, wallet: str) -> float:
        """Share of the cap for this leader; 1.0 when Kelly sizing is off."""
        if not self.settings.kelly_sizing_enabled:
            return 1.0
        row = await self._leader_row(chain, wallet)
        if row is None or row['kelly_fraction'] is None or row['last_scored_at'] is None:
            return self.settings.kelly_probation_fraction
        age = datetime.now(timezone.utc).replace(tzinfo=None) - row['last_scored_at']
        if age.total_seconds() > self.settings.kelly_staleness_days * 86400:
            return self.settings.kelly_probation_fraction
        return max(0.0, min(0.25, float(row['kelly_fraction'])))

    async def _get_score_multiplier(self, chain: str, wallet: str) -> float:
        """Shrinks (never grows) the cap for leaders with a weak score."""
        if not self.settings.copy_score_sizing_enabled:
            return 1.0
        row = await self._leader_row(chain, wallet)
        floor = self.settings.copy_score_sizing_floor
        if row is None or row['score'] is None:
            return floor
        return max(floor, min(1.0, float(row['score']) / 100.0))

    async def _probation_reason(self, chain: str, wallet: str) -> Optional[str]:
        if not self.settings.probation_gate_enabled:
            return None
        row = await self._leader_row(chain, wallet)
        if not row or not row['on_probation'] or row['probation_until'] is None:
            return None
        if row['probation_until'] <= datetime.now(timezone.utc):
            return None
        return row['probation_reason'] or 'benched'

    async def _set_probation(self, chain: str, wallet: str, reason: str) -> None:
        """Bench a leader for new buys. A longer existing bench stands."""
        # EVM addresses are stored lower-case; base58 is case-sensitive.
        address = wallet if chain == 'solana' else wallet.lower()
        await self.db_pool.execute(
            "INSERT INTO copy_leader_scores (chain, wallet_address, source, on_probation, "
            "probation_until, probation_reason, probation_set_at) "
            "VALUES ($1, $2, 'auto_probation', TRUE, NOW() + make_interval(days => $3), $4, NOW()) "
            "ON CONFLICT (chain, wallet_address) DO UPDATE SET on_probation = TRUE, "
            "probation_until = GREATEST(COALESCE(copy_leader_scores.probation_until, NOW()), "
            "EXCLUDED.probation_until), probation_reason = EXCLUDED.probation_reason, "
            "probation_set_at = NOW()",
            chain, address, int(self.settings.probation_days), reason[:120])
        logger.warning("Leader %s on %s benched for %dd: %s", wallet[:10], chain,
                       int(self.settings.probation_days), reason)

    async def _maybe_refresh_leaders(self) -> None:
        if (not self.settings.copy_leader_refresh_enabled or not self.db_pool or not self.targets
                or not self._due('leaders', self.settings.copy_leader_refresh_interval_hours * 3600)):
            return
        dead = []
        for target in list(self.targets):
            chain, address = self._target_chain_addr(target)
            if chain is None:
                continue
            reason = await self._refresh_leader(target, chain, address)
            if reason:
                dead.append(f'{target[:20]} ({reason})')
        if dead:
            logger.warning("%d of %d leaders are inactive; consider replacing them in "
                           "target_wallets: %s", len(dead), len(self.targets), '; '.join(dead))

    async def _refresh_leader(self, target: str, chain: str, address: str) -> Optional[str]:
        """Rescore one leader; returns why it counts as dead, if it does."""
        from modules.copy_trading.leader_scorer import score_leader, upsert_score
        from modules.copy_trading.wallet_discovery import _load_leader_trades
        s = self.settings
        metrics = score_leader(chain, address, await _load_leader_trades(self.db_pool, chain, address))
        await upsert_score(
            self.db_pool, metrics, source='manual',
            probation_score_threshold=(s.probation_score_threshold
                                       if s.probation_gate_enabled else None),
            probation_days=s.probation_days)
        await self._track_peak_and_decay(chain, address, metrics)
        seen = self._last_activity.get(target)
        last = await self.db_pool.fetchval(
            "UPDATE copy_leader_scores SET last_activity_at = GREATEST(last_activity_at, "
            "to_timestamp($3::float8)) WHERE chain = $1 AND lower(wallet_address) = lower($2) "
            "RETURNING last_activity_at", chain, address, seen)
        now = time.time()
        reason = None
        if last is not None:
            self._record_activity(target, last.timestamp())
            idle_days = (now - last.timestamp()) / 86400
            if idle_days > s.copy_dead_leader_days:
                reason = f'no on-chain activity for {idle_days:.0f}d'
        elif now - self._started_at > s.copy_leader_refresh_interval_hours * 3600:
            reason = 'no transaction ever seen'
        await self.db_pool.execute(
            "UPDATE copy_leader_scores SET is_dead = $3, dead_reason = $4, dead_flagged_at = "
            "CASE WHEN $3 THEN COALESCE(dead_flagged_at, NOW()) END "
            "WHERE chain = $1 AND lower(wallet_address) = lower($2)",
            chain, address, reason is not None, reason)
        return reason

    async def _track_peak_and_decay(self, chain: str, address: str, metrics) -> None:
        """Remember the best score; optionally bench a leader far below it."""
        s = self.settings
        if metrics.score is None:
            return
        peak = await self.db_pool.fetchval(
            "UPDATE copy_leader_scores SET peak_score = GREATEST(COALESCE(peak_score, 0), $3) "
            "WHERE chain = $1 AND lower(wallet_address) = lower($2) RETURNING peak_score",
            chain, address, float(metrics.score))
        if (not s.copy_score_decay_demotion_enabled or not peak
                or metrics.trade_count_30d < s.copy_score_decay_min_trades):
            return
        if metrics.score < float(peak) * (1 - s.copy_score_decay_pct / 100):
            await self._set_probation(
                chain, address, f'score_decay_{metrics.score:.1f}_from_peak_{float(peak):.1f}')

    # ---- discovery and shadow copies (cannot trade) ----------------------

    async def _maybe_run_discovery_v3(self) -> None:
        if not self.settings.copy_auto_discovery_enabled or not self.db_pool:
            return
        if not self._due('discovery', 900):
            return
        # The schedule is kept in the database: with a process-local timer every
        # restart would start a fresh sweep and burn the API budget.
        last = await self.db_pool.fetchrow(
            "SELECT value, EXTRACT(EPOCH FROM NOW() - updated_at)::float8 AS age "
            "FROM config_settings "
            "WHERE config_type = 'copytrading_diagnostics' AND key = 'last_discovery_sweep'")
        if last is not None:
            wait_hours = self.settings.copy_auto_discovery_interval_hours
            if not json.loads(last['value']).get('external_candidates'):
                wait_hours = min(wait_hours, DEGRADED_SWEEP_RETRY_HOURS)
            if last['age'] < wait_hours * 3600:
                return
        from modules.copy_trading import discovery_v3
        cfg = await discovery_v3.load_config(self.db_pool)
        key = await RPCProvider.get_api_key('HELIUS_API')
        cfg.helius_api_key = key[0] if key else None
        if cfg.helius_api_key and 'rpc_solana' not in cfg.sources:
            cfg.sources = (*cfg.sources, 'rpc_solana')
        cfg.sol_price_usd = await self.executor.price_fetcher.native_usd('solana')
        summary = await discovery_v3.run_discovery_sweep(self.db_pool, cfg)
        await self.db_pool.execute(
            "INSERT INTO config_settings (config_type, key, value, updated_at) "
            "VALUES ('copytrading_diagnostics', 'last_discovery_sweep', $1, NOW()) "
            "ON CONFLICT (config_type, key) DO UPDATE SET value = $1, updated_at = NOW()",
            json.dumps(summary))

    async def _maybe_tick_shadow_sim(self) -> None:
        if (not self.settings.copy_shadow_sim_enabled or not self.db_pool
                or not self._due('shadow', self.settings.copy_shadow_sim_interval_s)):
            return
        from modules.copy_trading.shadow_simulator import load_config, tick
        await tick(self.db_pool, await load_config(self.db_pool))

    # ---- execution wallets for the funding panel -------------------------

    async def _persist_execution_wallets(self) -> None:
        """Publish the PUBLIC addresses that would pay for copies."""
        if not self.db_pool:
            return
        executor = self.executor
        values = {
            'evm_execution_wallet': executor.evm_wallet or '',
            'solana_execution_wallet': executor.solana_wallet or '',
            'evm_wallet_address_stored': executor.stored_evm_wallet or '',
            'wallet_address_secret_mismatch': str(executor.wallet_address_secret_mismatch).lower(),
        }
        try:
            await self.db_pool.executemany(
                "INSERT INTO config_settings (config_type, key, value) "
                "VALUES ('copytrading_diagnostics', $1, $2) "
                "ON CONFLICT (config_type, key) DO UPDATE SET value = $2", list(values.items()))
        except Exception as e:
            logger.warning("Execution wallets not shown on the dashboard: %s", e)
