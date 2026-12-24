"""Buys freshly listed Solana tokens that survive screening, and manages the exits.

Flow: listener -> watchlist (minimum age) -> DexScreener, mint account and
RugCheck gates -> round-trip quote -> buy -> monitor -> sell.

Accounting: cost and proceeds are the SOL that left and entered the wallet
(paper: a Jupiter quote for the exact size plus network costs). Market prices
only decide when to sell. USD figures use the SOL price of that moment.
"""
import asyncio
import json
import logging
import math
import os
import statistics
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from core.dry_run import is_global_kill_switch, is_module_paused
from core.live_gate import entries_allowed
from modules.sniper.core.solana_listener import NewPool, SolanaListener
from modules.sniper.core.token_safety import (
    Market, Rejection, ScreenConfig, market_rejection, score, token_rejection)
from modules.solana_strategies.jupiter_helper import JupiterHelper, SwapResult, load_keypair
from modules.solana_strategies.paper import PaperCosts, paper_swap, round_trip
from modules.solana_strategies.rugcheck import fetch_report
from modules.solana_strategies.solana_rpc import BASE_FEE_LAMPORTS, LAMPORTS_PER_SOL, SOL_MINT, SolanaRPC
from modules.solana_trading.core.market_data import PriceClient, dexscreener_pairs
from modules.solana_trading.core.safety_engine import SafetyConfig, SafetyEngine

logger = logging.getLogger("SniperEngine")

MODULE = "sniper"
FLAG_DIR = Path("logs")
MAX_WATCH_S = 3600.0             # a pool that is still unattractive after an hour is dropped
MAX_ENTRY_DEVIATION = 0.15       # quoted fill vs. market price
LIQUIDITY_PULLED = 0.4           # sell when liquidity falls below this share of its entry value
PENDING_EXPIRY_S = 300.0         # a blockhash lives about 90 s
WRITE_OFF_ATTEMPTS = 5           # paper only: exits Jupiter refuses to route
WRITE_OFF_AFTER_S = 600.0
STORE_RETRY_S = (1, 2, 4, 8, 15, 30, 60, 60, 60)   # rides out a database restart
EXTERNAL = "tokens left the wallet outside the bot"

DEFAULTS: Dict[str, Any] = {
    "trade_amount": 0.05,
    "slippage": 10.0,
    "priority_fee": 1_000_000,
    "min_liquidity": 25_000.0,
    "test_mode": False,
    "test_mode_min_liquidity": 1_000.0,
    "safety_check_enabled": True,
    "take_profit_pct": 100.0,
    "stop_loss_pct": 15.0,
    "max_hold_minutes": 60.0,
    "max_active_positions": 25,
    "gas_buffer_usd": 0.5,
    "sniper_live_enabled": False,
    "sniper_quality_gates_enabled": True,
    "sniper_min_token_age_seconds": 180.0,
    "sniper_min_entry_age_seconds": 180.0,
    "sniper_min_holder_count": 50,
    "sniper_max_dev_holding_pct": 15.0,
    "sniper_min_buy_sell_ratio": 2.0,
    "sniper_bsr_fallback_mode": "skip_gate",
    "sniper_min_safety_score": 70,
    "sniper_max_round_trip_pct": 10.0,
    "sniper_partial_take_pct": 30.0,
    "sniper_partial_take_size_pct": 50.0,
    "sniper_trail_after_partial": True,
    "sniper_max_daily_loss_usd": 50.0,
    "sniper_entry_cooldown_seconds": 60.0,
    "sniper_watchlist_max_size": 500,
    "sniper_watchlist_recheck_secs": 15.0,
    "sniper_monitor_interval_s": 5.0,
    "sniper_paper_priority_fee_lamports": 200_000,
    "sniper_paper_failed_tx_rate": 0.15,
    "sniper_paper_latency_s": 2.0,
}


def utcnow() -> datetime:
    """Naive UTC, as sniper_trades stores it."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def parse_setting(key: str, value: Optional[str]) -> Any:
    """`value` in the type of the default; the default itself when it is unusable."""
    default = DEFAULTS[key]
    if value is None or not str(value).strip():
        return default
    text = str(value).strip()
    if isinstance(default, bool):
        return text.lower() in ("true", "1", "yes")
    if isinstance(default, str):
        return text
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        logger.warning("sniper_config.%s=%r is not a number, using %s", key, text, default)
        return default
    return type(default)(number)


@dataclass
class Snipe:
    """An open position. Cost and amount cover only what is still held."""
    trade_id: str
    mint: str
    symbol: str
    cost_sol: float                  # everything the buy took from the wallet
    is_simulated: bool
    amount_raw: int = 0
    decimals: int = 0
    entry_price: float = 0.0         # USD per token, from the fill
    sol_price_at_entry: float = 0.0
    opened_at: datetime = field(default_factory=utcnow)
    entry_tx: Optional[str] = None
    price: float = 0.0
    liquidity: Optional[float] = None
    not_before: float = 0.0          # price exits wait until then after a quote contradicted one
    meta: Dict = field(default_factory=dict)

    @property
    def amount(self) -> float:
        return self.amount_raw / 10 ** self.decimals

    @property
    def cost_usd(self) -> float:
        return self.cost_sol * self.sol_price_at_entry

    @property
    def age_s(self) -> float:
        return (utcnow() - self.opened_at).total_seconds()


def exit_signal(snipe: Snipe, cfg: Dict[str, Any], price: Optional[float]) -> Optional[Tuple[str, float]]:
    """(reason, fraction to sell). Without a price only the time stop applies."""
    if cfg["max_hold_minutes"] > 0 and snipe.age_s >= cfg["max_hold_minutes"] * 60:
        return "TIME_STOP", 1.0
    entry_liquidity = snipe.meta.get("liquidity_at_entry")
    if entry_liquidity and snipe.liquidity is not None and snipe.liquidity < LIQUIDITY_PULLED * entry_liquidity:
        return "LIQUIDITY_PULLED", 1.0
    if not price or snipe.entry_price <= 0:
        return None
    pnl = (price / snipe.entry_price - 1) * 100
    if pnl >= abs(cfg["take_profit_pct"]):
        return "TAKE_PROFIT", 1.0
    partial = snipe.meta.get("partial_taken")
    size = min(1.0, cfg["sniper_partial_take_size_pct"] / 100)
    if not partial and size > 0 and 0 < cfg["sniper_partial_take_pct"] <= pnl:
        return "PARTIAL_TAKE", size
    stop = abs(cfg["stop_loss_pct"])
    if partial and cfg["sniper_trail_after_partial"]:
        high = max(snipe.meta.get("high", 0.0), snipe.entry_price)
        return ("TRAIL_STOP", 1.0) if price <= high * (1 - stop / 100) else None
    return ("STOP_LOSS", 1.0) if pnl <= -stop else None


@dataclass
class Watched:
    pool: NewPool
    next_at: float
    wait_s: float


class SniperEngine:
    def __init__(self, db_pool=None):
        self.db_pool = db_pool
        self.dry_run = os.getenv("DRY_RUN", "true").strip().lower() not in ("false", "0", "no")
        self.cfg: Dict[str, Any] = dict(DEFAULTS)
        self.rpc = SolanaRPC()
        self.listener = SolanaListener(self.rpc)
        self.prices = PriceClient()
        self.safety = SafetyEngine()
        self.jupiter: Optional[JupiterHelper] = None
        self.risk_manager = None
        self.wallet: Optional[str] = None
        self.sol_price = 0.0

        self.active_snipes: Dict[str, Snipe] = {}
        self.watchlist: Dict[str, Watched] = {}
        self.is_running = False
        self.last_monitor_at = 0.0
        self._locks: Dict[str, asyncio.Lock] = {}
        self._tasks: Set[asyncio.Task] = set()
        self._warned: Dict[str, float] = {}
        self._daily_pnl_usd = 0.0
        self._day = utcnow().date()
        self._last_entry = -math.inf
        self._traded: Deque[str] = deque(maxlen=2000)      # one attempt per token
        self._unrestored = True
        self.stats: Counter = Counter()
        self.rejections: Counter = Counter()
        self._ratios: Deque[float] = deque(maxlen=200)

    # ---- configuration -------------------------------------------------

    async def load_settings(self) -> None:
        """Read sniper_config. A failed read keeps the last good values."""
        if self.db_pool:
            try:
                rows = await self.db_pool.fetch(
                    "SELECT key, value FROM config_settings WHERE config_type = 'sniper_config'")
            except Exception as exc:
                logger.error("Settings could not be read, keeping the current ones: %s", type(exc).__name__)
                rows = None
            if rows is not None:
                stored = {r["key"]: r["value"] for r in rows}
                self.cfg = {k: parse_setting(k, stored.get(k)) for k in DEFAULTS}
                chain = str(stored.get("chain") or "solana").lower()
                if str(stored.get("sniper_evm_enabled")).lower() == "true" or chain not in ("solana", "all"):
                    self._warn("evm", "EVM sniping was removed; only Solana pools are watched", every_s=86400)
        slippage = max(1, int(self.cfg["slippage"] * 100))
        self.safety.config = SafetyConfig(
            pumpfun_slippage_bps=slippage, pumpfun_close_slippage_bps=max(slippage, 1200))
        if self.jupiter:
            self.jupiter.max_priority_fee_lamports = max(0, self.cfg["priority_fee"])

    def check_live_settings(self) -> None:
        if self.dry_run:
            return
        if not self.cfg["safety_check_enabled"]:
            raise RuntimeError("safety_check_enabled=false in LIVE mode is not allowed")
        if self.cfg["test_mode"]:
            raise RuntimeError("test_mode=true in LIVE mode is not allowed")

    @property
    def screen_config(self) -> ScreenConfig:
        cfg, test = self.cfg, self.cfg["test_mode"] and self.dry_run
        return ScreenConfig(
            min_liquidity=cfg["test_mode_min_liquidity"] if test else cfg["min_liquidity"],
            min_buy_sell_ratio=cfg["sniper_min_buy_sell_ratio"],
            skip_missing_ratio=cfg["sniper_bsr_fallback_mode"] == "skip_gate",
            min_holders=cfg["sniper_min_holder_count"],
            max_holder_pct=cfg["sniper_max_dev_holding_pct"],
            min_score=cfg["sniper_min_safety_score"],
            safety_checks=cfg["safety_check_enabled"] or not self.dry_run,
            quality_gates=cfg["sniper_quality_gates_enabled"] and not test)

    @property
    def paper_costs(self) -> PaperCosts:
        return PaperCosts(self.cfg["sniper_paper_priority_fee_lamports"], self.cfg["sniper_paper_failed_tx_rate"],
                          self.cfg["sniper_paper_latency_s"])

    # ---- lifecycle -----------------------------------------------------

    def set_risk_manager(self, risk_manager) -> None:
        self.risk_manager = risk_manager
        risk_manager.set_balance_provider(self._wallet_balance_usd)

    async def initialize(self) -> None:
        await self.load_settings()
        self.check_live_settings()
        key = await self._private_key()
        if key:
            try:
                self.wallet = str(load_keypair(key).pubkey())
            except (ValueError, TypeError) as exc:
                logger.error("SOLANA_MODULE_PRIVATE_KEY is unusable: %s", type(exc).__name__)
                key = None
        if not self.dry_run and not key:
            logger.error("LIVE mode without a usable SOLANA_MODULE_PRIVATE_KEY: nothing can be traded")
        # In DRY_RUN the helper never receives the key, so it cannot sign.
        self.jupiter = JupiterHelper(private_key=None if self.dry_run else key, rpc=self.rpc, caller="Sniper")
        await self.load_settings()
        await self._load_daily_pnl()
        await self._restore()
        logger.info("Sniper: %s, sources=%s, size %.3f SOL, %d open position(s)", "DRY_RUN" if self.dry_run else "LIVE",
                    ",".join(s.name for s in self.listener.sources), self.cfg["trade_amount"], len(self.active_snipes))

    @staticmethod
    async def _private_key() -> Optional[str]:
        value = None
        try:
            from security.secrets_manager import secrets
            value = await secrets.get_async("SOLANA_MODULE_PRIVATE_KEY")
        except Exception as exc:
            logger.warning("Secrets manager: %s", type(exc).__name__)
        value = value or os.getenv("SOLANA_MODULE_PRIVATE_KEY")
        if value and value.startswith("gAAAAAB"):
            logger.error("SOLANA_MODULE_PRIVATE_KEY could not be decrypted (check the encryption key)")
            return None
        return value

    async def run(self) -> None:
        """Separate loops: slow discovery must never delay an exit."""
        self.is_running = True
        try:
            await asyncio.gather(
                self._loop(self._monitor, lambda: max(2.0, self.cfg["sniper_monitor_interval_s"])),
                self._loop(self._discover, lambda: self.listener.poll_interval),
                self._loop(self._screen_watchlist, lambda: max(5.0, self.cfg["sniper_watchlist_recheck_secs"])),
                self._loop(self._housekeeping, lambda: 60.0))
        finally:
            self.is_running = False

    async def _loop(self, step, interval) -> None:
        while self.is_running:
            try:
                await step()
            except Exception:
                logger.exception("%s failed", step.__name__)
            deadline = time.monotonic() + interval()
            while self.is_running and time.monotonic() < deadline:
                await asyncio.sleep(min(1.0, max(0.05, deadline - time.monotonic())))

    async def shutdown(self) -> None:
        """Positions stay open across restarts; they are restored from the database."""
        self.is_running = False
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=6)
        for snipe in self.active_snipes.values():
            if snipe.amount_raw or snipe.meta.get("pending"):
                await self._save(snipe)
        for resource in (self.jupiter, self.rpc, self.prices):
            if resource:
                await resource.close()
        logger.info("Sniper stopped, %d position(s) kept open", len(self.active_snipes))

    def _warn(self, key: str, message: str, *args, every_s: float = 900.0) -> None:
        now = time.monotonic()
        if now - self._warned.get(key, -math.inf) >= every_s:
            self._warned[key] = now
            logger.warning(message, *args)

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)

        def finished(done: asyncio.Task) -> None:
            self._tasks.discard(done)
            if not done.cancelled() and done.exception():
                logger.error("Position task failed", exc_info=done.exception())
        task.add_done_callback(finished)

    async def _housekeeping(self) -> None:
        self._roll_day()
        await self.load_settings()
        if self._unrestored:
            await self._restore()
        await self._persist_runtime_stats()
        self._warned = {k: t for k, t in self._warned.items() if time.monotonic() - t < 86400}
        self._locks = {m: lock for m, lock in self._locks.items() if lock.locked() or m in self.active_snipes}
        if time.monotonic() - self._warned.get("stats", -math.inf) > 300:
            self._warned["stats"] = time.monotonic()
            ratio = statistics.median(self._ratios) if self._ratios else None
            logger.info(
                "Pools %d | watched %d | checks %d, passed %d | rejected %s | median buy/sell %s | "
                "open %d | today $%+.2f | listener %s", self.listener.stats["pools_detected"], len(self.watchlist),
                self.stats["evaluated"], self.stats["passed"], dict(self.rejections.most_common()),
                f"{ratio:.2f}" if ratio is not None else "-", len(self.active_snipes), self._daily_pnl_usd,
                self.listener.status)

    # ---- gates ---------------------------------------------------------

    def _exit_blocked(self) -> bool:
        """Real sells stop for DRY_RUN and the kill switch, not for a pause."""
        return self.dry_run or is_global_kill_switch()

    def _entry_block(self) -> Optional[str]:
        if is_global_kill_switch():
            return "kill switch"
        if is_module_paused(MODULE):
            return "module paused"
        if self._unrestored:
            return "open positions could not be read from the database"
        limit = self.cfg["sniper_max_daily_loss_usd"]
        self._roll_day()
        if limit > 0 and self._daily_pnl_usd <= -limit:
            return f"daily loss limit (${self._daily_pnl_usd:.2f})"
        if self.safety.breaker_remaining_s():
            return "too many failed exits"
        if self.sol_price <= 0:
            return "SOL price unknown"
        if not self.dry_run and not self.cfg["sniper_live_enabled"]:
            return "LIVE mode, but sniper_live_enabled is false"
        if len(self.active_snipes) >= self.cfg["max_active_positions"]:
            return "position limit"
        return None

    def _roll_day(self) -> None:
        today = utcnow().date()
        if today != self._day:
            self._day, self._daily_pnl_usd = today, 0.0

    # ---- discovery and screening ----------------------------------------

    async def _discover(self) -> None:
        for pool in await self.listener.poll():
            self.watch(pool)

    def watch(self, pool: NewPool) -> None:
        if pool.mint in self.watchlist or pool.mint in self.active_snipes or pool.mint in self._traded:
            return
        if len(self.watchlist) >= self.cfg["sniper_watchlist_max_size"]:
            self.watchlist.pop(next(iter(self.watchlist)))
            self.stats["watchlist_dropped"] += 1
        age = max(30.0, self.cfg["sniper_min_token_age_seconds"], self.cfg["sniper_min_entry_age_seconds"])
        self.watchlist[pool.mint] = Watched(pool, pool.created_at + age, 60.0)

    async def _screen_watchlist(self) -> None:
        now = time.time()
        for mint, watched in list(self.watchlist.items()):
            if now - watched.pool.created_at > MAX_WATCH_S:
                del self.watchlist[mint]
                self.stats["expired"] += 1
        due = [m for m, w in self.watchlist.items() if w.next_at <= now]
        if not due:
            return
        blocked = self._entry_block()
        if blocked:
            self._warn(f"entry:{blocked.split(' (')[0]}", "No new entries: %s", blocked)
            return
        pairs = await dexscreener_pairs(await self.prices.session(), due)
        config = self.screen_config
        for mint in due:
            watched = self.watchlist.get(mint)
            if not watched or not self.is_running:
                continue
            if time.monotonic() - self._last_entry < self.cfg["sniper_entry_cooldown_seconds"]:
                break                     # still due, looked at again in the next round
            started = time.time()
            try:
                rejection, market, report = await self._screen(mint, pairs.get(mint), config)
            except Exception as exc:      # malformed data for one token must not hold up the queue
                logger.warning("Screening %s failed: %r", mint, exc)
                rejection = Rejection("screen_error", type(exc).__name__)
            self.stats["evaluated"] += 1
            if rejection:
                self.rejections[rejection.code] += 1
                logger.info("Rejected %s: %s", mint, rejection.detail)
                if rejection.final:
                    del self.watchlist[mint]
                    self._traded.append(mint)
                else:
                    watched.next_at = time.time() + watched.wait_s
                    watched.wait_s = min(watched.wait_s * 2, 900.0)
                continue
            self.stats["passed"] += 1
            meta = {
                "symbol": market.symbol, "source": watched.pool.source, "detection_path": "polling",
                "pool": watched.pool.pool, "liquidity_at_entry": market.liquidity_usd,
                "buys": market.buys, "sells": market.sells, "block_time_anchored": True,
                "holders": report.holders if report else None, "warnings": report.warn_risks if report else [],
                "safety_score": score(report) if report else None,
                "timing": {"detect_to_rpc_receipt_ms": round((watched.pool.seen_at - watched.pool.created_at) * 1000),
                           "safety_ms": round((time.time() - started) * 1000)}}
            del self.watchlist[mint]
            self._traded.append(mint)
            await self._enter(mint, market, meta, watched.pool.created_at)
            if self._entry_block():
                break

    async def _screen(self, mint: str, pair: Optional[Dict], config: ScreenConfig):
        """(rejection or None, market, RugCheck report). Cheap checks come first."""
        if not pair:
            return Rejection("no_market_data", "not on DexScreener yet"), None, None
        market = Market.from_pair(pair)
        if market.ratio is not None:
            self._ratios.append(market.ratio)
        rejection = market_rejection(market, config)
        if rejection:
            return rejection, market, None
        blockers = await self.rpc.mint_blockers(mint) if config.safety_checks else []
        report = None
        if not blockers and blockers is not None and (config.safety_checks or config.quality_gates):
            report = await fetch_report(await self.prices.session(), mint)
        return token_rejection(blockers, report, config), market, report

    # ---- entries -------------------------------------------------------

    async def _enter(self, mint: str, market: Market, meta: Dict, created_at: float) -> bool:
        async with self._locks.setdefault(mint, asyncio.Lock()):
            if self._entry_block() or mint in self.active_snipes:
                return False
            amount_sol = self.cfg["trade_amount"]
            lamports = int(amount_sol * LAMPORTS_PER_SOL)
            slippage = self.safety.slippage_bps("pumpfun")
            trip = await round_trip(self.jupiter, mint, lamports, slippage, self.paper_costs)
            decimals = await self.rpc.mint_decimals(mint) if not trip.error else None
            problem = trip.error or ("decimals unknown" if decimals is None else "")
            if not problem:
                fill = amount_sol * self.sol_price / (trip.tokens / 10 ** decimals)
                if trip.cost_pct > self.cfg["sniper_max_round_trip_pct"]:
                    problem = f"round trip costs {trip.cost_pct:.1f}%"
                elif abs(fill / market.price_usd - 1) > MAX_ENTRY_DEVIATION:
                    problem = f"fill price {fill:.4g} is far from market price {market.price_usd:.4g}"
            if not problem and not self.dry_run:
                problem = await self._live_entry_problem(mint, amount_sol)
            if problem:
                self.rejections["not_tradable"] += 1
                logger.info("Entry %s rejected: %s", mint, problem)
                return False

            meta["round_trip_cost_pct"] = round(trip.cost_pct, 2)
            snipe = Snipe(f"snipe_{uuid.uuid4().hex[:12]}", mint, market.symbol or mint[:8], amount_sol, self.dry_run,
                          decimals=decimals, sol_price_at_entry=self.sol_price, entry_price=market.price_usd,
                          price=market.price_usd, liquidity=market.liquidity_usd, meta=meta)
            started = time.time()
            self.active_snipes[mint] = snipe       # holds the slot while the swap is in flight
            self._last_entry = time.monotonic()
            if snipe.is_simulated:
                result = await paper_swap(self.jupiter, SOL_MINT, mint, lamports, slippage, self.paper_costs,
                                          new_token_account=True)
            else:
                result = await self._live_swap(snipe, "buy", SOL_MINT, mint, lamports, slippage)
            meta["timing"]["broadcast_ms"] = round((time.time() - started) * 1000)
            meta["timing"]["total_ms"] = round((time.time() - created_at) * 1000)
            if result.status == "unknown":
                return False                       # _resolve_pending decides
            if not result.ok:
                await self._buy_failed(snipe, result)
                return False
            await self._finish_buy(snipe, result)
            return True

    async def _live_entry_problem(self, mint: str, amount_sol: float) -> str:
        if not self.jupiter.pubkey:
            return "no wallet key"
        balance = await self.rpc.sol_balance(self.wallet)
        if balance is None:
            return "wallet balance unknown"
        if balance < (amount_sol + 0.02) * LAMPORTS_PER_SOL:      # keep enough SOL to pay for exits
            return f"wallet holds only {balance / LAMPORTS_PER_SOL:.4f} SOL"
        if self.risk_manager is None:
            return "no RiskManager"
        ok, reason = await entries_allowed(MODULE, live=True)
        if not ok:
            return f"live gate: {reason}"
        try:
            ok, reason = await self.risk_manager.validate_trade(mint, amount_sol * self.sol_price, "solana")
        except Exception as exc:
            return f"RiskManager failed: {type(exc).__name__}"
        return "" if ok else f"RiskManager: {reason}"

    async def _buy_failed(self, snipe: Snipe, result: SwapResult) -> None:
        logger.warning("Buy of %s failed: %s", snipe.symbol, result.error)
        self.active_snipes.pop(snipe.mint, None)
        fee_usd = result.fee_lamports / LAMPORTS_PER_SOL * self.sol_price
        self._daily_pnl_usd -= fee_usd
        if self.db_pool and not snipe.is_simulated:
            try:
                await self.db_pool.execute(
                    "UPDATE sniper_trades SET status = 'failed', exit_reason = 'BUY_FAILED', profit_loss = $2, "
                    "exit_timestamp = $3 WHERE trade_id = $1", snipe.trade_id, -fee_usd, utcnow())
            except Exception as exc:
                logger.error("Could not mark %s as failed: %s", snipe.trade_id, exc)

    async def _finish_buy(self, snipe: Snipe, result: SwapResult) -> None:
        tokens = result.out_amount
        if not tokens:            # landed, but the node could not show the transaction
            tokens = int(result.quote["outAmount"])
            snipe.meta["estimated_fill"] = True
        swapped_sol = snipe.cost_sol
        if result.sol_delta_lamports is not None:
            snipe.cost_sol = -result.sol_delta_lamports / LAMPORTS_PER_SOL
        snipe.amount_raw = int(tokens)
        snipe.sol_price_at_entry = self.sol_price
        snipe.entry_price = snipe.price = snipe.meta["high"] = swapped_sol * self.sol_price / snipe.amount
        snipe.meta["entry_fees_sol"] = snipe.cost_sol - swapped_sol
        snipe.entry_tx, snipe.opened_at = result.signature, utcnow()
        self.stats["bought"] += 1
        await self._save(snipe)
        logger.info("%sBought %s: %.4f SOL -> %.4f tokens at $%.8g", "[DRY_RUN] " if snipe.is_simulated else "",
                    snipe.symbol, snipe.cost_sol, snipe.amount, snipe.entry_price)

    # ---- monitoring and exits ------------------------------------------

    async def _monitor(self) -> None:
        quote = await self.prices.get_price(SOL_MINT)
        if quote and quote[0] > 0:
            self.sol_price = quote[0]
        pairs = await dexscreener_pairs(await self.prices.session(), list(self.active_snipes))
        wanted = self._close_requests()
        for mint, snipe in list(self.active_snipes.items()):
            try:
                await self._check_snipe(mint, snipe, pairs.get(mint), wanted)
            except Exception:      # one broken position must not keep the others from being sold
                logger.exception("Check of %s failed", snipe.symbol)
        self.last_monitor_at = time.monotonic()

    async def _check_snipe(self, mint: str, snipe: Snipe, pair: Optional[Dict], wanted: Set[str]) -> None:
        lock = self._locks.get(mint)
        if lock and lock.locked():
            return
        if snipe.meta.get("pending"):
            self._spawn(self._resolve_pending(mint))
            return
        if snipe.trade_id in wanted and (snipe.is_simulated or not self._exit_blocked()):
            (FLAG_DIR / f".close_sniper_{snipe.trade_id}").unlink(missing_ok=True)
            self._spawn(self._sell(mint, "MANUAL_CLOSE"))
            return
        price, may_act = None, time.monotonic() >= snipe.not_before
        if pair:
            market = Market.from_pair(pair)
            price = snipe.price = market.price_usd
            snipe.liquidity = market.liquidity_usd or None
            snipe.meta["high"] = max(snipe.meta.get("high", 0.0), price)
        elif may_act:
            snipe.not_before = time.monotonic() + 30
            price = await self._sell_value(snipe)      # ask Jupiter, but not every round
        if price and self.sol_price > 0:
            # Read by capital_guard: net USD if the position were sold at this price.
            snipe.meta.update(marked_at=round(time.time()),
                              unrealized_usd=round(price * snipe.amount - snipe.cost_usd, 4))
        retry = self.safety.exits.get(mint)
        if retry:
            if time.monotonic() >= retry.next_at:
                self._spawn(self._sell(mint, retry.reason))
            return
        signal = exit_signal(snipe, self.cfg, price)
        if signal and (signal[0] == "TIME_STOP" or may_act):
            self._spawn(self._execute(mint, *signal))
        elif time.time() - snipe.meta.get("saved_at", 0.0) > 60:
            await self._save(snipe)

    @staticmethod
    def _close_requests() -> Set[str]:
        """The dashboard asks for a close with one flag file per position."""
        prefix = ".close_sniper_"
        return {f.name[len(prefix):] for f in FLAG_DIR.glob(prefix + "*")}

    async def _sell_value(self, snipe: Snipe) -> Optional[float]:
        """USD per token we would really get for the whole position."""
        quote = await self.jupiter.get_quote(snipe.mint, SOL_MINT, snipe.amount_raw, 1000, max_retries=0)
        if not quote:
            return None
        return int(quote["outAmount"]) / LAMPORTS_PER_SOL * self.sol_price / snipe.amount

    async def _execute(self, mint: str, reason: str, fraction: float) -> None:
        snipe = self.active_snipes.get(mint)
        if not snipe:
            return
        if reason != "TIME_STOP":
            # Displayed prices spike and lag; act only on what a sale would bring.
            value = await self._sell_value(snipe)
            if value is not None:
                if snipe.meta.get("high", 0.0) > 2 * value:
                    snipe.meta["high"] = max(value, snipe.entry_price)
                signal = exit_signal(snipe, self.cfg, value)
                if not signal:
                    snipe.not_before = time.monotonic() + 15
                    logger.info("%s of %s not confirmed by a quote (%+.1f%%)", reason, snipe.symbol,
                                (value / snipe.entry_price - 1) * 100)
                    return
                reason, fraction = signal
        logger.info("Exit signal %s for %s", reason, snipe.symbol)
        if not await self._sell(mint, reason, fraction) and fraction < 1:
            snipe.not_before = time.monotonic() + 30

    async def _sell(self, mint: str, reason: str, fraction: float = 1.0) -> bool:
        """Sell `fraction` of what is held. True only when the sale is booked."""
        async with self._locks.setdefault(mint, asyncio.Lock()):
            snipe = self.active_snipes.get(mint)
            if snipe is None or snipe.meta.get("pending"):
                return False
            if not snipe.is_simulated and self._exit_blocked():
                self._warn(f"held:{mint}", "REAL position %s must exit (%s) but live orders are blocked by %s; "
                           "it stays open", snipe.symbol, reason, "DRY_RUN" if self.dry_run else "the kill switch",
                           every_s=300)
                return False
            full = fraction >= 1.0
            retry = self.safety.exits.get(mint)
            slippage = self.safety.slippage_bps(
                "pumpfun", is_close=True, failures=retry.failures if retry else 0,
                emergency=reason in ("LIQUIDITY_PULLED", "MANUAL_CLOSE"))
            raw = snipe.amount_raw if full else max(1, int(snipe.amount_raw * fraction))
            if snipe.is_simulated:
                result = await paper_swap(self.jupiter, mint, SOL_MINT, raw, slippage, self.paper_costs, urgent=True)
            else:
                balance = await self._sellable_balance(snipe, reason, full)
                if balance is None:
                    return False
                # Anything we did not buy stays; a rounding remainder of our own does not.
                raw = balance if full and balance <= snipe.amount_raw * 1.001 else min(raw, balance)
                result = await self._live_swap(snipe, "sell", mint, SOL_MINT, raw, slippage, reason, fraction)
            return await self._after_sell(snipe, reason, raw, full, result)

    async def _sellable_balance(self, snipe: Snipe, reason: str, full: bool) -> Optional[int]:
        found = await self.rpc.token_balance(self.wallet, snipe.mint) if self.wallet else None
        if found is None:
            if full:
                self.safety.exit_failed(snipe.mint, snipe.symbol, reason, "wallet balance unknown")
            return None
        if found[0] > 0:
            return found[0]
        state = self.safety.exit_failed(snipe.mint, snipe.symbol, reason, "no tokens in the wallet")
        state.zero_balance_reads += 1
        if state.zero_balance_reads >= 3:
            await self._book_sale(snipe, "CLOSED_EXTERNALLY", snipe.amount_raw, True, 0, 0, excluded=EXTERNAL)
        return None

    async def _live_swap(self, snipe: Snipe, side: str, input_mint: str, output_mint: str, raw: int, slippage: int,
                         reason: str = "", fraction: float = 1.0) -> SwapResult:
        """One real swap whose signature is stored before it is sent."""
        async def remember(signature: str) -> None:
            snipe.meta["pending"] = {"side": side, "signature": signature, "raw": raw, "at": time.time(),
                                     "reason": reason, "fraction": fraction}
            if not await self._save(snipe) and side == "buy":
                raise RuntimeError("position could not be stored")
        blocked = self._exit_blocked if side == "sell" else lambda: self._exit_blocked() or is_module_paused(MODULE)
        try:
            result = await self.jupiter.swap(input_mint, output_mint, raw, slippage, blocked=blocked,
                                             on_signed=remember, urgent=side == "sell")
        except RuntimeError as exc:
            snipe.meta.pop("pending", None)
            return SwapResult("failed", error=str(exc))
        if result.status != "unknown":
            snipe.meta.pop("pending", None)
        else:
            logger.error("%s of %s has no definite status; it is checked again until it does", side, snipe.symbol)
        return result

    async def _after_sell(self, snipe: Snipe, reason: str, raw: int, full: bool, result: SwapResult) -> bool:
        if result.ok:
            net = result.sol_delta_lamports
            if net is None:
                net = int(result.quote["outAmount"]) - BASE_FEE_LAMPORTS
                snipe.meta["estimated_fill"] = True
            self.safety.exit_done(snipe.mint)
            if not full:
                snipe.meta.update(partial_taken=True, high=snipe.price)
            await self._book_sale(snipe, reason, raw, full, net, result.fee_lamports, result.signature)
            return True
        if result.status == "unknown":
            return False
        if result.status != "blocked":
            snipe.cost_sol += result.fee_lamports / LAMPORTS_PER_SOL       # a failed tx still costs its fee
        await self._save(snipe)
        if result.status == "blocked" or not full:
            return False
        state = self.safety.exit_failed(snipe.mint, snipe.symbol, reason, result.error)
        if result.error != "no_route":
            state.no_route, state.first_no_route_at = 0, None
            return False
        state.no_route += 1
        state.first_no_route_at = state.first_no_route_at or time.monotonic()
        if (snipe.is_simulated and state.no_route >= WRITE_OFF_ATTEMPTS
                and time.monotonic() - state.first_no_route_at >= WRITE_OFF_AFTER_S):
            logger.error("%s cannot be sold: written off", snipe.symbol)
            await self._book_sale(snipe, "UNSELLABLE_WRITE_OFF", raw, True, 0, 0)
            return True
        return False

    async def _book_sale(self, snipe: Snipe, reason: str, raw: int, full: bool, net_lamports: int, fee_lamports: int,
                         signature: Optional[str] = None, excluded: Optional[str] = None) -> None:
        share = 1.0 if full else min(1.0, raw / snipe.amount_raw)
        cost_sol, tokens = snipe.cost_sol * share, raw / 10 ** snipe.decimals
        cost_usd = cost_sol * snipe.sol_price_at_entry
        sol_price = self.sol_price or snipe.sol_price_at_entry
        proceeds_sol = net_lamports / LAMPORTS_PER_SOL
        proceeds_usd = proceeds_sol * sol_price
        pnl_usd = 0.0 if excluded else proceeds_usd - cost_usd
        pnl_pct = pnl_usd / cost_usd * 100 if cost_usd > 0 else 0.0
        exit_price = (proceeds_sol + fee_lamports / LAMPORTS_PER_SOL) * sol_price / tokens if tokens else 0.0
        realized = snipe.meta["realized_usd"] = snipe.meta.get("realized_usd", 0.0) + pnl_usd
        meta = {"pnl_sol": 0.0 if excluded else proceeds_sol - cost_sol, "exit_fee_sol": fee_lamports / LAMPORTS_PER_SOL,
                "accounting": "sol_flows"}
        if excluded:
            meta.update(excluded=True, exclusion_reason=excluded)
        snipe.amount_raw -= min(raw, snipe.amount_raw)
        snipe.cost_sol -= cost_sol
        if full:
            meta["position_pnl_usd"] = realized
            self.active_snipes.pop(snipe.mint, None)
            self.safety.exits.pop(snipe.mint, None)
        self._roll_day()
        self._daily_pnl_usd += pnl_usd
        self.stats["sold" if full else "partial_takes_fired"] += 1
        await self._store_sale(snipe, full, {
            "exit_price": exit_price, "amount": tokens, "entry_usd": cost_usd, "exit_usd": proceeds_usd,
            "pnl_usd": pnl_usd, "pnl_pct": pnl_pct, "sol_price": sol_price, "cost_sol": cost_sol,
            "reason": reason, "tx": signature, "meta": meta})
        logger.info("%s%s %s (%s): $%+.3f (%+.1f%%), today $%+.2f", "[DRY_RUN] " if snipe.is_simulated else "",
                    "Closed" if full else f"Sold {share:.0%} of", snipe.symbol, reason, pnl_usd, pnl_pct,
                    self._daily_pnl_usd)

    async def _resolve_pending(self, mint: str) -> None:
        """Find out what a swap with an unknown fate did. Nothing else touches the mint meanwhile."""
        async with self._locks.setdefault(mint, asyncio.Lock()):
            snipe = self.active_snipes.get(mint)
            pending = snipe.meta.get("pending") if snipe else None
            if not pending or not self.wallet:
                return
            status = await self.rpc.signature_status(pending["signature"])
            if status is None or (status == "pending" and time.time() - pending["at"] < PENDING_EXPIRY_S):
                return
            outcome = None
            if status in ("confirmed", "failed"):
                outcome = await self.rpc.transaction_outcome(pending["signature"], self.wallet, attempts=2)
                if outcome is None and status == "confirmed":
                    self._warn(f"pending:{mint}", "Transaction %s landed but cannot be read yet", pending["signature"])
                    return
            if pending["side"] == "buy" and status == "confirmed" and self.sol_price <= 0:
                return   # an entry price of 0 would switch off every price-based exit
            snipe.meta.pop("pending")
            fee = outcome.fee_lamports if outcome else 0
            landed = status == "confirmed"
            logger.info("Pending %s of %s resolved: %s", pending["side"], snipe.symbol, status)
            result = SwapResult("confirmed" if landed else "failed", pending["signature"], fee_lamports=fee,
                                sol_delta_lamports=outcome.sol_delta_lamports if landed else None,
                                error="" if landed else "did not land")
            if pending["side"] == "sell":
                await self._after_sell(snipe, pending["reason"], pending["raw"], pending["fraction"] >= 1.0, result)
                return
            result.out_amount = outcome.token_deltas.get(mint, 0) if landed else 0
            if result.out_amount > 0:
                await self._finish_buy(snipe, result)
            else:
                await self._buy_failed(snipe, result)

    # ---- persistence ---------------------------------------------------

    async def _save(self, snipe: Snipe) -> bool:
        """Insert or refresh the open row."""
        if not self.db_pool:
            return False
        meta = snipe.meta
        meta.update(amount_raw=snipe.amount_raw, decimals=snipe.decimals, saved_at=time.time())
        try:
            await self.db_pool.execute("""
                INSERT INTO sniper_trades
                  (trade_id, token_address, chain, side, entry_price, amount, entry_usd, native_token,
                   native_price_at_entry, trade_amount_native, safety_score, liquidity_usd, status, is_simulated,
                   entry_timestamp, entry_tx_hash, metadata)
                VALUES ($1,$2,'solana','buy',$3,$4,$5,'SOL',$6,$7,$8,$9,'open',$10,$11,$12,$13::jsonb)
                ON CONFLICT (trade_id) DO UPDATE SET
                  entry_price=EXCLUDED.entry_price, amount=EXCLUDED.amount, entry_usd=EXCLUDED.entry_usd,
                  native_price_at_entry=EXCLUDED.native_price_at_entry,
                  trade_amount_native=EXCLUDED.trade_amount_native, entry_timestamp=EXCLUDED.entry_timestamp,
                  entry_tx_hash=EXCLUDED.entry_tx_hash, metadata=EXCLUDED.metadata
                WHERE sniper_trades.status = 'open'""",
                snipe.trade_id, snipe.mint, snipe.entry_price, snipe.amount, snipe.cost_usd, snipe.sol_price_at_entry,
                snipe.cost_sol, meta.get("safety_score"), meta.get("liquidity_at_entry"), snipe.is_simulated,
                snipe.opened_at, snipe.entry_tx, json.dumps(meta))
            return True
        except Exception as exc:
            logger.error("Could not store position %s: %s", snipe.symbol, exc)
            return False

    async def _store_sale(self, snipe: Snipe, full: bool, sale: Dict) -> None:
        """A full exit closes the row; a partial one adds a closed row and shrinks the open one."""
        if not self.db_pool:
            return
        now = utcnow()
        for delay in STORE_RETRY_S if full else STORE_RETRY_S[:3]:
            try:
                async with self.db_pool.acquire() as conn, conn.transaction():
                    if full:
                        await conn.execute("""
                            UPDATE sniper_trades SET status='closed', exit_price=$2, exit_usd=$3, profit_loss=$4,
                              profit_loss_pct=$5, native_price_at_exit=$6, exit_reason=$7, exit_timestamp=$8,
                              exit_tx_hash=$9, amount=$10, entry_usd=$11, trade_amount_native=$12, metadata=$13::jsonb
                            WHERE trade_id=$1""",
                            snipe.trade_id, sale["exit_price"], sale["exit_usd"], sale["pnl_usd"], sale["pnl_pct"],
                            sale["sol_price"], sale["reason"], now, sale["tx"], sale["amount"], sale["entry_usd"],
                            sale["cost_sol"], json.dumps({**snipe.meta, **sale["meta"]}))
                    else:
                        await conn.execute("""
                            INSERT INTO sniper_trades
                              (trade_id, token_address, chain, side, entry_price, exit_price, amount, entry_usd,
                               exit_usd, profit_loss, profit_loss_pct, native_token, native_price_at_entry,
                               native_price_at_exit, trade_amount_native, status, exit_reason, is_simulated,
                               entry_timestamp, exit_timestamp, entry_tx_hash, exit_tx_hash, metadata)
                            VALUES ($1,$2,'solana','sell',$3,$4,$5,$6,$7,$8,$9,'SOL',$10,$11,$12,'closed',$13,$14,
                                    $15,$16,$17,$18,$19::jsonb)""",
                            f"snipe_pt_{uuid.uuid4().hex[:12]}", snipe.mint, snipe.entry_price, sale["exit_price"],
                            sale["amount"], sale["entry_usd"], sale["exit_usd"], sale["pnl_usd"], sale["pnl_pct"],
                            snipe.sol_price_at_entry, sale["sol_price"], sale["cost_sol"], sale["reason"],
                            snipe.is_simulated, snipe.opened_at, now, snipe.entry_tx, sale["tx"],
                            json.dumps({**sale["meta"], "partial_of": snipe.trade_id}))
                        snipe.meta["amount_raw"] = snipe.amount_raw
                        await conn.execute("""
                            UPDATE sniper_trades SET amount=$2, entry_usd=$3, trade_amount_native=$4,
                              metadata=$5::jsonb WHERE trade_id=$1""",
                            snipe.trade_id, snipe.amount, snipe.cost_usd, snipe.cost_sol, json.dumps(snipe.meta))
                return
            except Exception as exc:
                logger.error("Could not store the sale of %s: %s", snipe.symbol, exc)
                if not self.is_running:
                    break
                await asyncio.sleep(delay)
        logger.critical("SALE NOT STORED: %s %s", snipe.trade_id, json.dumps(sale))

    async def _restore(self) -> None:
        """Reload open rows. Entries stay blocked until this has worked once."""
        if not self.db_pool:
            self._unrestored = False
            return
        try:
            rows = await self.db_pool.fetch("SELECT * FROM sniper_trades WHERE status = 'open'")
        except Exception as exc:
            logger.error("Open positions could not be read: %s", exc)
            return
        waiting = False
        for row in rows:
            mint = row["token_address"]
            if mint in self.active_snipes:
                continue
            meta = row["metadata"] or {}
            meta = json.loads(meta) if isinstance(meta, str) else dict(meta)
            if "amount_raw" not in meta or row["chain"] != "solana":
                if row["is_simulated"]:
                    await self._void(row["trade_id"])
                    continue
                if row["chain"] != "solana":
                    self._warn(f"evm:{mint}", "REAL %s position %s cannot be managed here, sell it by hand",
                               row["chain"], mint, every_s=3600)
                    continue
                if not self.wallet:
                    self._warn(f"restore:{mint}", "REAL position %s cannot be managed without the wallet key", mint)
                    continue
                found = await self.rpc.token_balance(self.wallet, mint)
                if found is None:
                    self._warn(f"restore:{mint}", "REAL position %s waits: wallet balance unknown", mint)
                    waiting = True
                    continue
                if not found[0]:
                    await self._void(row["trade_id"], EXTERNAL)
                    continue
                meta.update(amount_raw=found[0], decimals=found[1])
            if not meta["amount_raw"] and not meta.get("pending"):
                await self._void(row["trade_id"])         # a buy that was never sent
                continue
            self.active_snipes[mint] = Snipe(
                row["trade_id"], mint, meta.get("symbol") or mint[:8], float(row["trade_amount_native"] or 0),
                row["is_simulated"], int(meta["amount_raw"]), int(meta["decimals"]), float(row["entry_price"] or 0),
                float(row["native_price_at_entry"] or 0), row["entry_timestamp"], row["entry_tx_hash"],
                float(row["entry_price"] or 0), meta=meta)
            logger.info("Restored %s position %s", "paper" if row["is_simulated"] else "REAL", mint)
        self._unrestored = waiting

    async def _void(self, trade_id: str, why: str = "no quote-based fill") -> None:
        """Close a row that never was a priced position, without counting it."""
        await self.db_pool.execute("""
            UPDATE sniper_trades SET status='closed', exit_reason='VOIDED', exit_timestamp=$2, profit_loss=0,
              profit_loss_pct=0, metadata=COALESCE(metadata, '{}'::jsonb) || $3::jsonb
            WHERE trade_id=$1 AND status='open'""",
            trade_id, utcnow(), json.dumps({"excluded": True, "exclusion_reason": why}))

    async def _load_daily_pnl(self) -> None:
        if not self.db_pool:
            return
        try:
            self._daily_pnl_usd = float(await self.db_pool.fetchval("""
                SELECT COALESCE(SUM(profit_loss), 0) FROM sniper_trades
                WHERE status = 'closed' AND is_simulated = $1 AND exit_timestamp >= $2
                  AND NOT COALESCE((metadata->>'excluded')::boolean, false)""",
                self.dry_run, datetime.combine(self._day, datetime.min.time())))
        except Exception as exc:
            logger.error("Today's PnL could not be read: %s", exc)

    # ---- reporting -----------------------------------------------------

    async def _wallet_balance_usd(self) -> Optional[float]:
        lamports = await self.rpc.sol_balance(self.wallet) if self.wallet else None
        return None if lamports is None or self.sol_price <= 0 else lamports / LAMPORTS_PER_SOL * self.sol_price

    def runtime_stats(self) -> Dict:
        open_usd: List[float] = [s.cost_usd for s in self.active_snipes.values()]
        average = sum(open_usd) / len(open_usd) if open_usd else self.cfg["trade_amount"] * self.sol_price
        cap, gas = self.cfg["max_active_positions"], self.cfg["gas_buffer_usd"]
        listener = {**self.listener.stats, "listener_status": self.listener.status}
        return {
            **self.stats,
            "tokens_analyzed": self.stats["evaluated"], "tokens_rejected": sum(self.rejections.values()),
            "pools_detected": listener["pools_detected"], "pools_evaluated": self.stats["evaluated"],
            "pools_passed": self.stats["passed"], "pools_rejected": sum(self.rejections.values()),
            "rejections": dict(self.rejections), "safety_check_errors": self.rejections["safety_unavailable"],
            "watchlist": len(self.watchlist), "entries_blocked_by": self._entry_block(),
            "listener_status": self.listener.status, "solana_listener": listener,
            "active_positions": len(self.active_snipes), "active_positions_effective": len(self.active_snipes),
            "max_active_positions": cap, "daily_pnl_usd": round(self._daily_pnl_usd, 4),
            "open_notional_usd": round(sum(open_usd), 2), "avg_entry_usd": round(average, 4),
            "gas_buffer_usd_per_slot": gas,
            "recommended_funding_usd": round(sum(open_usd) + max(0, cap - len(open_usd)) * average + cap * gas, 2),
            "wallet_address": self.wallet, "solana_wallet_address": self.wallet,
            "mode": "DRY_RUN" if self.dry_run else "LIVE",
        }

    async def _persist_runtime_stats(self) -> None:
        if not self.db_pool:
            return
        try:
            await self.db_pool.execute("""
                INSERT INTO sniper_runtime_stats (id, updated_at, stats) VALUES (1, NOW(), $1::jsonb)
                ON CONFLICT (id) DO UPDATE SET updated_at = NOW(), stats = EXCLUDED.stats""",
                json.dumps(self.runtime_stats()))
        except Exception as exc:
            logger.warning("Runtime stats not stored: %s", type(exc).__name__)
