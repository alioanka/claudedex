"""Solana spot trading engine: Jupiter momentum and pump.fun strategies.

Accounting: a position's cost and proceeds are the SOL that left and entered
the wallet (paper: a Jupiter quote for the exact size plus network costs), so
every PnL already contains pool fees, price impact, priority fees and rent.
Market prices decide only WHEN to exit; they never decide what is booked.
"""
import asyncio
import json
import logging
import math
import os
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

from config.rpc_provider import RPCProvider
from core.dry_run import is_global_kill_switch, is_module_paused
from core.live_gate import entries_allowed
from core.pnl_tracker import PnLTracker, TradeRecord
from modules.solana_strategies.jupiter_helper import JupiterHelper, SwapResult, load_keypair
from modules.solana_strategies.paper import PaperCosts, paper_swap, round_trip
from modules.solana_strategies.rugcheck import fetch_report
from modules.solana_strategies.solana_rpc import (
    BASE_FEE_LAMPORTS, LAMPORTS_PER_SOL, SOL_MINT, SolanaRPC, redact_url)
from modules.solana_trading.config.solana_config_manager import SolanaConfigManager
from modules.solana_trading.core.exits import ExitSignal, exit_signal, mark_partial_done
from modules.solana_trading.core.market_data import PriceClient, PumpFunMonitor
from modules.solana_trading.core.models import Position, RiskMetrics, Strategy, as_utc, json_safe, utcnow
from modules.solana_trading.core.price_validator import PriceValidator
from modules.solana_trading.core.safety_engine import SafetyConfig, SafetyEngine
from modules.solana_trading.core.scam_blacklist import initialize_blacklist
from modules.solana_trading.core.solana_alerts import SolanaTelegramAlerts, SolanaTradeAlert

logger = logging.getLogger("SolanaTradingEngine")
trade_logger = logging.getLogger("SolanaTrading.Trades")

MODULE = "solana"
MAX_ENTRY_DEVIATION = 0.15       # fill price vs. the price that triggered the entry
WRITE_OFF_ATTEMPTS = 5           # paper only: exits Jupiter refused to route
WRITE_OFF_AFTER_S = 600.0
PENDING_EXPIRY_S = 300.0         # a blockhash lives ~90s; after this a tx cannot land
RESTORE_RETRY_S = 60.0
STORE_RETRY_S = (1, 2, 4, 8, 15, 30, 60, 60, 60)   # rides out a database restart


class SolanaTradingEngine:
    SCAN_INTERVAL_S = 15.0
    CONFIG_RELOAD_S = 60.0
    MOMENTUM_WINDOW_S = 900.0
    TOKEN_COOLDOWN = timedelta(minutes=10)

    def __init__(self, rpc_url: Optional[str], strategies: List[str], max_positions: int = 3,
                 mode: str = "production", config_manager=None, db_pool=None):
        self.config = config_manager or SolanaConfigManager()
        self.db_pool = db_pool
        self.mode = mode
        self.dry_run = os.getenv("DRY_RUN", "true").strip().lower() in ("true", "1", "yes")
        self.max_positions = max_positions
        self.strategies: List[Strategy] = []
        self._set_strategies(strategies)
        self.is_running = False
        self.risk_manager = None

        urls = [rpc_url] if rpc_url else []
        urls += [u for u in (RPCProvider.get_rpcs_sync("SOLANA_RPC", max_count=5) or []) if u not in urls]
        self.rpc = SolanaRPC(urls)
        self.jupiter: Optional[JupiterHelper] = None
        self.prices = PriceClient()
        self.price_validator = PriceValidator()
        self.pumpfun = PumpFunMonitor(self.prices)
        self.safety = SafetyEngine()
        self.scam_blacklist = None
        self.telegram_alerts: Optional[SolanaTelegramAlerts] = None
        self.wallet_pubkey: Optional[str] = None

        self.active_positions: Dict[str, Position] = {}
        self.token_cooldowns: Dict[str, datetime] = {}
        self.risk_metrics = RiskMetrics()
        self.sol_price_usd = 0.0     # 0 = unknown: no entries until a price is known
        self.total_trades = self.winning_trades = self.losing_trades = 0
        self.total_pnl_sol = self.total_fees = 0.0
        self._apply_config()
        self.pnl_tracker = PnLTracker(initial_capital=float(self._cfg("capital", 10.0)), currency="SOL")

        self._locks: Dict[str, asyncio.Lock] = {}
        self._tasks: Set[asyncio.Task] = set()
        self._price_history: Dict[str, Deque[Tuple[float, float]]] = {}
        self._partial_retry_at: Dict[str, float] = {}
        self._warned: Dict[str, float] = {}
        self._unrestored = False
        self._last_restore = 0.0
        self._last_pumpfun_entry = 0.0
        self._wallet_sol: Tuple[float, Optional[float]] = (0.0, None)   # (read at, SOL)
        self._rpc_ok: Tuple[float, bool] = (0.0, False)
        self.last_monitor_at = 0.0
        logger.info("Solana engine: %s, strategies=%s, %d RPC endpoint(s)",
                    "DRY_RUN" if self.dry_run else "LIVE",
                    ",".join(s.value for s in self.strategies) or "none", len(self.rpc.urls))

    # ---- configuration -------------------------------------------------

    def _cfg(self, key: str, default: Any = None) -> Any:
        if key in ("jupiter_stop_loss", "jupiter_take_profit"):   # fall back to the global limits
            return getattr(self.config, f"{key}_pct")
        value = self.config.get(key, default)
        return default if value is None else value

    def _set_strategies(self, names: List[str]) -> None:
        known = {s.value: s for s in Strategy}
        names = [n.strip().lower() for n in names if n.strip()]
        for name in names:
            if name not in known:
                logger.warning("Strategy %r is not available and is ignored", name)
        self.strategies = [known[n] for n in names if n in known]

    def _apply_config(self) -> None:
        cfg = self._cfg
        capital = float(cfg("capital", 10.0))
        drawdown_limit = capital * float(cfg("solana_max_drawdown_pct", 15.0)) / 100
        limits = [x for x in (abs(float(cfg("daily_loss_limit", 5.0))), drawdown_limit) if x > 0]
        self.risk_metrics.daily_loss_limit_sol = min(limits) if limits else 0.0
        self.risk_metrics.max_consecutive_losses = max(1, int(cfg("solana_max_consecutive_losses", 8)))
        self.safety.config = SafetyConfig(
            default_slippage_bps=max(1, int(cfg("jupiter_slippage", 50))),
            pumpfun_slippage_bps=int(cfg("pumpfun_slippage", 800)))
        self.price_validator.configure(
            soft_jump_ratio=cfg("solana_price_soft_jump_ratio", 2.0),
            hard_jump_ratio=cfg("solana_price_hard_jump_ratio", 5.0),
            jump_confirmations=cfg("solana_price_jump_confirmations", 2),
            hard_jump_confirmations=cfg("solana_price_hard_jump_confirmations", 3),
            lastgood_ttl_s=cfg("solana_price_lastgood_ttl_s", 600),
            pending_window_s=cfg("solana_price_pending_window_s", 120),
            quorum_required=str(cfg("solana_price_quorum_required", True)).lower() in ("true", "1", "yes"))
        self.pumpfun.min_liquidity_usd = float(cfg("pumpfun_min_liquidity_usd", 1000.0))
        self.pumpfun.min_volume_24h = float(cfg("pumpfun_min_volume_24h", 5000.0))
        if self.jupiter:
            self.jupiter.max_priority_fee_lamports = max(0, int(cfg("priority_fee", 1_000_000)))
            self.jupiter.jito_tip_lamports = (
                int(cfg("solana_jito_tip_lamports", 50_000)) if cfg("solana_jito_bundle_enabled", False) else 0)

    async def _reload_config(self) -> None:
        if not self.db_pool:
            return
        await self.config.reload()
        self._set_strategies(self.config.get_enabled_strategies())
        self.max_positions = int(self.config.max_positions)
        self._apply_config()

    @property
    def paper_costs(self) -> PaperCosts:
        return PaperCosts(
            priority_fee_lamports=int(self._cfg("solana_paper_priority_fee_lamports", 200_000)),
            failed_tx_rate=float(self._cfg("solana_paper_failed_tx_rate", 0.15)),
            latency_s=float(self._cfg("solana_paper_latency_s", 2.0)))

    def set_risk_manager(self, risk_manager) -> None:
        self.risk_manager = risk_manager
        if hasattr(risk_manager, "set_balance_provider"):
            risk_manager.set_balance_provider(self._wallet_balance_usd)

    # ---- lifecycle -----------------------------------------------------

    async def initialize(self) -> None:
        key = await self._private_key()
        if key:
            try:
                self.wallet_pubkey = str(load_keypair(key).pubkey())
            except (ValueError, TypeError) as exc:
                logger.error("SOLANA_MODULE_PRIVATE_KEY is unusable: %s", type(exc).__name__)
                key = None
        if not self.dry_run and not key:
            logger.error("LIVE mode without a usable SOLANA_MODULE_PRIVATE_KEY: nothing can be traded")
        # In DRY_RUN the helper never receives the key, so it cannot sign.
        self.jupiter = JupiterHelper(private_key=None if self.dry_run else key, rpc=self.rpc)
        self._apply_config()
        await self._update_sol_price()
        await self._load_stats()
        await self._restore_positions()
        self.scam_blacklist = await initialize_blacklist(self.db_pool)
        await self._init_alerts()

    async def _private_key(self) -> Optional[str]:
        """The secrets manager decrypts; a value that is still encrypted is unusable."""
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

    async def _init_alerts(self) -> None:
        try:
            from security.secrets_manager import secrets
            self.telegram_alerts = SolanaTelegramAlerts(
                bot_token=await secrets.get_async("TELEGRAM_BOT_TOKEN", log_access=False),
                chat_id=await secrets.get_async("TELEGRAM_CHAT_ID", log_access=False))
        except Exception as exc:
            logger.warning("Telegram alerts unavailable: %s", type(exc).__name__)

    async def run(self) -> None:
        """Monitoring has its own loop: a slow scan must never delay an exit."""
        self.is_running = True
        try:
            await asyncio.gather(
                self._loop(self._monitor_positions,
                           lambda: max(2.0, float(self._cfg("solana_monitor_interval_s", 5.0)))),
                self._loop(self._scan, lambda: self.SCAN_INTERVAL_S),
                self._loop(self._housekeeping, lambda: self.CONFIG_RELOAD_S))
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

    async def _housekeeping(self) -> None:
        if utcnow().date() != as_utc(self.risk_metrics.last_reset).date():
            logger.info("New day: yesterday's PnL %.4f SOL", self.risk_metrics.daily_pnl_sol)
            self.risk_metrics.reset_day()
        self.risk_metrics.check_and_reset_loss_block()
        now = utcnow()
        self.token_cooldowns = {m: t for m, t in self.token_cooldowns.items() if t > now}
        self._locks = {m: lock for m, lock in self._locks.items() if lock.locked() or m in self.active_positions}
        await self._reload_config()

    async def shutdown(self) -> None:
        """Positions stay open across restarts; they are restored from the database."""
        self.is_running = False
        if self._tasks:
            await asyncio.wait(list(self._tasks), timeout=6)
        for position in self.active_positions.values():
            if position.amount_raw > 0 or position.metadata.get("pending"):
                await self._save_position(position)
        for resource in (self.jupiter, self.rpc, self.prices, self.scam_blacklist):
            if resource:
                await resource.close()
        logger.info("Solana engine stopped, %d position(s) kept open", len(self.active_positions))

    # ---- gates ---------------------------------------------------------

    def _warn(self, key: str, message: str, *args, every_s: float = 900.0) -> None:
        now = time.monotonic()
        if now - self._warned.get(key, -math.inf) >= every_s:
            self._warned[key] = now
            logger.warning(message, *args)

    def _exit_blocked(self) -> bool:
        """Real sells stop for DRY_RUN and the kill switch, not for a pause."""
        return self.dry_run or is_global_kill_switch()

    def _entry_block(self) -> Optional[str]:
        if is_global_kill_switch():
            return "kill switch"
        if is_module_paused(MODULE):
            return "module paused"
        if self._unrestored:      # a buy could overwrite the row of a position we do not know
            return "open positions could not be restored"
        if not self.risk_metrics.can_trade:
            return "risk limits (daily PnL %.3f SOL, %d losses in a row)" % (
                self.risk_metrics.daily_pnl_sol, self.risk_metrics.consecutive_losses)
        if self.safety.breaker_remaining_s():
            return "too many failed exits"
        if self.sol_price_usd <= 0:
            return "SOL price unknown"
        return None

    def _live_strategy_enabled(self, strategy: Strategy) -> bool:
        return bool(self._cfg(f"{strategy.value}_live_enabled", False))

    # ---- prices --------------------------------------------------------

    async def _update_sol_price(self) -> None:
        price = await self._validated_price(SOL_MINT)
        if price:
            self.sol_price_usd = price

    async def _validated_price(self, mint: str) -> Optional[float]:
        """Current price, or the last good one while a suspicious jump is unconfirmed."""
        quote = await self.prices.get_price(mint)
        if not quote:
            return None
        price, source = quote
        validated, accepted = self.price_validator.validate(mint, price, source)
        if accepted:
            return validated
        self.prices.forget(mint)
        second = await self._second_opinion(mint, source)
        if second:
            confirmed, accepted = self.price_validator.validate(mint, *second)
            if accepted:
                return confirmed
        return validated

    async def _second_opinion(self, mint: str, source: str) -> Optional[Tuple[float, str]]:
        """What we could really sell for if we hold it, else another price provider."""
        position = self.active_positions.get(mint)
        if position and position.amount_raw > 0 and self.jupiter and self.sol_price_usd > 0:
            quote = await self.jupiter.get_quote(mint, SOL_MINT, position.amount_raw, 500, max_retries=0)
            if quote:
                sol = int(quote["outAmount"]) / LAMPORTS_PER_SOL
                return sol * self.sol_price_usd / position.amount, "jupiter_quote"
        return await self.prices.alternative(mint, exclude=source)

    # ---- monitoring and exits ------------------------------------------

    async def _monitor_positions(self) -> None:
        if self._unrestored and time.monotonic() - self._last_restore > RESTORE_RETRY_S:
            await self._restore_positions()
        await self.prices.refresh([SOL_MINT, *self.active_positions])
        await self._update_sol_price()
        for mint, position in list(self.active_positions.items()):
            try:
                await self._check_position(mint, position)
            except Exception:      # one broken position must not keep the others from being sold
                logger.exception("Check of %s failed", position.token_symbol)
        self.last_monitor_at = time.monotonic()

    async def _check_position(self, mint: str, position: Position) -> None:
        lock = self._locks.get(mint)
        if lock and lock.locked():
            return
        if position.metadata.get("pending"):
            self._spawn(self._resolve_pending(mint))
            return
        price = await self._validated_price(mint)
        if price:
            position.current_price = price
            position.unrealized_pnl_pct = (price / position.entry_price - 1) * 100 if position.entry_price else 0.0
            position.metadata["price_at"] = time.time()
            # Read by capital_guard: net USD if the position were sold at this price.
            position.metadata.update(marked_at=round(time.time()), unrealized_usd=round(
                position.amount * price - (position.value_sol + position.fees_paid) * self.sol_price_usd, 4))
        elif time.time() - position.metadata.get("price_at", position.opened_at.timestamp()) > 900:
            self._warn(f"noprice:{mint}", "No price for %s for 15 minutes: only time exits apply",
                       position.token_symbol)
        retry = self.safety.exits.get(mint)
        if retry:
            if time.monotonic() >= retry.next_at:
                self._spawn(self._close_position(mint, retry.reason))
            return
        signal = exit_signal(position, self._cfg, price)
        if signal and (signal.fraction >= 1.0 or time.monotonic() >= self._partial_retry_at.get(mint, 0.0)):
            logger.info("Exit signal %s for %s at %+.2f%%", signal.reason, position.token_symbol,
                        position.unrealized_pnl_pct)
            self._spawn(self._execute_signal(mint, signal))
        elif time.time() - position.metadata.get("saved_at", 0.0) > 30:
            await self._save_position(position)

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)

        def finished(done: asyncio.Task) -> None:
            self._tasks.discard(done)
            if not done.cancelled() and done.exception():
                logger.error("Position task failed", exc_info=done.exception())
        task.add_done_callback(finished)

    async def _execute_signal(self, mint: str, signal: ExitSignal) -> None:
        position = self.active_positions.get(mint)
        closed = await self._close_position(mint, signal.reason, signal.fraction, signal)
        if signal.fraction < 1.0:
            if not closed:
                self._partial_retry_at[mint] = time.monotonic() + 30
        elif (signal.reason == "emergency_rapid_decline" and position
              and position.strategy is Strategy.PUMPFUN and self.scam_blacklist):
            await self.scam_blacklist.on_rapid_crash_detected(
                mint=mint, symbol=position.token_symbol,
                drop_pct=max(0.0, -position.unrealized_pnl_pct), time_seconds=int(position.age_s))

    async def _close_position(self, mint: str, reason: str, fraction: float = 1.0,
                              signal: Optional[ExitSignal] = None) -> bool:
        """Sell `fraction` of what is held. True only when the sale is booked."""
        async with self._locks.setdefault(mint, asyncio.Lock()):
            position = self.active_positions.get(mint)
            if position is None or position.metadata.get("pending"):
                return False
            if not position.is_simulated and self._exit_blocked():
                self._warn(f"held:{mint}", "REAL position %s must exit (%s) but live orders are blocked by %s; "
                           "it stays open", position.token_symbol, reason,
                           "DRY_RUN" if self.dry_run else "the kill switch", every_s=300)
                return False
            full = fraction >= 1.0
            retry = self.safety.exits.get(mint)
            slippage = self.safety.slippage_bps(
                position.strategy.value, is_close=True, failures=retry.failures if retry else 0,
                emergency=(signal or ExitSignal(reason)).emergency)
            raw = position.amount_raw if full else max(1, int(position.amount_raw * fraction))
            if position.is_simulated:
                result = await paper_swap(self.jupiter, mint, SOL_MINT, raw, slippage, self.paper_costs, urgent=True)
            else:
                balance = await self._sellable_balance(position, reason, full)
                if balance is None:
                    return False
                # Anything we did not buy stays; a rounding remainder of our own does not.
                raw = balance if full and balance <= position.amount_raw * 1.001 else min(raw, balance)
                result = await self._live_swap(position, "sell", mint, SOL_MINT, raw, slippage, reason, fraction,
                                               signal.flag if signal else None)
            return await self._after_sell(position, reason, raw, full, result, signal)

    async def _sellable_balance(self, position: Position, reason: str, full: bool) -> Optional[int]:
        found = await self.rpc.token_balance(self.wallet_pubkey, position.token_mint)
        if found is None:
            if full:
                self.safety.exit_failed(position.token_mint, position.token_symbol, reason, "wallet balance unknown")
            return None
        if found[0] > 0:
            return found[0]
        state = self.safety.exit_failed(position.token_mint, position.token_symbol, reason, "no tokens in the wallet")
        state.zero_balance_reads += 1
        if state.zero_balance_reads >= 3:
            # Moved or sold outside the bot: the proceeds are unknown, so nothing is booked.
            await self._book_sale(position, "closed_externally", position.amount_raw, True, 0, 0,
                                  excluded="tokens left the wallet outside the bot")
        return None

    async def _live_swap(self, position: Position, side: str, input_mint: str, output_mint: str, raw: int,
                         slippage: int, reason: str = "", fraction: float = 1.0,
                         flag: Optional[str] = None) -> SwapResult:
        """One real swap whose signature is stored before it is sent."""
        async def remember(signature: str) -> None:
            position.metadata["pending"] = {"side": side, "signature": signature, "raw": raw, "at": time.time(),
                                            "reason": reason, "fraction": fraction, "flag": flag}
            if not await self._save_position(position) and side == "buy":
                raise RuntimeError("position could not be stored")
        blocked = self._exit_blocked if side == "sell" else lambda: self._exit_blocked() or is_module_paused(MODULE)
        try:
            result = await self.jupiter.swap(
                input_mint, output_mint, raw, slippage, blocked=blocked, on_signed=remember, urgent=side == "sell")
        except RuntimeError as exc:
            position.metadata.pop("pending", None)
            return SwapResult("failed", error=str(exc))
        if result.status != "unknown":
            position.metadata.pop("pending", None)
        else:
            logger.error("%s of %s has no definite status; it is checked again until it does",
                         side, position.token_symbol)
        return result

    async def _after_sell(self, position: Position, reason: str, raw: int, full: bool,
                          result: SwapResult, signal: Optional[ExitSignal] = None) -> bool:
        mint = position.token_mint
        if result.ok:
            net, estimated = result.sol_delta_lamports, False
            if net is None:    # landed, but the node could not show the transaction
                net, estimated = int(result.quote["outAmount"]) - BASE_FEE_LAMPORTS, True
            self.safety.exit_done(mint)
            self._partial_retry_at.pop(mint, None)
            if signal:
                mark_partial_done(position, signal)
            await self._book_sale(position, reason, raw, full, net, result.fee_lamports,
                                  signature=result.signature, estimated=estimated)
            return True
        if result.status == "unknown":
            return False
        if result.status == "blocked":
            await self._save_position(position)
            return False
        position.fees_paid += result.fee_lamports / LAMPORTS_PER_SOL     # a failed tx still costs its fee
        await self._save_position(position)
        if not full:
            logger.warning("Partial exit of %s failed: %s", position.token_symbol, result.error)
            return False
        state = self.safety.exit_failed(mint, position.token_symbol, reason, result.error)
        if result.error == "no_route":
            state.no_route += 1
            state.first_no_route_at = state.first_no_route_at or time.monotonic()
            if (position.is_simulated and state.no_route >= WRITE_OFF_ATTEMPTS
                    and time.monotonic() - state.first_no_route_at >= WRITE_OFF_AFTER_S):
                logger.error("%s cannot be sold: written off", position.token_symbol)
                await self._book_sale(position, "unsellable_write_off", raw, True, 0, 0)
                return True
        else:
            state.no_route, state.first_no_route_at = 0, None
        return False

    async def _book_sale(self, position: Position, reason: str, raw: int, full: bool, net_lamports: int,
                         fee_lamports: int, *, signature: Optional[str] = None, estimated: bool = False,
                         excluded: Optional[str] = None) -> None:
        share = 1.0 if full else min(1.0, raw / position.amount_raw)
        value_sol, entry_fees = position.value_sol * share, position.fees_paid * share
        fee_sol = fee_lamports / LAMPORTS_PER_SOL
        proceeds = net_lamports / LAMPORTS_PER_SOL
        tokens = raw / 10 ** position.decimals
        excluded = excluded or position.metadata.get("excluded_reason")
        cost = value_sol + entry_fees
        pnl_sol = 0.0 if excluded == "tokens left the wallet outside the bot" else proceeds - cost
        pnl_pct = pnl_sol / cost * 100 if cost > 0 else 0.0
        exit_price = (proceeds + fee_sol) * self.sol_price_usd / tokens if tokens > 0 else 0.0
        realized = position.metadata["realized_pnl_sol"] = position.metadata.get("realized_pnl_sol", 0.0) + pnl_sol
        closed_at = utcnow()
        trade_id = f"sol_{uuid.uuid4().hex[:16]}"
        metadata = {"position_id": position.position_id, "tx_signature": signature, "partial": not full,
                    "decision_price": position.current_price, "accounting": "sol_flows"}
        if full:
            metadata["position_pnl_sol"] = realized
        if estimated:
            metadata["estimated_fill"] = True
        if excluded:
            metadata.update(excluded=True, exclusion_reason=excluded)
        row = (trade_id, position.token_symbol[:20], position.token_mint, position.strategy.value, "long",
               position.entry_price, exit_price, value_sol, tokens, pnl_sol, pnl_sol * self.sol_price_usd, pnl_pct,
               entry_fees + fee_sol, reason[:50], as_utc(position.opened_at), closed_at, int(position.age_s),
               position.is_simulated, self.sol_price_usd or None, json.dumps(json_safe(metadata)))

        # Trade row and position row change together, so a crash cannot book twice or lose a sale.
        position.amount_raw -= min(raw, position.amount_raw)
        position.value_sol -= value_sol
        position.fees_paid -= entry_fees
        if full:
            self.active_positions.pop(position.token_mint, None)
            self.price_validator.drop(position.token_mint)
            self.safety.exits.pop(position.token_mint, None)
            self.token_cooldowns[position.token_mint] = closed_at + self.TOKEN_COOLDOWN
        await self._store_sale(position, row, full)

        if not excluded:
            self._count_sale(position, row, full, realized)
        logger.info("%s%s %s (%s): %+.5f SOL (%+.2f%%), fees %.5f SOL, today %+.4f SOL",
                    "[DRY_RUN] " if position.is_simulated else "", "Closed" if full else f"Sold {share:.0%} of",
                    position.token_symbol, reason, pnl_sol, pnl_pct, entry_fees + fee_sol,
                    self.risk_metrics.daily_pnl_sol)
        self._log_trade("CLOSE", position, trade_id=trade_id, side="SELL", entry_price=position.entry_price,
                        exit_price=exit_price, pnl_sol=pnl_sol, pnl_usd=pnl_sol * self.sol_price_usd,
                        pnl_pct=pnl_pct, reason=reason, win=pnl_sol > 0, opened_at=position.opened_at,
                        closed_at=closed_at, duration_seconds=int(position.age_s))
        await self._alert_exit(position, reason, exit_price, value_sol, tokens, pnl_sol, pnl_pct)

    def _count_sale(self, position: Position, row: tuple, full: bool, realized: float) -> None:
        pnl_sol, fees = row[9], row[12]
        self.total_pnl_sol += pnl_sol
        self.total_fees += fees
        self.risk_metrics.daily_pnl_sol += pnl_sol
        self.risk_metrics.daily_pnl_usd += pnl_sol * self.sol_price_usd
        if full:     # wins and losses count positions, not partial sales
            self.total_trades += 1
            self.risk_metrics.daily_trades += 1
            if realized > 0:
                self.winning_trades += 1
            else:
                self.losing_trades += 1
            self.risk_metrics.record_result(realized)
        self.pnl_tracker.record_trade(TradeRecord(
            trade_id=row[0], symbol=position.token_symbol, side="buy", entry_price=row[5], exit_price=row[6],
            size=row[8], pnl=pnl_sol + fees, fees=fees, net_pnl=pnl_sol, pnl_pct=row[11],
            entry_time=row[14], exit_time=row[15], duration_seconds=row[16], is_simulated=position.is_simulated))

    async def _resolve_pending(self, mint: str) -> None:
        """Find out what a swap with an unknown fate did. Nothing else touches the mint meanwhile."""
        async with self._locks.setdefault(mint, asyncio.Lock()):
            position = self.active_positions.get(mint)
            pending = position.metadata.get("pending") if position else None
            if not pending:
                return
            status = await self.rpc.signature_status(pending["signature"])
            if status is None or (status == "pending" and time.time() - pending["at"] < PENDING_EXPIRY_S):
                return
            outcome = None
            if status in ("confirmed", "failed"):
                outcome = await self.rpc.transaction_outcome(pending["signature"], self.wallet_pubkey)
                if outcome is None and status == "confirmed":
                    self._warn(f"pending:{mint}", "Transaction %s landed but cannot be read yet", pending["signature"])
                    return
            if pending["side"] == "buy" and status == "confirmed" and self.sol_price_usd <= 0:
                return   # an entry price of 0 would switch off every price-based exit
            position.metadata.pop("pending")
            fee = outcome.fee_lamports if outcome else 0
            logger.info("Pending %s of %s resolved: %s", pending["side"], position.token_symbol, status)
            if pending["side"] == "buy":
                if status == "confirmed" and outcome.token_deltas.get(mint, 0) > 0:
                    await self._finish_buy(position, SwapResult(
                        "confirmed", pending["signature"], outcome.token_deltas[mint],
                        -outcome.sol_delta_lamports, fee, outcome.sol_delta_lamports))
                else:
                    self.active_positions.pop(mint, None)
                    await self._delete_position(mint)
                return
            result = SwapResult("failed", pending["signature"], fee_lamports=fee, error="did not land")
            if status == "confirmed":
                result = SwapResult("confirmed", pending["signature"], fee_lamports=fee,
                                    sol_delta_lamports=outcome.sol_delta_lamports)
            signal = ExitSignal(pending["reason"], pending["fraction"], pending.get("flag"))
            await self._after_sell(position, pending["reason"], pending["raw"], pending["fraction"] >= 1.0, result,
                                   signal)

    async def close_position(self, mint: str) -> Tuple[bool, str]:
        """Manual close from the dashboard or Telegram: (sold, explanation)."""
        position = self.active_positions.get(mint)
        if not position:
            return False, "no such position"
        if position.metadata.get("pending"):
            return False, f"{position.token_symbol}: an earlier transaction is still being checked"
        if not position.is_simulated and self._exit_blocked():
            return False, f"{position.token_symbol}: live orders are blocked ({'DRY_RUN' if self.dry_run else 'kill switch'})"
        # Shielded: a client that hangs up must not cancel a sale half way.
        if await asyncio.shield(self._close_position(mint, "manual_close")):
            return True, f"{position.token_symbol} closed"
        if mint not in self.active_positions:
            return True, f"{position.token_symbol} closed"
        return False, f"{position.token_symbol}: sale failed, it is retried automatically"

    async def close_all_positions(self) -> Dict[str, str]:
        """Returns the positions that could NOT be closed, with the reason."""
        mints = list(self.active_positions)
        results = await asyncio.gather(*(self.close_position(m) for m in mints), return_exceptions=True)
        failed = {}
        for mint, result in zip(mints, results, strict=True):
            if isinstance(result, BaseException):
                failed[mint] = type(result).__name__
            elif not result[0]:
                failed[mint] = result[1]
        return failed

    # ---- entries -------------------------------------------------------

    async def _scan(self) -> None:
        blocked = self._entry_block()
        if blocked:
            self._warn(f"entry:{blocked.split(' (')[0]}", "No new entries: %s", blocked)
        if Strategy.JUPITER in self.strategies:
            await self._scan_jupiter(can_enter=blocked is None)
        if Strategy.PUMPFUN in self.strategies and blocked is None:
            await self._scan_pumpfun()

    def _slots(self, strategy: Strategy) -> int:
        limit = (self.config.jupiter_max_positions if strategy is Strategy.JUPITER
                 else int(self._cfg("pumpfun_max_positions", 2)))
        used = sum(p.strategy is strategy for p in self.active_positions.values())
        return min(limit - used, self.max_positions - len(self.active_positions))

    def _may_enter(self, mint: str) -> bool:
        cooldown = self.token_cooldowns.get(mint)
        return (mint not in self.active_positions and not (cooldown and cooldown > utcnow())
                and not (self.scam_blacklist and self.scam_blacklist.is_blacklisted(mint)))

    async def _scan_jupiter(self, can_enter: bool) -> None:
        """Buy listed tokens that rose by `jupiter_min_momentum_pct` over 15 minutes."""
        tokens = self.config.jupiter_tokens
        await self.prices.refresh([mint for _, mint in tokens])
        minimum = float(self._cfg("jupiter_min_momentum_pct", 1.0))
        now = time.monotonic()
        for symbol, mint in tokens:
            price = await self._validated_price(mint)
            if not price:
                continue
            history = self._price_history.setdefault(mint, deque(maxlen=200))
            history.append((now, price))
            while history and now - history[0][0] > self.MOMENTUM_WINDOW_S:
                history.popleft()
            if now - history[0][0] < self.MOMENTUM_WINDOW_S * 0.8:
                continue     # not enough history since the start or the last outage
            momentum = (price / history[0][1] - 1) * 100
            if momentum < minimum or not can_enter or self._slots(Strategy.JUPITER) <= 0 or not self._may_enter(mint):
                continue
            await self._open_position(mint, symbol, Strategy.JUPITER, self.config.jupiter_position_size_sol,
                                      price, {"signal": f"momentum {momentum:+.2f}% / 15m", "momentum_pct": momentum})

    async def _scan_pumpfun(self) -> None:
        cooldown = float(self._cfg("pumpfun_cooldown", 60))
        if self._slots(Strategy.PUMPFUN) <= 0:
            return
        for token in await self.pumpfun.get_new_tokens():
            if self._slots(Strategy.PUMPFUN) <= 0 or time.monotonic() - self._last_pumpfun_entry < cooldown:
                break
            mint, symbol = token["mint"], token["symbol"]
            if not self._may_enter(mint):
                continue
            if self._cfg("pumpfun_scam_detection", True) and self.scam_blacklist:
                is_scam, pattern = self.scam_blacklist.check_name_pattern(symbol, token["name"])
                if is_scam:
                    logger.info("Skipping %s: name matches %s", symbol, pattern)
                    continue
            problem = await self._token_problem(mint, token)
            if problem:
                logger.info("Skipping %s: %s", symbol, problem)
                continue
            if await self._open_position(mint, symbol, Strategy.PUMPFUN, float(self._cfg("pumpfun_buy_amount", 0.05)),
                                         token["price_usd"], token):
                self._last_pumpfun_entry = time.monotonic()

    async def _token_problem(self, mint: str, token: Dict) -> Optional[str]:
        """Why nobody should hold this token, or None. Unknown counts as a problem."""
        blockers = await self.rpc.mint_blockers(mint)
        if blockers is None:
            return "mint account could not be read"
        if blockers:
            return ", ".join(blockers)
        report = await fetch_report(await self.prices.session(), mint)
        token["rugcheck"] = report is not None
        if report is None:      # paper goes on so that an API outage does not stop the experiment
            return None if self.dry_run else "no RugCheck report"
        if report.rugged or report.danger_risks:
            return "RugCheck: " + (", ".join(report.danger_risks) or "rugged")
        if report.holders < int(self._cfg("pumpfun_min_holders", 15)):
            return f"only {report.holders} holders"
        if report.creator_pct > float(self._cfg("pumpfun_max_dev_holding", 10.0)):
            return f"creator holds {report.creator_pct:.1f}%"
        return None

    async def _round_trip_problem(self, mint: str, strategy: Strategy, lamports: int,
                                  signal_price: float, metadata: Dict) -> Optional[str]:
        """Quote buying and selling back right away: catches unsellable tokens and hopeless costs."""
        trip = await round_trip(self.jupiter, mint, lamports, self.safety.slippage_bps(strategy.value),
                                self.paper_costs)
        if trip.error:
            return trip.error
        decimals = await self.rpc.mint_decimals(mint)
        if decimals is None:
            return "decimals unknown"
        fill = lamports / LAMPORTS_PER_SOL * self.sol_price_usd / (trip.tokens / 10 ** decimals)
        if signal_price > 0 and abs(fill / signal_price - 1) > MAX_ENTRY_DEVIATION:
            return f"fill price {fill:.4g} is far from market price {signal_price:.4g}"
        cost_pct = trip.cost_pct
        prefix = strategy.value
        limit = min(float(self._cfg(f"{prefix}_max_round_trip_pct", 1.5 if prefix == "jupiter" else 10.0)),
                    abs(float(self._cfg(f"{prefix}_take_profit", 10.0))) / 2)
        metadata.update(decimals=decimals, round_trip_cost_pct=round(cost_pct, 3))
        return f"round trip costs {cost_pct:.2f}% (limit {limit:.2f}%)" if cost_pct > limit else None

    async def _open_position(self, mint: str, symbol: str, strategy: Strategy, amount_sol: float,
                             signal_price: float, metadata: Dict) -> bool:
        async with self._locks.setdefault(mint, asyncio.Lock()):
            if self._entry_block() or not self._may_enter(mint) or self._slots(strategy) <= 0:
                return False
            if not self.dry_run and not self._live_strategy_enabled(strategy):
                self._warn(f"live:{strategy.value}", "LIVE mode, but %s_live_enabled is false: %s entries are skipped "
                           "(its paper results after costs were negative)", strategy.value, strategy.value)
                return False
            if amount_sol < float(self._cfg("min_position", 0.05)):
                self._warn(f"size:{strategy.value}", "%s size %.4f SOL is below min_position", strategy.value, amount_sol)
                return False
            metadata = dict(metadata)
            lamports = int(amount_sol * LAMPORTS_PER_SOL)
            problem = await self._round_trip_problem(mint, strategy, lamports, signal_price, metadata)
            if not problem and not self.dry_run:
                problem = await self._live_entry_problem(mint, amount_sol)
            if problem:
                logger.info("Entry %s rejected: %s", symbol, problem)
                self.token_cooldowns[mint] = utcnow() + timedelta(minutes=2)
                return False
            position = Position(
                position_id=str(uuid.uuid4()), token_mint=mint, token_symbol=symbol, strategy=strategy,
                entry_price=signal_price, current_price=signal_price, amount_raw=0,
                decimals=metadata["decimals"], value_sol=amount_sol, is_simulated=self.dry_run, metadata=metadata)
            slippage = self.safety.slippage_bps(strategy.value)
            if position.is_simulated:
                result = await paper_swap(self.jupiter, SOL_MINT, mint, lamports, slippage, self.paper_costs,
                                          new_token_account=True)
            else:
                self.active_positions[mint] = position      # holds the slot while the swap is in flight
                result = await self._live_swap(position, "buy", SOL_MINT, mint, lamports, slippage)
            if result.status == "unknown":
                return False                                # _resolve_pending decides
            if not result.ok:
                logger.warning("Buy of %s failed: %s", symbol, result.error)
                if self.active_positions.pop(mint, None):
                    await self._delete_position(mint)
                if result.fee_lamports:
                    self.risk_metrics.daily_pnl_sol -= result.fee_lamports / LAMPORTS_PER_SOL
                self.token_cooldowns[mint] = utcnow() + timedelta(minutes=2)
                return False
            return await self._finish_buy(position, result)

    async def _live_entry_problem(self, mint: str, amount_sol: float) -> Optional[str]:
        if not self.jupiter.pubkey:
            return "no wallet key"
        balance = await self.rpc.sol_balance(self.wallet_pubkey)
        if balance is None:
            return "wallet balance unknown"
        if balance < (amount_sol + 0.02) * LAMPORTS_PER_SOL:      # keep enough SOL to pay for exits
            return f"wallet holds only {balance / LAMPORTS_PER_SOL:.4f} SOL"
        self._wallet_sol = (time.monotonic(), balance / LAMPORTS_PER_SOL)
        if self.risk_manager is None:
            return "no RiskManager"
        ok, reason = await entries_allowed(MODULE, live=True)
        if not ok:
            return f"live gate: {reason}"
        try:
            ok, reason = await self.risk_manager.validate_trade(mint, amount_sol * self.sol_price_usd, "solana")
        except Exception as exc:
            return f"RiskManager failed: {type(exc).__name__}"
        return None if ok else f"RiskManager: {reason}"

    async def _finish_buy(self, position: Position, result: SwapResult) -> bool:
        """Turn a landed buy into an open position with its true cost."""
        tokens = result.out_amount
        if not tokens:       # landed, but the node could not show the transaction
            tokens = int(result.quote["outAmount"])
            position.metadata["estimated_fill"] = True
        spent = -result.sol_delta_lamports / LAMPORTS_PER_SOL if result.sol_delta_lamports is not None else None
        fees = result.fee_lamports / LAMPORTS_PER_SOL
        if spent is not None:
            fees = max(fees, spent - position.value_sol)      # network fee, tip and token-account rent
        position.amount_raw, position.fees_paid = int(tokens), max(0.0, fees)
        position.entry_price = position.current_price = position.value_sol * self.sol_price_usd / position.amount
        position.tx_signature = result.signature
        position.opened_at = utcnow()
        position.metadata["sol_price_at_entry"] = self.sol_price_usd
        self._set_display_limits(position)
        self.active_positions[position.token_mint] = position
        self.price_validator.seed(position.token_mint, position.entry_price, "fill")
        await self._save_position(position)
        logger.info("%sBought %s: %.4f SOL -> %.4f tokens at $%.8g, fees %.5f SOL (%s)",
                    "[DRY_RUN] " if position.is_simulated else "", position.token_symbol, position.value_sol,
                    position.amount, position.entry_price, position.fees_paid,
                    position.metadata.get("signal", position.strategy.value))
        self._log_trade("OPEN", position, side="BUY", entry_price=position.entry_price,
                        amount_sol=position.value_sol, amount_tokens=position.amount, fees_sol=position.fees_paid,
                        tx_signature=position.tx_signature)
        await self._alert_entry(position)
        return True

    def _limits_pct(self, position: Position) -> Tuple[float, float]:
        """(stop loss %, take profit %) as configured, both positive."""
        prefix = position.strategy.value
        if position.strategy is Strategy.PUMPFUN and self._cfg("pumpfun_trailing_enabled", True):
            return abs(float(self._cfg("pumpfun_tier0_sl", 20.0))), 1000.0
        return (abs(float(self._cfg(f"{prefix}_stop_loss", 5.0))), abs(float(self._cfg(f"{prefix}_take_profit", 10.0))))

    def _set_display_limits(self, position: Position) -> None:
        stop, target = self._limits_pct(position)
        position.stop_loss = position.entry_price * (1 - stop / 100)
        position.take_profit = position.entry_price * (1 + target / 100)

    # ---- persistence ---------------------------------------------------

    async def _save_position(self, position: Position) -> bool:
        if not self.db_pool:
            return False
        position.metadata.update(amount_raw=position.amount_raw, decimals=position.decimals,
                                 fees_paid_sol=position.fees_paid, saved_at=time.time())
        try:
            await self.db_pool.execute("""
                INSERT INTO solana_positions
                  (position_id, token_mint, token_symbol, strategy, entry_price, amount, value_sol,
                   stop_loss, take_profit, is_simulated, tx_signature, opened_at, metadata, entry_usd)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13::jsonb,$14)
                ON CONFLICT (token_mint) DO UPDATE SET
                  position_id=EXCLUDED.position_id, token_symbol=EXCLUDED.token_symbol, strategy=EXCLUDED.strategy,
                  entry_price=EXCLUDED.entry_price, amount=EXCLUDED.amount, value_sol=EXCLUDED.value_sol,
                  stop_loss=EXCLUDED.stop_loss, take_profit=EXCLUDED.take_profit,
                  is_simulated=EXCLUDED.is_simulated, tx_signature=EXCLUDED.tx_signature,
                  opened_at=EXCLUDED.opened_at, metadata=EXCLUDED.metadata, entry_usd=EXCLUDED.entry_usd""",
                *self._position_row(position))
            return True
        except Exception as exc:
            logger.error("Could not store position %s: %s", position.token_symbol, exc)
            return False

    def _position_row(self, p: Position) -> tuple:
        entry_usd = p.value_sol * float(p.metadata.get("sol_price_at_entry") or self.sol_price_usd)
        return (p.position_id, p.token_mint, p.token_symbol, p.strategy.value, p.entry_price, p.amount, p.value_sol,
                p.stop_loss, p.take_profit, p.is_simulated, p.tx_signature, as_utc(p.opened_at),
                json.dumps(json_safe(p.metadata)), round(entry_usd, 6))

    async def _delete_position(self, mint: str) -> None:
        if self.db_pool:
            try:
                await self.db_pool.execute("DELETE FROM solana_positions WHERE token_mint = $1", mint)
            except Exception as exc:
                logger.error("Could not delete position %s: %s", mint[:8], exc)

    async def _store_sale(self, position: Position, row: tuple, full: bool) -> None:
        if not self.db_pool:
            return
        for delay in STORE_RETRY_S if full else STORE_RETRY_S[:3]:
            try:
                async with self.db_pool.acquire() as conn, conn.transaction():
                    await conn.execute("""
                        INSERT INTO solana_trades
                          (trade_id, token_symbol, token_mint, strategy, side, entry_price, exit_price, amount_sol,
                           amount_tokens, pnl_sol, pnl_usd, pnl_pct, fees_sol, exit_reason, entry_time, exit_time,
                           duration_seconds, is_simulated, sol_price_usd, metadata)
                        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20::jsonb)""", *row)
                    if full:
                        await conn.execute("DELETE FROM solana_positions WHERE token_mint = $1", position.token_mint)
                    else:
                        position.metadata.update(amount_raw=position.amount_raw, fees_paid_sol=position.fees_paid)
                        await conn.execute("""
                            UPDATE solana_positions SET amount=$2, value_sol=$3, metadata=$4::jsonb
                            WHERE token_mint=$1""", position.token_mint, position.amount, position.value_sol,
                            json.dumps(json_safe(position.metadata)))
                return
            except Exception as exc:
                logger.error("Could not store the sale of %s: %s", position.token_symbol, exc)
                if not self.is_running:
                    break
                await asyncio.sleep(delay)
        logger.critical("SALE NOT STORED, full row: %s", json.dumps(json_safe(list(row))))

    async def _restore_positions(self) -> None:
        if not self.db_pool:
            return
        self._last_restore = time.monotonic()
        try:
            rows = await self.db_pool.fetch("SELECT * FROM solana_positions")
        except Exception as exc:
            logger.error("Open positions could not be read: %s", exc)
            self._unrestored = True
            return
        self._unrestored = False
        for row in rows:
            mint = row["token_mint"]
            if mint in self.active_positions:
                continue
            meta = row["metadata"] or {}
            meta = json.loads(meta) if isinstance(meta, str) else dict(meta)
            if not row["amount"] and not meta.get("pending"):
                await self._delete_position(mint)      # a buy that was never sent
                continue
            decimals = meta.get("decimals") if "amount_raw" in meta else await self.rpc.mint_decimals(mint)
            if decimals is None:
                self._warn(f"restore:{mint}", "Position %s waits for the RPC (decimals unknown)", row["token_symbol"])
                self._unrestored = True
                continue
            if "amount_raw" not in meta:
                meta["amount_raw"] = round(float(row["amount"] or 0) * 10 ** decimals)
                if row["is_simulated"]:
                    meta["excluded_reason"] = "opened before quote-based paper fills"
            strategy = Strategy.PUMPFUN if row["strategy"] == "pumpfun" else Strategy.JUPITER
            position = Position(
                position_id=row["position_id"], token_mint=mint, token_symbol=row["token_symbol"] or mint[:8],
                strategy=strategy, entry_price=float(row["entry_price"] or 0),
                current_price=float(row["entry_price"] or 0), amount_raw=int(meta["amount_raw"]), decimals=int(decimals),
                value_sol=float(row["value_sol"] or 0), fees_paid=float(meta.get("fees_paid_sol") or 0),
                stop_loss=row["stop_loss"], take_profit=row["take_profit"], is_simulated=row["is_simulated"],
                tx_signature=row["tx_signature"], opened_at=as_utc(row["opened_at"]), metadata=meta)
            self.active_positions[mint] = position
            if position.entry_price > 0:
                self.price_validator.seed(mint, position.entry_price, "restored")
            logger.info("Restored %s position %s", "paper" if position.is_simulated else "REAL", position.token_symbol)

    async def _load_stats(self) -> None:
        """Totals, today's PnL and the loss streak survive a restart."""
        if not self.db_pool:
            return
        try:
            rows = await self.db_pool.fetch("""
                SELECT pnl_sol, fees_sol, exit_time,
                       COALESCE((metadata->>'position_pnl_sol')::numeric, pnl_sol) AS position_pnl,
                       exit_reason ~ '^(partial_exit_|jupiter_partial_take)' AS partial
                FROM solana_trades
                WHERE is_simulated = $1 AND NOT COALESCE((metadata->>'excluded')::boolean, false)
                ORDER BY exit_time""", self.dry_run)
        except Exception as exc:
            logger.error("Trade history could not be read: %s", exc)
            return
        closes = [r for r in rows if not r["partial"]]
        self.total_trades = len(closes)
        self.winning_trades = sum(r["position_pnl"] > 0 for r in closes)
        self.losing_trades = self.total_trades - self.winning_trades
        self.total_pnl_sol = float(sum(r["pnl_sol"] for r in rows))
        self.total_fees = float(sum(r["fees_sol"] or 0 for r in rows))
        today = [r for r in rows if as_utc(r["exit_time"]).date() == datetime.now(timezone.utc).date()]
        self.risk_metrics.daily_pnl_sol = float(sum(r["pnl_sol"] for r in today))
        self.risk_metrics.daily_trades = sum(not r["partial"] for r in today)
        streak = 0
        for r in reversed(closes):
            if r["position_pnl"] > 0:
                break
            streak += 1
        self.risk_metrics.restore_streak(streak, as_utc(closes[-1]["exit_time"]) if closes else None)
        logger.info("History: %d positions, %d won, %+.4f SOL net; today %+.4f SOL", self.total_trades,
                    self.winning_trades, self.total_pnl_sol, self.risk_metrics.daily_pnl_sol)

    # ---- reporting -----------------------------------------------------

    def _log_trade(self, kind: str, position: Position, **details) -> None:
        trade_logger.info(json.dumps(json_safe({
            "type": kind, "timestamp": utcnow(), "mode": "DRY_RUN" if position.is_simulated else "LIVE",
            "position_id": position.position_id, "token": position.token_symbol, "mint": position.token_mint,
            "strategy": position.strategy.value, **details})))

    def _alerts_on(self) -> bool:
        return bool(self.telegram_alerts and self.telegram_alerts.enabled)

    async def _alert_entry(self, position: Position) -> None:
        if not self._alerts_on():
            return
        stop, target = self._limits_pct(position)
        self._spawn(self.telegram_alerts.send_entry_alert(SolanaTradeAlert(
            token_symbol=position.token_symbol, token_mint=position.token_mint, strategy=position.strategy.value,
            action="entry", entry_price=position.entry_price, amount_sol=position.value_sol,
            token_amount=position.amount, stop_loss_pct=-stop, take_profit_pct=target,
            is_simulated=position.is_simulated, sol_price_usd=self.sol_price_usd)))

    async def _alert_exit(self, position: Position, reason: str, exit_price: float, value_sol: float,
                          tokens: float, pnl_sol: float, pnl_pct: float) -> None:
        if not self._alerts_on():
            return
        action = "time_exit" if reason in ("jupiter_time_exit", "auto_sell_timeout", "max_hold_time") else reason
        self._spawn(self.telegram_alerts.send_exit_alert(SolanaTradeAlert(
            token_symbol=position.token_symbol, token_mint=position.token_mint, strategy=position.strategy.value,
            action=action, entry_price=position.entry_price, exit_price=exit_price, amount_sol=value_sol,
            token_amount=tokens, pnl_sol=pnl_sol, pnl_pct=pnl_pct, reason=reason,
            is_simulated=position.is_simulated, sol_price_usd=self.sol_price_usd)))

    async def wallet_balance_sol(self) -> Optional[float]:
        """None = unknown. Read at most every 15 s."""
        read_at, balance = self._wallet_sol
        if self.wallet_pubkey and (not read_at or time.monotonic() - read_at > 15):
            lamports = await self.rpc.sol_balance(self.wallet_pubkey)
            balance = lamports / LAMPORTS_PER_SOL if lamports is not None else None
            self._wallet_sol = (time.monotonic(), balance)
        return balance

    async def _wallet_balance_usd(self) -> Optional[float]:
        balance = await self.wallet_balance_sol()
        return None if balance is None or self.sol_price_usd <= 0 else balance * self.sol_price_usd

    async def rpc_connected(self) -> bool:
        checked_at, ok = self._rpc_ok
        if not checked_at or time.monotonic() - checked_at > 30:
            ok = await self.rpc.block_height() is not None
            self._rpc_ok = (time.monotonic(), ok)
        return ok

    @property
    def is_alive(self) -> bool:
        return self.is_running and time.monotonic() - self.last_monitor_at < 180

    async def get_health(self) -> Dict:
        connected = await self.rpc_connected()
        balance = await self.wallet_balance_sol()
        return {
            "status": "healthy" if self.is_alive and connected else "degraded",
            "engine_running": self.is_running,
            "rpc_connected": connected,
            "rpc_url": redact_url(self.rpc.current_url),
            "dry_run": self.dry_run,
            "wallet_address": self.wallet_pubkey,
            "wallet_balance_sol": balance or 0,
            "wallet_balance_known": balance is not None,
            "risk_can_trade": self.risk_metrics.can_trade,
            "entries_blocked_by": self._entry_block(),
            "stuck_exits": len(self.safety.exits),
            "active_positions": len(self.active_positions),
            "daily_pnl_sol": self.risk_metrics.daily_pnl_sol,
        }

    async def get_stats(self) -> Dict:
        positions = []
        for mint, p in self.active_positions.items():
            stop, target = self._limits_pct(p)
            positions.append({
                "token_symbol": p.token_symbol, "mint": mint, "strategy": p.strategy.value,
                "entry_price": p.entry_price, "current_price": p.current_price, "pnl_percent": p.unrealized_pnl_pct,
                "token_amount": p.amount, "current_value_sol": p.value_sol,
                "unrealized_pnl_usd": p.unrealized_pnl * self.sol_price_usd,
                "opened_at": as_utc(p.opened_at).isoformat(), "stop_loss": -stop / 100, "take_profit": target / 100,
                "is_simulated": p.is_simulated,
                "status": "pending" if p.metadata.get("pending") else "exit retry" if mint in self.safety.exits else "open",
            })

        def number(value, suffix: str = "") -> str:
            return f"{value:.2f}{suffix}" if value else "N/A"
        tracker = self.pnl_tracker
        return {
            "mode": "DRY_RUN" if self.dry_run else "LIVE",
            "strategies": ", ".join(s.value for s in self.strategies),
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": f"{100 * self.winning_trades / self.total_trades if self.total_trades else 0:.1f}%",
            "total_pnl": f"{self.total_pnl_sol:.4f} SOL",
            "total_fees": f"{self.total_fees:.4f} SOL",
            "daily_pnl": f"{self.risk_metrics.daily_pnl_sol:.4f} SOL",
            "daily_trades": self.risk_metrics.daily_trades,
            "risk_level": self.risk_metrics.risk_level,
            "active_positions": len(self.active_positions),
            "positions": positions,
            "sol_price": f"${self.sol_price_usd:.2f}",
            "sol_price_usd": self.sol_price_usd,
            "sharpe_ratio": number(tracker.get_sharpe_ratio()),
            "sortino_ratio": number(tracker.get_sortino_ratio()),
            "calmar_ratio": number(tracker.get_calmar_ratio()),
            "profit_factor": number(tracker.get_profit_factor()),
            "max_drawdown": number(tracker.max_drawdown_pct, "%"),
        }
