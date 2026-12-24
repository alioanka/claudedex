"""Polymarket trade ledger + GATED live CLOB execution.

Default behaviour is ALWAYS a simulated record (polymarket_trades,
is_simulated=true). A live order is attempted ONLY when every gate passes, in
this order:

  1. shadow_mode (DB config)            must be False
  2. live_execution_enabled (DB config) must be True   (default False)
  3. core.dry_run.should_skip_live()    must be False  (dry-run, kill switch, pause)
  4. Polymarket risk gate: per-market cap, total cap, max open markets
  5. core.live_gate and core.allocation_guard
  6. py-clob-client-v2 importable + POLYMARKET_PRIVATE_KEY resolvable
  7. the intent stored as a 'live_pending' row, removed once the outcome is
     recorded; one left behind by a crash keeps counting as exposure

Any gate failure records a simulated row with its skip_reason.

A live YES+NO pair is two FOK orders. If the second leg fails, the first is
sold back at once and the exposure is recorded as it really is.
"""

import asyncio
import json
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from core.allocation_guard import AllocationGuard
from core.live_gate import entries_allowed

logger = logging.getLogger("PolymarketModule.Executor")

_FILLED_STATES = {"matched", "filled", "complete", "confirmed", "mined"}
_DEAD_STATES = {"cancelled", "canceled", "expired", "rejected", "killed", "unmatched"}


def _sale_proceeds(reported: Any, sold: float, floor: float) -> Tuple[float, str]:
    """(USD before fees, where it comes from) for `sold` shares."""
    try:
        usd = float(reported)
        if sold * floor * 0.99 <= usd <= sold:
            return usd, "fills"
    except (TypeError, ValueError):
        pass
    return sold * floor, "worst_allowed_price"


# A sell-back takes any price down to this fraction of the best bid.
_UNWIND_FLOOR = 0.90


def _order_state(raw: Any) -> str:
    return str(raw or "").lower().removeprefix("order_status_")


def round_to_tick(price: float, tick: float, side: str) -> float:
    """Nearest price the book accepts that is no worse for getting filled."""
    steps = price / tick
    whole = math.ceil(steps - 1e-9) if side == "BUY" else math.floor(steps + 1e-9)
    return round(min(max(whole * tick, tick), 1.0 - tick), 6)


class PolymarketExecutor:
    def __init__(self, db_pool, config: Dict[str, Any]):
        self.db_pool = db_pool
        self.config = config or {}
        self._clob_client = None
        self.live_orders = 0
        self.simulated_records = 0
        # LIVE exposure only (USD cost per market), rebuilt at startup.
        self.live_exposure: Dict[str, float] = {}
        self.open_orders_at_start: Optional[int] = None
        self.allocation_guard = AllocationGuard(db_pool, dry_run=False, module="polymarket")

    # ------------------------------------------------------------------
    # Gate chain
    # ------------------------------------------------------------------
    def _validate_risk(self, market_id: str, size_usd: float) -> Optional[str]:
        """None iff the trade fits inside every cap, else a skip reason."""
        try:
            per_market_cap = float(self.config.get("max_market_exposure_usd", 100.0))
            total_cap = float(self.config.get("max_total_exposure_usd", 500.0))
            max_markets = int(self.config.get("max_open_markets", 10))
        except (TypeError, ValueError) as e:  # malformed config fails CLOSED
            logger.error("risk gate config error: %s — refusing live", e)
            return "risk:gate_error"
        # Written so a NaN cap or size also fails closed.
        if not self.live_exposure.get(market_id, 0.0) + size_usd <= per_market_cap:
            return "risk:market_exposure_cap"
        if not sum(self.live_exposure.values()) + size_usd <= total_cap:
            return "risk:total_exposure_cap"
        if market_id not in self.live_exposure and len(self.live_exposure) >= max_markets:
            return "risk:max_open_markets"
        return None

    def _add_exposure(self, market_id: str, size_usd: float) -> None:
        self.live_exposure[market_id] = self.live_exposure.get(market_id, 0.0) + size_usd

    def _reduce_exposure(self, market_id: str, size_usd: float) -> None:
        left = self.live_exposure.get(market_id, 0.0) - size_usd
        if left <= 1e-9:
            self.live_exposure.pop(market_id, None)
        else:
            self.live_exposure[market_id] = left

    def _resolve_skip_reason(self, module_dry_run: bool,
                             market_id: str, size_usd: float) -> Optional[str]:
        """None iff live execution is permitted. Never raises."""
        if self.config.get("shadow_mode", True) is not False:
            return "shadow_mode"
        if self.config.get("live_execution_enabled", False) is not True:
            return "live_execution_disabled"
        try:
            from core.dry_run import should_skip_live
            if should_skip_live(module_dry_run, module="polymarket"):
                return "dry_run_or_killswitch_or_pause"
        except Exception as e:
            logger.error("should_skip_live unavailable (%s) — refusing live", e)
            return "dry_run_gate_unavailable"
        return self._validate_risk(market_id, size_usd)

    # ------------------------------------------------------------------
    # CLOB client (fail-closed: any missing piece -> None, never raises)
    # ------------------------------------------------------------------
    @staticmethod
    async def _secret(name: str) -> Optional[str]:
        """Encrypted DB first, env fallback. None when unset."""
        try:
            from security.secrets_manager import secrets
            value = await secrets.get_async(name)
            if value:
                return value
        except Exception as e:
            logger.warning("secret %s: lookup failed (%s), trying env", name, type(e).__name__)
        return os.getenv(name) or None

    async def _get_clob_client(self):
        """Lazy client init. The client is synchronous: call it via to_thread."""
        if self._clob_client is not None:
            return self._clob_client
        try:
            from py_clob_client_v2 import ApiCreds, ClobClient
        except ImportError:
            logger.warning("py-clob-client-v2 not installed — live path unavailable")
            return None
        private_key = await self._secret("POLYMARKET_PRIVATE_KEY")
        if not private_key:
            logger.warning("POLYMARKET_PRIVATE_KEY not configured — live path unavailable")
            return None
        api_creds = [await self._secret(f"POLYMARKET_API_{part}")
                     for part in ("KEY", "SECRET", "PASSPHRASE")]
        kwargs: Dict[str, Any] = {}
        # Proxy wallets (Polymarket UI accounts) need signature_type 1/2 plus
        # the funder (proxy) address; a plain EOA leaves both unset.
        sig_type = str(self.config.get("signature_type", "") or "").strip()
        funder = str(self.config.get("funder_address", "") or "").strip()

        def build():
            if sig_type and sig_type != "0":
                kwargs["signature_type"] = int(sig_type)
                if funder:
                    kwargs["funder"] = funder
            client = ClobClient(
                str(self.config.get("clob_base_url", "https://clob.polymarket.com")),
                int(self.config.get("chain_id", 137)), key=private_key, **kwargs)
            client.set_api_creds(ApiCreds(*api_creds) if all(api_creds)
                                 else client.create_or_derive_api_key())
            return client

        try:
            self._clob_client = await asyncio.to_thread(build)
        except Exception as e:
            logger.error("CLOB client init failed: %s — live path unavailable",
                         type(e).__name__)
            return None
        return self._clob_client

    # ------------------------------------------------------------------
    # Order lifecycle: place -> poll -> cancel on timeout -> re-check
    # ------------------------------------------------------------------
    async def _place_and_confirm(self, client, *, token_id: str, price: float,
                                 size_shares: float, side: str, tick_size: float,
                                 neg_risk: bool, partial_ok: bool = False) -> Dict[str, Any]:
        """Place ONE marketable order and wait for its final state.

        Returns filled, filled_shares, order_id, status, error. Status
        'unknown' means the order may have filled. Never raises.
        """
        result: Dict[str, Any] = {"filled": False, "filled_shares": 0.0, "order_id": None,
                                  "status": "not_placed", "error": None, "proceeds_usd": None}
        size = math.floor(size_shares * 100.0) / 100.0
        try:
            from py_clob_client_v2 import (OrderArgs, OrderPayload, OrderType,
                                           PartialCreateOrderOptions)
            order = await asyncio.to_thread(
                client.create_order,
                OrderArgs(token_id=token_id, side=side, size=size,
                          price=round_to_tick(price, tick_size, side)),
                PartialCreateOrderOptions(tick_size=f"{tick_size:g}", neg_risk=neg_risk))
        except Exception as e:
            result.update(status="error", error=f"{type(e).__name__}: {e}")
            return result
        try:
            resp = await asyncio.to_thread(
                client.post_order, order, OrderType.FAK if partial_ok else OrderType.FOK) or {}
        except Exception as e:
            # A 4xx answer is a refusal. Anything else (timeout, 5xx) may have
            # reached the matching engine.
            code = getattr(e, "status_code", None)
            refused = isinstance(code, int) and 400 <= code < 500
            result.update(status="rejected" if refused else "unknown",
                          error=f"{type(e).__name__}: {e}")
            return result

        order_id = resp.get("orderID") or resp.get("orderId")
        status = _order_state(resp.get("status"))
        result.update(order_id=order_id, status=status or "submitted")
        if side == "SELL":
            result["proceeds_usd"] = resp.get("takingAmount")
        if not order_id:
            result["error"] = str(resp.get("errorMsg") or "no order id in response")
            return result

        async def refresh() -> bool:
            """True once the order reached a final state."""
            info = await asyncio.to_thread(client.get_order, order_id) or {}
            state = _order_state(info.get("status"))
            matched = float(info.get("size_matched") or 0.0)
            result.update(status=state or result["status"], filled_shares=matched,
                          filled=matched >= size * 0.99 or state in _FILLED_STATES)
            if result["filled"] and matched <= 0.0:
                result["filled_shares"] = size
            return result["filled"] or state in _DEAD_STATES

        if status in _FILLED_STATES and not partial_ok:
            result.update(filled=True, filled_shares=size)
            return result
        deadline = time.monotonic() + max(float(self.config.get("order_fill_timeout_s", 30)), 2.0)
        while time.monotonic() < deadline:
            try:
                if await refresh():
                    return result
            except Exception as e:
                result["error"] = f"status poll failed: {e}"
            await asyncio.sleep(2.0)
        try:
            await asyncio.to_thread(client.cancel_order, OrderPayload(orderID=order_id))
            result["status"] = "cancelled_timeout"
        except Exception as e:
            result.update(status="unknown", error=f"cancel after timeout failed: {e}")
        try:
            await refresh()  # it may have filled just before the cancel
        except Exception as e:
            result.update(status="unknown", error=f"post-cancel check failed: {e}")
        return result

    # ------------------------------------------------------------------
    # Arbitrage records and the two-leg live pair
    # ------------------------------------------------------------------
    async def execute_arb(self, sig: Dict[str, Any], *, module_dry_run: bool) -> Dict[str, Any]:
        """Record (shadow) or execute (live, fully gated) one arb signal.

        Only 'risk_free_arb' pairs can go live. Neg-risk baskets are always
        simulated. Prices are the CLOB asks the signal was sized on.
        """
        details = sig["details"]
        legs: List[Dict[str, Any]] = details["legs"]
        market_id = sig["market_id"]
        cost = float(details["cost_usd"])

        async def record(status: str, *, simulated: bool, outcome: str = "BOTH",
                         side: str = "BUY", price: Optional[float] = None,
                         notional: Optional[float] = None, order_id: Optional[str] = None,
                         reason: Optional[str] = None, **extra: Any) -> Optional[int]:
            return await self._record_trade(
                strategy=sig["signal_type"], market_id=market_id,
                question=sig["question"], side=side, outcome=outcome,
                token_id=legs[0]["token_id"],
                price=price if price is not None else round(cost / details["shares"], 6),
                size_usd=round(cost if notional is None else notional, 4),
                expected_edge_bps=sig["edge_bps"], status=status, order_id=order_id,
                skip_reason=reason, is_simulated=simulated, details={**details, **extra})

        if sig["signal_type"] != "risk_free_arb":
            skip_reason: Optional[str] = "shadow_only_strategy"
        else:
            skip_reason = self._resolve_skip_reason(module_dry_run, market_id, cost)
            if skip_reason is None:
                allowed, why = await entries_allowed("polymarket", live=True)
                if not allowed:
                    logger.warning("live pair on %s refused: %s", market_id, why)
                    skip_reason = "live_gate"
            if skip_reason is None:
                allowed, why = await self.allocation_guard.check("polymarket", cost)
                if not allowed:
                    skip_reason = "allocation_guard"
        client = None
        if skip_reason is None:
            client = await self._get_clob_client()
            if client is None:
                skip_reason = "clob_client_unavailable"
        intent: Optional[int] = None
        if skip_reason is None:
            intent = await record("live_pending", simulated=False)
            if intent is None:
                skip_reason = "intent_not_recorded"
        if skip_reason is not None:
            # The same mispricing seen again next poll is the same trade.
            if await self._has_open_simulation(market_id, sig["signal_type"]):
                return {"status": "already_recorded", "is_simulated": True,
                        "skip_reason": skip_reason, "order_id": None}
            await record("simulated", simulated=True, reason=skip_reason)
            return {"status": "simulated", "is_simulated": True,
                    "skip_reason": skip_reason, "order_id": None}

        yes, no = legs
        shares = math.floor(float(details["shares"]) * 100.0) / 100.0  # order size step
        tick = float(details.get("tick_size") or 0.01)
        neg_risk = bool(details.get("neg_risk"))

        async def buy(leg: Dict[str, Any]) -> Dict[str, Any]:
            return await self._place_and_confirm(
                client, token_id=leg["token_id"], price=leg["limit_price"],
                size_shares=shares, side="BUY", tick_size=tick, neg_risk=neg_risk)

        def leg_cost(leg: Dict[str, Any]) -> float:
            return shares * leg["price"] + leg["fee_usd"]

        leg1 = await buy(yes)
        if not leg1["filled"] and leg1["status"] != "unknown":
            reason = f"leg1_{leg1['status']}"[:64]
            logger.error("Arb leg-1 (YES) did not fill on %s: %s (%s)",
                         market_id, leg1["status"], leg1["error"])
            await record("live_failed", simulated=True, reason=reason,
                         order_id=leg1["order_id"], notional=0.0, leg1=leg1)
            await self._drop_intent(intent)
            return {"status": "live_failed", "is_simulated": True,
                    "skip_reason": reason, "order_id": leg1["order_id"]}
        self._add_exposure(market_id, leg_cost(yes))
        self.live_orders += 1

        leg2 = await buy(no) if leg1["filled"] else {
            "filled": False, "status": "not_sent", "error": "leg-1 state unknown",
            "order_id": None, "filled_shares": 0.0}
        if leg2["filled"]:
            self._add_exposure(market_id, leg_cost(no))
            self.live_orders += 1
            order_id = f"{leg1['order_id']}|{leg2['order_id']}"
            logger.warning("LIVE arb pair filled on %s: %.2f shares, cost $%.2f, edge %s bps",
                           market_id, shares, cost, sig["edge_bps"])
            if await record("live_filled", simulated=False, order_id=order_id,
                            leg1=leg1, leg2=leg2) is not None:
                await self._drop_intent(intent)
            return {"status": "live_filled", "is_simulated": False,
                    "skip_reason": None, "order_id": order_id}

        if leg2["status"] == "unknown":
            # NO may have filled: selling YES would then break a complete pair,
            # and until somebody looked, both legs count as committed.
            self._add_exposure(market_id, leg_cost(no))
            if await record("live_pending", simulated=False, reason="leg2_unknown",
                            order_id=leg1["order_id"], leg1=leg1, leg2=leg2) is not None:
                await self._drop_intent(intent)
            logger.critical("LEG-2 (NO) OUTCOME UNKNOWN on %s: keeping %.2f YES shares, $%.2f stays "
                            "reserved. OPERATOR ACTION REQUIRED: check the wallet for NO shares; "
                            "without them sell YES. Then delete the live_pending row. err=%s",
                            market_id, shares, cost, leg2["error"])
            return {"status": "live_pending", "is_simulated": False,
                    "skip_reason": "leg2_unknown", "order_id": leg1["order_id"]}

        # Unhedged: record it first (a crash must not lose it), then get flat.
        reason = f"leg2_{leg2['status']}"[:64]
        logger.critical("ARB LEG-2 (NO) FAILED on %s — UNHEDGED YES %.2f shares ($%.2f). "
                        "status=%s err=%s.",
                        market_id, shares, leg_cost(yes), leg2["status"], leg2["error"])
        row_id = await record("live_leg2_failed", simulated=False, outcome="YES",
                              price=yes["price"], notional=leg_cost(yes),
                              order_id=leg1["order_id"], reason=reason,
                              legs=[yes], leg1=leg1, leg2=leg2)
        if row_id is not None:
            await self._drop_intent(intent)
        best_bid = float(details.get("best_bid") or yes["price"])
        unwind = await self._place_and_confirm(
            client, token_id=yes["token_id"], price=best_bid * _UNWIND_FLOOR,
            size_shares=shares, side="SELL", tick_size=tick, neg_risk=neg_risk, partial_ok=True)
        sold = min(unwind["filled_shares"], shares)
        # Net of the taker fee, at the reported fills or else at the worst price
        # the order allowed: a loss must never be booked too small.
        proceeds, basis = _sale_proceeds(
            unwind["proceeds_usd"], sold, round_to_tick(best_bid * _UNWIND_FLOOR, tick, "SELL"))
        proceeds -= yes["fee_usd"] * sold / shares
        if sold > 0.0:
            self._reduce_exposure(market_id, leg_cost(yes) * sold / shares)
            await record("live_unwound", simulated=False, outcome="YES", side="SELL",
                         price=round(proceeds / sold, 6), notional=leg_cost(yes) * sold / shares,
                         order_id=unwind["order_id"], legs=[], unwind=unwind,
                         unwind_of=leg1["order_id"], price_is=basis)
        if sold >= shares * 0.99:
            logger.warning("Leg-1 sold back on %s (%.2f shares)", market_id, sold)
            await self._settle_row(row_id, proceeds - leg_cost(yes))
        else:
            logger.critical("LEG-1 SELL-BACK INCOMPLETE on %s — still holding %.2f YES shares. "
                            "OPERATOR ACTION REQUIRED (sell, or hold to resolution). "
                            "status=%s err=%s",
                            market_id, shares - sold, unwind["status"], unwind["error"])
            await record("live_unwind_failed", simulated=False, outcome="YES", side="SELL",
                         price=best_bid, notional=0.0, order_id=unwind["order_id"],
                         reason=f"unwind_{unwind['status']}"[:64], legs=[], unwind=unwind)
        return {"status": "live_leg2_failed", "is_simulated": False,
                "skip_reason": reason, "order_id": leg1["order_id"]}

    # ------------------------------------------------------------------
    # Startup reconciliation (only with the live gates open)
    # ------------------------------------------------------------------
    async def reconcile_open_orders(self) -> None:
        """Log resting CLOB orders and rebuild live exposure from the ledger."""
        if self.config.get("shadow_mode", True) \
                or not self.config.get("live_execution_enabled", False):
            return
        client = await self._get_clob_client()
        if client is not None:
            try:
                orders = await asyncio.to_thread(client.get_open_orders) or []
                self.open_orders_at_start = len(orders)
                for o in orders:
                    logger.warning("reconcile: open order id=%s market=%s side=%s price=%s size=%s",
                                   o.get("id"), o.get("market"), o.get("side"),
                                   o.get("price"), o.get("original_size"))
            except Exception as e:
                logger.error("reconcile: listing open orders failed: %s", e)
        if not self.db_pool:
            return
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT market_id,
                       SUM(CASE WHEN side = 'SELL' THEN -size_usd ELSE size_usd END) AS net_usd
                FROM polymarket_trades
                WHERE is_simulated = FALSE AND status LIKE 'live_%' AND settled_at IS NULL
                GROUP BY market_id
                """)
            interrupted = await conn.fetch(
                "SELECT id, market_id, size_usd FROM polymarket_trades WHERE status = 'live_pending'")
        self.live_exposure = {str(r["market_id"]): float(r["net_usd"])
                              for r in rows if (r["net_usd"] or 0.0) > 0.01}
        for r in interrupted:
            logger.critical("Trade %s on %s ($%.2f) was interrupted while its orders were out. "
                            "OPERATOR ACTION REQUIRED: check the wallet for YES or NO shares, "
                            "then delete the row.", r["id"], r["market_id"], r["size_usd"] or 0.0)
        if self.live_exposure:
            logger.warning("reconcile: live exposure from ledger: %s",
                           {k: round(v, 2) for k, v in self.live_exposure.items()})

    # ------------------------------------------------------------------
    # Ledger
    # ------------------------------------------------------------------
    async def _has_open_simulation(self, market_id: str, strategy: str) -> bool:
        if not self.db_pool:
            return False
        async with self.db_pool.acquire() as conn:
            return bool(await conn.fetchval(
                """
                SELECT EXISTS (SELECT 1 FROM polymarket_trades
                               WHERE market_id = $1 AND strategy = $2
                                 AND status = 'simulated' AND settled_at IS NULL)
                """, market_id, strategy))

    async def _record_trade(self, **row) -> Optional[int]:
        """Insert one polymarket_trades row. A DB error is logged, not raised."""
        if not self.db_pool:
            return None
        try:
            async with self.db_pool.acquire() as conn:
                row_id = await conn.fetchval(
                    """
                    INSERT INTO polymarket_trades
                        (market_id, market_question, strategy, side, outcome, token_id,
                         price, size_usd, expected_edge_bps, status, order_id,
                         skip_reason, is_simulated, details, fees_usd)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
                    RETURNING id
                    """,
                    row["market_id"], row["question"], row["strategy"], row["side"],
                    row["outcome"], row["token_id"], row["price"], row["size_usd"],
                    row["expected_edge_bps"], row["status"], row["order_id"],
                    row["skip_reason"], row["is_simulated"],
                    json.dumps(row["details"], default=str),
                    sum(leg["fee_usd"] for leg in row["details"]["legs"]),
                )
        except Exception as e:
            logger.error("polymarket_trades insert failed: %s", e)
            return None
        if row["is_simulated"]:
            self.simulated_records += 1
        return row_id

    async def _drop_intent(self, row_id: Optional[int]) -> None:
        if row_id is None or not self.db_pool:
            return
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute("DELETE FROM polymarket_trades WHERE id = $1 "
                                   "AND status = 'live_pending'", row_id)
        except Exception as e:  # must not stop a sell-back
            logger.error("intent row %s not removed: %s", row_id, e)

    async def _settle_row(self, row_id: Optional[int], pnl_usd: float) -> None:
        if row_id is None or not self.db_pool:
            return
        async with self.db_pool.acquire() as conn:
            # The sell-back rows of a closed leg are settled with it.
            await conn.execute(
                """
                UPDATE polymarket_trades t
                SET settled_at = NOW(),
                    realized_pnl_usd = CASE WHEN t.id = $1 THEN $2::float8 ELSE 0 END
                FROM polymarket_trades src
                WHERE src.id = $1 AND t.settled_at IS NULL
                  AND (t.id = $1 OR (t.status = 'live_unwound'
                                     AND t.details->>'unwind_of' = src.order_id))
                """, row_id, round(pnl_usd, 4))
