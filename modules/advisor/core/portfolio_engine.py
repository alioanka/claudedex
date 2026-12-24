"""
AdvisorPortfolioEngine: life cycle of simulated positions. ADVICE-ONLY.

advisor_sim_positions is the only source of truth: the dashboard can close a
simulation too, so nothing is cached here. db_pool=None keeps the positions in
memory for tests.

PnL is what a small investor would have kept, in USD:
  - cost_bps (sim_cost_bps_<market>, round trip) is charged on every mark;
  - TRY-priced markets are converted at USDTRY of entry and of the mark;
  - a target fills at the target price, a stop at the observed price;
  - a position that expires without a recent price gets no PnL at all.
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

from modules.advisor.core.models import (
    AdviceResult,
    Direction,
    Horizon,
    Market,
    SimPosition,
    derive_channel,
)

logger = logging.getLogger("advisor.portfolio_engine")

_HORIZON_DAYS = {Horizon.SHORT: 7, Horizon.MID: 90, Horizon.LONG: 90}
_COST_BPS = {
    Market.CRYPTO: 20.0, Market.US_EQUITIES: 10.0, Market.BIST: 40.0,
    Market.FX: 6.0, Market.MIDAS_FUNDS: 0.0,
}
TRY_MARKETS = (Market.BIST, Market.MIDAS_FUNDS)
_USDTRY_MAX_AGE_S = 86400.0
_LAST_MARK_MAX_AGE = timedelta(days=4)  # a long weekend

PriceFetcher = Callable[[str, str], Awaitable[Optional[float]]]


def _valid(price: Optional[float]) -> bool:
    return price is not None and math.isfinite(price) and price > 0


def can_simulate(result: AdviceResult) -> bool:
    """NEUTRAL advice has no position, and fund units cannot be sold short."""
    if result.direction == Direction.NEUTRAL:
        return False
    return not (result.market == Market.MIDAS_FUNDS and result.direction == Direction.SHORT)


def sim_pnl_pct(sim: SimPosition, price: float, usdtry: Optional[float]) -> float:
    """Net return in percent of the USD notional."""
    move = price / sim.entry_price
    fx = sim.entry_fx / usdtry if sim.entry_fx else 1.0
    if sim.direction == Direction.LONG:
        gross = move * fx - 1.0
    else:
        gross = (1.0 - move) * fx
    return (gross - (sim.cost_bps or 0.0) / 10_000.0) * 100.0


class AdvisorPortfolioEngine:
    """`usdtry` returns the current USDTRY rate; without it no TRY-priced
    position is opened."""

    def __init__(self, db_pool=None, config: Optional[dict] = None,
                 usdtry: Optional[Callable[[], Awaitable[Optional[float]]]] = None):
        self.db_pool = db_pool
        self.config = config or {}
        self._usdtry_source = usdtry
        self._usdtry: Tuple[float, Optional[float]] = (0.0, None)  # (time, rate)
        self._memory: Dict[int, SimPosition] = {}  # only without a database

    def _number(self, key: str, default: float) -> float:
        try:
            value = float(self.config.get(key, default))
        except (TypeError, ValueError):
            return default
        return value if math.isfinite(value) and value >= 0 else default

    async def _rate(self) -> Optional[float]:
        """USDTRY now, or the last one seen within a day."""
        rate = await self._usdtry_source() if self._usdtry_source else None
        if _valid(rate):
            self._usdtry = (time.monotonic(), rate)
            return rate
        seen, last = self._usdtry
        return last if last and time.monotonic() - seen < _USDTRY_MAX_AGE_S else None

    async def open_sim_position(self, result: AdviceResult) -> Optional[int]:
        """Open a simulation from advice. Returns its id, or None when there is
        nothing to open or the same (symbol, horizon, channel) is already open."""
        if not can_simulate(result):
            return None
        band = [p for p in (result.entry_low, result.entry_high) if p is not None]
        entry_price = sum(band) / len(band) if band else None
        if not _valid(entry_price):
            logger.warning("[portfolio] no usable entry price for %s", result.symbol)
            return None
        usdtry = await self._rate() if result.market in TRY_MARKETS else None
        if result.market in TRY_MARKETS and usdtry is None:
            logger.warning("[portfolio] no USDTRY rate, not opening %s", result.symbol)
            return None

        days = self._number(f"sim_horizon_days_{result.horizon.value}",
                            _HORIZON_DAYS[result.horizon])
        sim = SimPosition(
            symbol=result.symbol,
            market=result.market,
            direction=result.direction,
            horizon=result.horizon,
            entry_price=entry_price,
            target_price=result.target_price,
            stop_price=result.stop_price,
            notional_usd=result.sim_amount_usd,
            advice_id=result.extra.get("advice_id"),
            channel=derive_channel(
                result.market,
                origin=str(result.extra.get("origin", "watchlist")),
                kap_driven=bool(result.extra.get("kap_driven", False))),
            opened_at=datetime.now(timezone.utc),
            horizon_end_date=datetime.now(timezone.utc) + timedelta(days=days),
            cost_bps=self._number(f"sim_cost_bps_{result.market.value}",
                                  _COST_BPS[result.market]),
            entry_fx=usdtry,
        )
        sim_id = await self._insert(sim)
        if sim_id is not None:
            logger.info(
                "[portfolio] Opened sim #%d: %s %s @ %.6g notional=$%.2f channel=%s until %s",
                sim_id, sim.direction.value, sim.symbol, sim.entry_price,
                sim.notional_usd, sim.channel, sim.horizon_end_date.date())
        return sim_id

    async def _insert(self, sim: SimPosition) -> Optional[int]:
        if self.db_pool is None:
            key = (sim.symbol, sim.horizon, sim.channel)
            if any(key == (s.symbol, s.horizon, s.channel) for s in await self.list_open_sims()):
                return None
            sim.id = len(self._memory) + 1
            self._memory[sim.id] = sim
            return sim.id
        try:
            # The unique index on open positions makes this safe against the
            # KAP worker opening the same one at the same time.
            return await self.db_pool.fetchval(
                """
                INSERT INTO advisor_sim_positions
                  (advice_id, symbol, market, direction, horizon,
                   entry_price, target_price, stop_price, notional_usd,
                   horizon_end_date, channel, cost_bps, entry_fx)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
                ON CONFLICT DO NOTHING
                RETURNING id
                """,
                sim.advice_id, sim.symbol, sim.market.value, sim.direction.value,
                sim.horizon.value, sim.entry_price, sim.target_price, sim.stop_price,
                sim.notional_usd, sim.horizon_end_date, sim.channel, sim.cost_bps,
                sim.entry_fx)
        except Exception as exc:
            logger.error("[portfolio] could not open sim for %s: %s", sim.symbol, exc)
            return None

    async def update_open_sims(self, price_fetcher: PriceFetcher) -> dict:
        """Mark every open position and close those at target, stop or horizon
        end. Returns counts: open, marked, closed."""
        sims = await self.list_open_sims()
        usdtry = await self._rate() if any(s.entry_fx for s in sims) else None
        prices: Dict[tuple, Optional[float]] = {}  # horizons share a symbol
        now = datetime.now(timezone.utc)
        marked = closed = 0
        for sim in sims:
            key = (sim.symbol, sim.market.value)
            if key not in prices:
                try:
                    prices[key] = await price_fetcher(*key)
                except Exception as exc:
                    logger.warning("[portfolio] no price for %s: %s", sim.symbol, exc)
                    prices[key] = None
            price = prices[key]
            usable = _valid(price) and (sim.entry_fx is None or usdtry is not None)
            reason, exit_price = self._exit(sim, price) if usable else (None, None)
            expired = sim.horizon_end_date is not None and now >= sim.horizon_end_date
            if reason is None and expired:
                reason, exit_price = "expired", price
            if reason is None:
                if usable:
                    await self._mark(sim, price, sim_pnl_pct(sim, price, usdtry))
                    marked += 1
                continue
            if usable:
                pnl_pct = sim_pnl_pct(sim, exit_price, usdtry)
            elif sim.updated_at is not None and now - sim.updated_at < _LAST_MARK_MAX_AGE \
                    and _valid(sim.current_price) and sim.pnl_pct is not None:
                exit_price, pnl_pct = sim.current_price, sim.pnl_pct
            else:
                reason, exit_price, pnl_pct = "expired_no_price", None, None
            await self._close(sim, exit_price, pnl_pct, reason)
            closed += 1
        if sims:
            logger.info("[portfolio] sims: %d open, %d marked, %d closed",
                        len(sims) - closed, marked, closed)
        return {"open": len(sims) - closed, "marked": marked, "closed": closed}

    def _exit(self, sim: SimPosition, price: float) -> tuple:
        """(reason, fill price) when the price reached target or stop."""
        side = 1 if sim.direction == Direction.LONG else -1
        if sim.target_price and side * (price - sim.target_price) >= 0:
            policy = str(self.config.get("sim_target_fill_policy", "target")).lower()
            return "target_hit", price if policy == "market" else sim.target_price
        if sim.stop_price and side * (price - sim.stop_price) <= 0:
            return "stop_hit", price
        return None, None

    async def _mark(self, sim: SimPosition, price: float, pnl_pct: float) -> None:
        sim.current_price, sim.pnl_pct = price, pnl_pct
        sim.pnl_usd = sim.notional_usd * pnl_pct / 100
        sim.updated_at = datetime.now(timezone.utc)
        if self.db_pool is not None:
            await self.db_pool.execute(
                """
                UPDATE advisor_sim_positions
                SET current_price=$1, pnl_pct=$2, pnl_usd=$3, updated_at=NOW()
                WHERE id=$4 AND status='open'
                """,
                price, pnl_pct, sim.pnl_usd, sim.id)

    async def _close(self, sim: SimPosition, price: Optional[float],
                     pnl_pct: Optional[float], reason: str) -> None:
        sim.exit_price, sim.pnl_pct = price, pnl_pct
        sim.pnl_usd = None if pnl_pct is None else sim.notional_usd * pnl_pct / 100
        sim.status, sim.closed_at = "closed", datetime.now(timezone.utc)
        if self.db_pool is not None:
            await self.db_pool.execute(
                """
                UPDATE advisor_sim_positions
                SET exit_price=$1, current_price=COALESCE($1, current_price),
                    pnl_pct=$2, pnl_usd=$3, close_reason=$4,
                    status='closed', closed_at=NOW(), updated_at=NOW()
                WHERE id=$5 AND status='open'
                """,
                price, pnl_pct, sim.pnl_usd, reason, sim.id)
        logger.info("[portfolio] Closed sim #%s: %s %s pnl=%s reason=%s",
                    sim.id, sim.direction.value, sim.symbol,
                    "unknown" if pnl_pct is None else f"{pnl_pct:+.2f}%", reason)

    async def list_open_sims(self) -> List[SimPosition]:
        """All open simulations. Raises when the database cannot be read: an
        empty answer would let the caller open positions past the cap."""
        if self.db_pool is None:
            return [s for s in self._memory.values() if s.status == "open"]
        rows = await self.db_pool.fetch(
            "SELECT * FROM advisor_sim_positions WHERE status='open' ORDER BY id")
        return [_row_to_sim(r) for r in rows]

    async def count_open_sims_by_channel(self) -> Dict[str, int]:
        """Open positions per capped bucket: a market value, 'gems' or 'kap'."""
        counts: Dict[str, int] = {}
        for sim in await self.list_open_sims():
            channel = sim.channel or derive_channel(sim.market)
            counts[channel] = counts.get(channel, 0) + 1
        return counts


def _row_to_sim(row) -> SimPosition:
    def number(key: str) -> Optional[float]:
        return None if row[key] is None else float(row[key])

    market = Market(row["market"])
    cost = number("cost_bps")
    return SimPosition(
        id=row["id"],
        symbol=row["symbol"],
        market=market,
        direction=Direction(row["direction"]),
        horizon=Horizon(row["horizon"]),
        entry_price=float(row["entry_price"]),
        target_price=number("target_price"),
        stop_price=number("stop_price"),
        notional_usd=float(row["notional_usd"]),
        advice_id=row["advice_id"],
        channel=row["channel"],
        opened_at=row["opened_at"],
        closed_at=row["closed_at"],
        updated_at=row["updated_at"],
        current_price=number("current_price"),
        horizon_end_date=row["horizon_end_date"],
        exit_price=number("exit_price"),
        pnl_pct=number("pnl_pct"),
        pnl_usd=number("pnl_usd"),
        status=row["status"],
        cost_bps=_COST_BPS[market] if cost is None else cost,
        entry_fx=number("entry_fx"),
    )
