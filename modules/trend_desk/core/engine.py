"""Trend desk loop: mark the paper book, charge funding, rebalance once per UTC day.

The weights come from strategy.target_weights and the accounting from Book, the
same two pieces research/backtest.py uses. There is no order code in this module.
"""
import asyncio
import copy
import logging
import time
from typing import Dict, List, Optional

import numpy as np

from modules.trend_desk.core.book import Book
from modules.trend_desk.core.data import DAY
from modules.trend_desk.core.settings import Settings, parse
from modules.trend_desk.core.store import FillRow, Position, State, Store
from modules.trend_desk.core.strategy import target_weights

logger = logging.getLogger("TrendDeskModule.Engine")

# A held symbol without data blocks the decision this long, then it is closed at its last mark.
MAX_BLOCKED_DAYS = 3


def reduce_only(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Targets that only shrink positions: what pause and kill switch still allow."""
    same_side = np.sign(target) == np.sign(current)
    return np.where(same_side, np.sign(current) * np.minimum(np.abs(target), np.abs(current)), 0.0)


def apply_fill(pos: Position, units: float, price: float) -> float:
    """Update average entry, return the price PnL of the part that was closed."""
    before, after = pos.units, pos.units + units
    closed = 0.0
    if before * units < 0:
        closed = min(abs(units), abs(before)) * np.sign(before)
    realized = float(closed * (price - pos.avg_price))
    if abs(after) < 1e-12:
        pos.units, pos.avg_price = 0.0, 0.0
    else:
        if before * after <= 0:                       # opened or flipped
            pos.avg_price = price
        elif before * units > 0:                      # increased
            pos.avg_price = (before * pos.avg_price + units * price) / after
        pos.units = after
    return realized


class TrendDeskEngine:
    def __init__(self, store: Store, market):
        self.store = store
        self.market = market
        self.settings: Settings = parse({})
        self.state: Optional[State] = None
        self.running = False
        self.stats: Dict[str, object] = {"cycles": 0, "last_cycle_at": None, "last_error": None,
                                         "last_decision": None, "waiting_for": None}

    async def step(self, now: float, entries_allowed: bool = True) -> None:
        cfg = self.settings = parse(await self.store.settings())
        # Work on a copy, so a step that fails half way leaves no trace.
        st = copy.deepcopy(self.state) or await self.store.load() or State(
            cfg.capital, cfg.capital, cfg.capital, int(now * 1000))
        held = [s for s, p in st.positions.items() if p.units]
        symbols = list(dict.fromkeys([*cfg.symbols, *held]))
        prices = await self.market.prices(symbols)
        if not prices:
            raise RuntimeError("no prices from Bybit or Binance")

        book = Book(len(symbols), st.equity)
        px = np.array([prices.get(s, np.nan) for s in symbols])
        for i, s in enumerate(symbols):
            p = st.positions.setdefault(s, Position())
            book.units[i], book.last[i] = p.units, p.last_price or np.nan
        book.mark(px)

        until = int(now * 1000)
        if held:
            settled = await self.market.settlements(held, st.funding_through_ms, until)
            if settled is not None:
                rates = np.array([sum(r for _, r in settled.get(s, ())) for s in symbols])
                book.settle_funding(rates, book.last)
                st.funding_through_ms = until
        else:
            st.funding_through_ms = until

        fills, details = [], None
        today = int(now // DAY)
        if st.decided_day < today:
            fills, details = await self._decide(book, st, symbols, held, today, until, prices, entries_allowed)

        for i, s in enumerate(symbols):
            st.positions[s].last_price = float(np.nan_to_num(book.last[i]))
        st.equity = book.equity
        st.peak = max(st.peak, book.equity)
        st.fees += book.fees
        st.slippage += book.slippage
        st.funding += book.funding
        self.state = None       # a failed save may still have committed: reload then
        await self.store.save(st, now, fills, details)
        self.state = st

    async def _decide(self, book: Book, st: State, symbols: List[str], held: List[str], today: int, until: int,
                      prices: Dict[str, float], entries_allowed: bool):
        p, cfg = self.settings.params, self.settings
        history = await self.market.history(list(cfg.symbols), today, p.history_days, p.carry_lookback)
        history = {s: h for s, h in history.items() if s in prices}
        lost = [s for s in held if s in cfg.symbols and s not in history]
        overdue = st.decided_day > 0 and today - st.decided_day > MAX_BLOCKED_DAYS
        # Trading now would charge the unsettled funding to the new position.
        unsettled = st.funding_through_ms < until
        if len(history) < p.min_universe or ((lost or unsettled) and not overdue):
            # Zero weights here would mean "no data", not "no view": never liquidate on that.
            self.stats["waiting_for"] = f"{len(history)}/{len(cfg.symbols)} symbols complete, held without data: {lost}, funding settled: {not unsettled}"
            logger.warning("Decision postponed: %s", self.stats["waiting_for"])
            return [], None
        self.stats["waiting_for"] = None
        if lost:
            logger.error("Closing %s at the last known price: no data for %d days", lost, today - st.decided_day)

        nan_c, nan_f = [np.nan] * p.history_days, [np.nan] * p.carry_lookback
        closes = np.array([history.get(s, (nan_c, nan_f))[0] for s in symbols]).T
        funding = np.array([history.get(s, (nan_c, nan_f))[1] for s in symbols]).T
        target = target_weights(closes, funding, p)
        if not entries_allowed:
            target = reduce_only(target, book.weights())
        fills = [FillRow(symbols[f.index], f.units, f.price, f.fee, f.slippage,
                         apply_fill(st.positions[symbols[f.index]], f.units, float(book.last[f.index])),
                         float(target[f.index]))
                 for f in book.rebalance(target, cfg.costs, cfg.band)]
        st.decided_day = today
        details = {"day": time.strftime("%Y-%m-%d", time.gmtime(today * DAY)), "symbols": len(history),
                   "sleeves": list(p.sleeves), "entries_allowed": entries_allowed, "fills": len(fills),
                   "weights": {s: round(float(w), 4) for s, w in zip(symbols, target) if w}}
        self.stats["last_decision"] = details
        logger.info("Decision %s: %d symbols, %d paper fills, gross %.2f, net %+.2f, equity $%.2f%s",
                    details["day"], len(history), len(fills), np.abs(target).sum(), target.sum(), book.equity,
                    "" if entries_allowed else " (reductions only)")
        return fills, details

    async def run(self) -> None:
        from core.dry_run import is_global_kill_switch, is_module_paused
        self.running = True
        try:
            while True:
                try:
                    now = time.time()
                    await self.step(now, not (is_global_kill_switch() or is_module_paused("trend_desk")))
                    self.stats.update(cycles=self.stats["cycles"] + 1, last_error=None,
                                      last_cycle_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)))
                except Exception as e:
                    self.stats["last_error"] = f"{type(e).__name__}: {e}"
                    logger.error("Cycle failed, retrying: %s", self.stats["last_error"])
                await asyncio.sleep(self.settings.poll_interval_s)
        finally:
            self.running = False

    def status(self) -> dict:
        out = {"module": "trend_desk", "status": "running" if self.running else "stopped", "simulated": True,
               "live_path": "not implemented", **self.stats}
        st = self.state
        if st is not None:
            out.update(equity=round(st.equity, 2), return_pct=round(100 * (st.equity / st.start_equity - 1), 3),
                       drawdown_pct=round(100 * (st.equity / st.peak - 1), 3), fees_usd=round(st.fees, 2),
                       slippage_usd=round(st.slippage, 2), funding_usd=round(st.funding, 2),
                       positions={s: round(p.units * p.last_price, 2) for s, p in st.positions.items() if p.units})
        return out
