"""Hourly portfolio backtester with daily decisions.

No look-ahead by construction: at 00:00 UTC of a day the decision function
receives copies of rows that end with the previous day's last close and the
funding settled strictly before 00:00. Orders fill at the open of the bar
`delay` hours later, after that hour's funding has been charged on the old
position. Positions are then marked every hour.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from modules.trend_desk.core.book import Book, Costs
from modules.trend_desk.core.strategy import Params, target_weights
from research.data import Panel

Decide = Callable[[np.ndarray, np.ndarray, Book], np.ndarray]


@dataclass
class Result:
    returns: pd.Series          # daily, net
    equity: pd.Series           # hourly
    fees: pd.Series             # daily fee + slippage, fraction of equity
    funding: pd.Series          # daily funding received, fraction of equity
    turnover: float             # traded notional per year, multiple of equity
    fills: int
    gross: float                # average gross exposure

    def period(self, start: Optional[str], end: Optional[str]) -> "Result":
        s = slice(start, end)
        return Result(self.returns[s], self.equity[s], self.fees[s], self.funding[s],
                      self.turnover, self.fills, self.gross)

    @property
    def max_drawdown(self) -> float:
        """Measured on hourly marks, not only daily closes."""
        e = self.equity.to_numpy()
        return float((e / np.maximum.accumulate(e) - 1).min()) if len(e) else 0.0


def daily_history(panel: Panel) -> tuple:
    """(row of each 00:00 bar, closes known then, funding settled in the day before)."""
    days = np.flatnonzero(panel.index.hour == 0)
    days = days[days >= 24]
    cum = np.vstack([np.zeros(panel.funding.shape[1]), np.cumsum(panel.funding, axis=0)])
    return days, panel.close[days - 1], cum[days] - cum[days - 24]


def simulate(panel: Panel, decide: Decide, costs: Costs = Costs(), band: float = 0.25,
             start: str = "2022-04-01", delay: int = 0, equity: float = 10_000.0) -> Result:
    days, closes, funding = daily_history(panel)
    begin = int(panel.index.searchsorted(pd.Timestamp(start, tz="UTC")))
    decisions = {int(row) + delay: k for k, row in enumerate(days) if row >= begin}
    book = Book(len(panel.symbols), equity)
    book.mark(panel.open[begin])
    out, cost, fund, gross, fills = [], [], [], [], 0
    for t in range(begin, len(panel.index)):
        book.mark(panel.open[t])
        if t > begin and panel.funding[t].any():
            book.settle_funding(panel.funding[t], panel.open[t])
        k = decisions.get(t)
        if k is not None:
            target = decide(closes[:k + 1].copy(), funding[:k + 1].copy(), book)
            fills += len(book.rebalance(target, costs, band))
            gross.append(np.abs(book.weights()).sum())
        out.append(book.equity)
        cost.append(book.fees + book.slippage)
        fund.append(book.funding)
        if book.equity <= 0:
            raise ValueError("book is bankrupt")
    index = panel.index[begin:]
    eq = pd.Series(out, index)
    # Equity at t includes the trade made at t, so a day runs from its 00:00
    # (before any of its moves) to the next one.
    daily = eq.resample("1D").first()
    base = daily.shift(1)
    flow = lambda x: (pd.Series(x, index).resample("1D").first().diff() / base).shift(-1).dropna()
    years = len(index) / 24 / 365
    return Result((daily / base - 1).shift(-1).dropna(), eq, flow(cost), flow(fund),
                  book.turnover / eq.mean() / years, fills, float(np.mean(gross)))


def run_strategy(panel: Panel, params: Params, **kw) -> Result:
    """Backtest exactly the function the trend_desk module runs."""
    return simulate(panel, lambda c, f, book: target_weights(c[-params.history_days:],
                                                             f[-params.history_days:], params), **kw)


def run_cash_carry(panel: Panel, enter: float = 0.10, slots: int = 5, days: int = 7, **kw) -> Result:
    """Long spot, short perp in the symbols with the richest trailing funding.

    Opens above `enter` annualised, closes when the trailing week turns negative.
    Each unit of notional locks 1.5 units of capital (spot plus margin).
    """
    n = len(panel.symbols)
    both = Panel([s + ":spot" for s in panel.symbols] + panel.symbols, panel.index,
                 np.hstack([panel.spot_open, panel.open]), np.hstack([panel.spot_open, panel.close]),
                 np.hstack([np.zeros_like(panel.funding), panel.funding]))

    def decide(closes, funding, book):
        annual = funding[-days:, n:].mean(0) * 365
        held = book.units[:n] > 0
        keep = held & (annual > 0)
        candidates = np.where(~held & (annual > enter) & np.isfinite(closes[-1, :n]), annual, -np.inf)
        for i in np.argsort(-candidates)[:max(0, slots - int(keep.sum()))]:
            if np.isfinite(candidates[i]):
                keep[i] = True
        w = keep / (1.5 * slots)
        return np.concatenate([w, -w])

    # Spot fee 10 bps and perp fee 5 bps; the legs are equal, so charge the average.
    return simulate(both, decide, costs=Costs(7.5, 2.0), **kw)
