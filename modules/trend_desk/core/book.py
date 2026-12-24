"""Paper perp book with full costs. Shared by the backtest and the engine."""
from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass(frozen=True)
class Costs:
    taker_fee_bps: float = 5.0
    slippage_bps: float = 2.0


@dataclass(frozen=True)
class Fill:
    index: int
    units: float
    price: float      # after slippage
    fee: float
    slippage: float


class Book:
    """Equity in USD; `units` are signed contracts marked at `last`."""

    def __init__(self, n: int, equity: float):
        self.equity = float(equity)
        self.units = np.zeros(n)
        self.last = np.full(n, np.nan)
        self.fees = self.slippage = self.funding = self.turnover = 0.0

    def mark(self, prices: np.ndarray) -> float:
        """Move equity to `prices`. A missing price leaves that symbol at its last mark."""
        prices = np.where(np.isfinite(prices) & (prices > 0), prices, self.last)
        move = self.units * (prices - self.last)
        self.equity += float(np.nansum(move))
        self.last = prices
        return self.equity

    def settle_funding(self, rates: np.ndarray, prices: np.ndarray) -> float:
        """Longs pay a positive rate, shorts receive it."""
        paid = float(np.nansum(self.units * prices * np.nan_to_num(rates)))
        self.equity -= paid
        self.funding -= paid
        return -paid

    def weights(self) -> np.ndarray:
        if self.equity <= 0:
            return np.zeros_like(self.units)
        return np.where(self.units == 0, 0.0, self.units * np.nan_to_num(self.last)) / self.equity

    def rebalance(self, target: np.ndarray, costs: Costs, band: float = 0.0,
                  tradable: np.ndarray = None) -> List[Fill]:
        """Trade towards `target` weights at the last marks.

        A change smaller than `band` x the average target size is skipped;
        a target of zero is always executed so exits are never held back.
        """
        if self.equity <= 0:
            target = np.zeros_like(target)
        equity, current = self.equity, self.weights()
        held = np.abs(target[target != 0])
        floor = band * float(held.mean()) if held.size else 0.0
        fills = []
        for i in np.flatnonzero(target != current):
            price = self.last[i]
            if not np.isfinite(price) or price <= 0 or (tradable is not None and not tradable[i]):
                continue
            if target[i] != 0 and abs(target[i] - current[i]) < floor:
                continue
            delta = -self.units[i] if target[i] == 0 else target[i] * equity / price - self.units[i]
            notional = abs(delta) * price
            slip = notional * costs.slippage_bps / 1e4
            fee = notional * costs.taker_fee_bps / 1e4
            self.units[i] = 0.0 if target[i] == 0 else self.units[i] + delta
            self.equity -= fee + slip
            self.fees += fee
            self.slippage += slip
            self.turnover += notional
            fills.append(Fill(int(i), float(delta),
                              float(price * (1 + np.sign(delta) * costs.slippage_bps / 1e4)),
                              float(fee), float(slip)))
        return fills
