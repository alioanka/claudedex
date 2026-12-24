"""Capital ledger of the DEX engine, in USD.

Derived entirely from booked trades and the open positions, so there is no
second copy of the balance that could drift from the database.
"""

from typing import Callable, Dict, Optional


class Portfolio:
    def __init__(self, initial_balance: float, positions: Dict[str, Dict],
                 block_status: Optional[Callable[[], Dict]] = None):
        self.initial_balance = float(initial_balance)
        self.realised = 0.0
        self._positions = positions
        self._block_status = block_status

    def book(self, net_pnl: float) -> None:
        self.realised += float(net_pnl)

    @property
    def committed(self) -> float:
        return sum(p['entry_value'] for p in self._positions.values())

    @property
    def unrealised(self) -> float:
        return sum(p.get('unrealized_pnl') or 0.0 for p in self._positions.values())

    # Names the dashboard reads.
    @property
    def balance(self) -> float:
        return self.initial_balance + self.realised

    @property
    def available_balance(self) -> float:
        return self.get_available_balance()

    @property
    def total_profit_loss(self) -> float:
        return self.realised

    def get_available_balance(self) -> float:
        return max(0.0, self.balance - self.committed)

    def get_portfolio_value(self) -> float:
        return self.balance + self.unrealised

    def get_block_reason(self) -> Dict:
        return self._block_status() if self._block_status else {}
