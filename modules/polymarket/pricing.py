"""Order-book arithmetic for Polymarket: taker fees, depth, basket edges. Pure."""

from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

Level = Tuple[float, float]  # (price, size in shares)

class Fee(NamedTuple):
    rate: float = 0.0
    exponent: float = 1.0

    def per_share(self, price: float) -> float:
        """Taker fee in USD per share: rate * (p * (1 - p)) ^ exponent."""
        if self.rate <= 0.0:
            return 0.0
        return self.rate * max(price * (1.0 - price), 0.0) ** self.exponent


# Highest published rate: for a fee-charging market with no readable schedule.
FALLBACK_FEE = Fee(0.05, 1.0)


class Leg(NamedTuple):
    market_id: str
    outcome: str  # YES / NO
    token_id: str
    asks: Sequence[Level]  # ascending price
    fee: Fee = Fee()
    question: str = ""


def parse_levels(raw: Any, *, descending: bool) -> List[Level]:
    """CLOB [{'price': '0.4', 'size': '10'}, ...] -> sorted (price, size)."""
    out: List[Level] = []
    for lvl in raw if isinstance(raw, list) else []:
        try:
            price, size = float(lvl["price"]), float(lvl["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0.0 < price < 1.0 and size > 0.0:
            out.append((price, size))
    out.sort(reverse=descending)
    return out


def size_basket(legs: Sequence[Leg], payoff: float, *, max_cost_usd: float,
                min_edge_bps: float) -> Optional[Dict[str, Any]]:
    """Largest equal-share basket whose LAST share still earns min_edge_bps.

    Every leg is bought by lifting real asks, fees included. `payoff` is the
    guaranteed USD value of one share of each leg. Also returns the top-of-book
    edge (`best_edge_bps`), with shares = 0 when nothing clears the bar.
    None when a leg has no asks.
    """
    if not legs or payoff <= 0.0 or any(not leg.asks for leg in legs):
        return None
    idx = [0] * len(legs)
    left = [leg.asks[0][1] for leg in legs]
    spent = [0.0] * len(legs)
    fees = [0.0] * len(legs)
    limit = [0.0] * len(legs)
    shares = 0.0
    best_edge: Optional[float] = None
    while True:
        prices = [leg.asks[i][0] for leg, i in zip(legs, idx)]
        unit_fees = [leg.fee.per_share(p) for leg, p in zip(legs, prices)]
        unit_cost = sum(prices) + sum(unit_fees)
        edge_bps = (payoff - unit_cost) / unit_cost * 10000.0
        if best_edge is None:
            best_edge = edge_bps
        budget = max_cost_usd - sum(spent) - sum(fees)
        if edge_bps < min_edge_bps or budget <= 1e-9:
            break
        step = min(min(left), budget / unit_cost)
        shares += step
        for i, price in enumerate(prices):
            spent[i] += step * price
            fees[i] += step * unit_fees[i]
            limit[i] = price
            left[i] -= step
            if left[i] <= 1e-9:
                idx[i] += 1
        if any(i >= len(leg.asks) for i, leg in zip(idx, legs)):
            break
        left = [leg.asks[i][1] if rem <= 1e-9 else rem
                for leg, i, rem in zip(legs, idx, left)]
    cost = sum(spent) + sum(fees)
    return {
        "best_edge_bps": best_edge,
        "shares": shares,
        "cost_usd": cost,
        "fees_usd": sum(fees),
        "profit_usd": shares * payoff - cost,
        "edge_bps": (shares * payoff - cost) / cost * 10000.0 if cost else 0.0,
        "legs": [
            {"market_id": leg.market_id, "outcome": leg.outcome,
             "token_id": leg.token_id, "shares": round(shares, 4),
             "price": round(spent[i] / shares, 6) if shares else None,
             "limit_price": limit[i], "fee_usd": round(fees[i], 6)}
            for i, leg in enumerate(legs)
        ],
    }


def settle_legs(legs: Sequence[Dict[str, Any]],
                final_yes: Dict[str, float]) -> Optional[float]:
    """Realized PnL of bought legs once every market resolved, else None."""
    pnl = 0.0
    for leg in legs:
        yes = final_yes.get(str(leg["market_id"]))
        if yes is None:
            return None
        value = yes if leg["outcome"] == "YES" else 1.0 - yes
        shares = float(leg["shares"])
        pnl += shares * (value - float(leg["price"])) - float(leg.get("fee_usd") or 0.0)
    return pnl


def net_direction_return(direction: Optional[str], entry_bid: Optional[float],
                         entry_ask: Optional[float], exit_bid: Optional[float],
                         exit_ask: Optional[float], fee: Fee) -> Optional[float]:
    """Taker round trip in probability points x100: buy the signalled side at
    its ask, sell at its bid, fee both times. None when a quote is missing.
    The NO book mirrors the YES book: ask_no = 1 - bid_yes."""
    if direction == "YES":
        buy, sell = entry_ask, exit_bid
    elif direction == "NO":
        buy = None if entry_bid is None else 1.0 - entry_bid
        sell = None if exit_ask is None else 1.0 - exit_ask
    else:
        return None
    if buy is None or sell is None:
        return None
    return round((sell - buy - fee.per_share(buy) - fee.per_share(sell)) * 100.0, 4)
