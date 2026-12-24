"""Polymarket shadow strategies: pure functions, no I/O, no side effects.

(a) detect_risk_free_arb: YES + NO at live CLOB asks, fees and depth included.
(b) detect_neg_risk_baskets: the same idea across the outcomes of one event.
(c) score_momentum: large short-window price moves and brand-new markets.
    Advice only, never traded.

Self-test (offline): python -m modules.polymarket.strategies
"""

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from modules.polymarket.pricing import Fee, Leg, size_basket

MarketDict = Dict[str, Any]
Books = Dict[str, Dict[str, Any]]  # token_id -> {"bids", "asks"}
MAX_BASKET_LEGS = 40

# Markets priced this close to resolution are dead books, not signals
# (yes=0.9995 "arb"/"momentum" is noise; see wave-F5 BUG-5).
NEAR_RESOLUTION_MIN = 0.02
NEAR_RESOLUTION_MAX = 0.98


def parse_iso_ts(value: Any) -> Optional[float]:
    """ISO-8601 string (Gamma createdAt/startDate) -> epoch seconds, or None."""
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (ValueError, TypeError):
        return None


def _leg(m: MarketDict, outcome: str, books: Books) -> Optional[Leg]:
    token = m.get("yes_token_id" if outcome == "YES" else "no_token_id")
    book = books.get(token or "")
    if not book or not book["asks"] or not m.get("accepting_orders", True):
        return None
    return Leg(m["market_id"], outcome, token, book["asks"], m.get("fee") or Fee())


def _signal(signal_type: str, market_id: str, question: str, basket: Dict[str, Any],
            haircut_bps: float, **details: Any) -> Dict[str, Any]:
    edge_bps = round(basket["edge_bps"] - haircut_bps, 2)
    return {
        "signal_type": signal_type, "market_id": market_id, "question": question,
        "direction": "BOTH", "yes_price": None, "no_price": None,
        "edge_bps": edge_bps, "score": round(min(edge_bps / 1000.0, 1.0), 3),
        "details": {
            "price_source": "clob_asks",
            "shares": round(basket["shares"], 4),
            "cost_usd": round(basket["cost_usd"], 4),
            "fees_usd": round(basket["fees_usd"], 4),
            "locked_profit_usd": round(basket["profit_usd"], 4),
            "top_of_book_edge_bps": round(basket["best_edge_bps"], 2),
            "fee_gas_buffer_bps": haircut_bps,
            "legs": basket["legs"], **details,
        },
    }


def arb_candidates(markets: List[MarketDict], min_liquidity_usd: float) -> List[MarketDict]:
    """Markets whose books are worth fetching for the YES+NO check."""
    return [m for m in markets
            if m.get("yes_token_id") and m.get("no_token_id")
            and (m.get("liquidity") or 0.0) >= max(min_liquidity_usd, 1e-9)
            and (m.get("volume_24h") or 0.0) > 0.0]


def detect_risk_free_arb(
    markets: List[MarketDict],
    books: Books,
    *,
    size_usd: float = 50.0,
    min_edge_bps: float = 100.0,
    fee_gas_buffer_bps: float = 100.0,
    max_edge_bps: float = 500.0,
) -> Tuple[List[Dict[str, Any]], Optional[float]]:
    """YES + NO bought at real asks, fees included, for less than the $1 they
    redeem. Returns (signals best first, best top-of-book edge seen in bps).

    The two books mirror each other (a YES bid is a NO ask), so this only
    exists for moments; the second value shows how far away the market is.
    An edge above max_edge_bps is a dead book, not free money.
    """
    signals: List[Dict[str, Any]] = []
    best: Optional[float] = None
    for m in markets:
        legs = [_leg(m, side, books) for side in ("YES", "NO")]
        if None in legs:
            continue
        basket = size_basket(legs, 1.0, max_cost_usd=size_usd,
                             min_edge_bps=min_edge_bps + fee_gas_buffer_bps)
        if basket is None:
            continue
        if best is None or basket["best_edge_bps"] > best:
            best = basket["best_edge_bps"]
        if basket["best_edge_bps"] > max_edge_bps \
                or basket["shares"] < m.get("min_shares", 5.0):
            continue
        yes_book = books[m["yes_token_id"]]
        sig = _signal(
            "risk_free_arb", m["market_id"], m.get("question", ""), basket,
            fee_gas_buffer_bps, end_date=m.get("end_date"),
            tick_size=m.get("tick_size"), neg_risk=m.get("neg_risk", False),
            best_bid=yes_book["bids"][0][0] if yes_book["bids"] else None)
        sig["yes_price"], sig["no_price"] = (leg["price"] for leg in basket["legs"])
        signals.append(sig)
    signals.sort(key=lambda s: s["edge_bps"], reverse=True)
    return signals, best


def detect_neg_risk_baskets(
    events: List[Dict[str, Any]],
    books: Books,
    *,
    size_usd: float = 50.0,
    min_edge_bps: float = 100.0,
    fee_gas_buffer_bps: float = 100.0,
    max_edge_bps: float = 500.0,
) -> Tuple[List[Dict[str, Any]], Optional[float]]:
    """Multi-outcome baskets where at most one market can resolve YES.

    NO basket: k NO shares pay at least k - 1. Holds for any subset.
    YES basket: one YES share of every outcome pays 1. Only when the listed
    outcomes are complete. Capital is locked until the event resolves.
    """
    signals: List[Dict[str, Any]] = []
    best: Optional[float] = None
    for event in events:
        open_markets = [m for m in event["markets"] if not m["closed"]]
        min_shares = max((m["min_shares"] for m in open_markets), default=5.0)
        options: List[Tuple[str, List[Leg], float]] = []
        no_legs = [leg for leg in (_leg(m, "NO", books) for m in open_markets) if leg]
        # Each leg adds 1 - ask - fee toward the $1 that one losing leg costs.
        no_legs.sort(key=lambda leg: leg.asks[0][0] + leg.fee.per_share(leg.asks[0][0]))
        no_legs = no_legs[:MAX_BASKET_LEGS]
        options += [("neg_risk_no_basket", no_legs[:k], k - 1.0)
                    for k in range(2, len(no_legs) + 1)]
        yes_legs = [_leg(m, "YES", books) for m in event["markets"]]
        if event["complete"] and len(yes_legs) >= 2 and None not in yes_legs:
            options.append(("neg_risk_yes_basket", yes_legs, 1.0))
        chosen = None
        for kind, legs, payoff in options:
            basket = size_basket(legs, payoff, max_cost_usd=size_usd,
                                 min_edge_bps=min_edge_bps + fee_gas_buffer_bps)
            if basket is None:
                continue
            if best is None or basket["best_edge_bps"] > best:
                best = basket["best_edge_bps"]
            if basket["best_edge_bps"] > max_edge_bps or basket["shares"] < min_shares:
                continue
            if chosen is None or basket["profit_usd"] > chosen[1]["profit_usd"]:
                chosen = (kind, basket)
        if chosen:
            signals.append(_signal(chosen[0], f"event:{event['id']}", event["title"],
                                   chosen[1], fee_gas_buffer_bps,
                                   end_date=event.get("end_date")))
    signals.sort(key=lambda s: s["edge_bps"], reverse=True)
    return signals, best


def _quote_details(m: MarketDict) -> Dict[str, Any]:
    """What a taker would pay now; the outcome scorecard nets it off."""
    fee = m.get("fee") or Fee()
    return {"best_bid": m.get("best_bid"), "best_ask": m.get("best_ask"),
            "fee_rate": fee.rate, "fee_exponent": fee.exponent}


def score_momentum(
    markets: List[MarketDict],
    prev_yes_prices: Dict[str, float],
    prev_seen_at: Optional[float] = None,
    *,
    min_liquidity_usd: float = 10000.0,
    min_volume_24h_usd: float = 5000.0,
    min_move_frac: float = 0.05,
    min_score: float = 0.3,
    exclude_categories: Optional[Set[str]] = None,
    new_market_max_age_hours: float = 24.0,
    now: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Directional ADVICE signals from short-window YES-price moves + new markets.

    Transparent score in [0, 1), asymptotic — a score of exactly 1.0 is
    impossible, so scores rank (wave-F5 BUG-4: the old clamped formula pinned
    70.6% of signals at 1.0):
        move_ratio  = |delta| / min_move_frac          (>= 1 by the gate)
        move_term   = move_ratio / (move_ratio + 1)    (0.5 at threshold)
        vol_ratio   = volume_24h / min_volume_24h_usd  (>= 1 by the gate)
        volume_term = vol_ratio / (vol_ratio + 4)      (0.2 at threshold)
        score       = 0.7 * move_term + 0.3 * volume_term
    'new_market' (score = 0.3 + 0.6 * volume_term) is only emitted for
    markets whose Gamma created_at is younger than new_market_max_age_hours —
    an old market re-entering the volume window is NOT new (BUG-5).
    Near-resolution markets (yes outside [0.02, 0.98]) never signal.
    exclude_categories drops whole categories (e.g. in-play sports noise).
    """
    now = now if now is not None else time.time()
    window_s = (now - prev_seen_at) if prev_seen_at else None
    excluded = {c.lower() for c in (exclude_categories or set())}
    signals: List[Dict[str, Any]] = []
    for m in markets:
        yes = m.get("yes_price")
        if yes is None:
            continue
        if yes < NEAR_RESOLUTION_MIN or yes > NEAR_RESOLUTION_MAX:
            continue  # effectively resolved — advice on a 0.9995 book is noise
        if excluded and str(m.get("category", "")).lower() in excluded:
            continue
        liquidity = m.get("liquidity") or 0.0
        volume = m.get("volume_24h") or 0.0
        if liquidity < min_liquidity_usd or volume < min_volume_24h_usd:
            continue
        vol_ratio = volume / max(min_volume_24h_usd, 1e-9)
        volume_term = vol_ratio / (vol_ratio + 4.0)
        prev = prev_yes_prices.get(m["market_id"])
        if prev is None:
            if not prev_yes_prices:
                continue  # first poll ever: everything is "new", skip the wave
            created_ts = parse_iso_ts(m.get("created_at"))
            if created_ts is None:
                continue  # cannot verify it is actually new — do not mislabel
            age_hours = (now - created_ts) / 3600.0
            if age_hours > new_market_max_age_hours:
                continue  # old market re-entering the volume window, not new
            score = round(0.3 + 0.6 * volume_term, 3)
            if score < min_score:
                continue
            signals.append(
                {
                    "signal_type": "new_market",
                    "market_id": m["market_id"],
                    "question": m.get("question", ""),
                    "direction": "WATCH",
                    "yes_price": yes,
                    "no_price": m.get("no_price"),
                    "edge_bps": None,
                    "score": score,
                    "details": {
                        "liquidity": liquidity,
                        "volume_24h": volume,
                        "volume_term": round(volume_term, 3),
                        "age_hours": round(age_hours, 2),
                        **_quote_details(m),
                        "category": m.get("category", ""),
                    },
                }
            )
            continue
        delta = yes - prev
        if abs(delta) < min_move_frac:
            continue
        move_ratio = abs(delta) / max(min_move_frac, 1e-9)
        move_term = move_ratio / (move_ratio + 1.0)
        score = round(0.7 * move_term + 0.3 * volume_term, 3)
        if score < min_score:
            continue
        signals.append(
            {
                "signal_type": "momentum",
                "market_id": m["market_id"],
                "question": m.get("question", ""),
                "direction": "YES" if delta > 0 else "NO",
                "yes_price": yes,
                "no_price": m.get("no_price"),
                "edge_bps": None,
                "score": score,
                "details": {
                    "prev_yes_price": prev,
                    "delta": round(delta, 6),
                    "window_s": round(window_s, 1) if window_s else None,
                    "move_term": round(move_term, 3),
                    "volume_term": round(volume_term, 3),
                    "liquidity": liquidity,
                    "volume_24h": volume,
                    "category": m.get("category", ""),
                    **_quote_details(m),
                },
            }
        )
    signals.sort(key=lambda s: s["score"], reverse=True)
    return signals


def _self_test() -> int:
    fresh_iso = datetime.now(timezone.utc).isoformat()
    mk = lambda i, y, n, liq=50000.0, vol=20000.0, bid=None, ask=None, cat="", created=None: {  # noqa: E731,E501
        "market_id": i, "question": f"Q{i}", "yes_price": y, "no_price": n,
        "liquidity": liq, "volume_24h": vol,
        "best_bid": bid if bid is not None else min(y, n) - 0.01,
        "best_ask": ask if ask is not None else min(y, n) + 0.01,
        "category": cat, "created_at": created,
        "yes_token_id": f"{i}-yes", "no_token_id": f"{i}-no",
    }
    book = lambda ask, size=1000.0: {"bids": [], "asks": [(ask, size)]}  # noqa: E731
    arbs, best = detect_risk_free_arb(
        [mk("a", 0.5, 0.5)], {"a-yes": book(0.46), "a-no": book(0.51)})
    assert len(arbs) == 1 and abs(best - 309.28) < 0.01, (arbs, best)
    # A mirrored book (ask sum above $1) is no arb whatever the mids say.
    assert not detect_risk_free_arb(
        [mk("b", 0.46, 0.51)], {"b-yes": book(0.51), "b-no": book(0.50)})[0]
    # Momentum: +0.10 move (2x threshold), high volume; score < 1.0 always.
    prev = {"a": 0.36, "b": 0.50}
    moms = score_momentum([mk("a", 0.46, 0.51), mk("b", 0.51, 0.49)], prev,
                          now - 60 if (now := time.time()) else None)
    assert len(moms) == 1 and moms[0]["direction"] == "YES", moms
    assert 0.3 <= moms[0]["score"] < 1.0, moms[0]["score"]
    # Category exclusion drops in-play sports noise.
    assert not score_momentum([mk("a", 0.46, 0.51, cat="Sports")], prev,
                              time.time() - 60, exclude_categories={"sports"})
    # Near-resolution book never signals.
    assert not score_momentum([mk("a", 0.995, 0.005)], {"a": 0.90}, time.time() - 60)
    # new_market requires a verifiably fresh created_at (BUG-5).
    news = score_momentum([mk("z", 0.40, 0.60, created=fresh_iso)], prev, time.time() - 60)
    assert len(news) == 1 and news[0]["signal_type"] == "new_market"
    assert news[0]["score"] < 1.0
    assert not score_momentum([mk("z2", 0.40, 0.60)], prev, time.time() - 60)  # no created_at
    assert not score_momentum(
        [mk("z3", 0.40, 0.60, created="2020-01-01T00:00:00Z")], prev, time.time() - 60)
    assert not score_momentum([mk("z", 0.40, 0.60, created=fresh_iso)], {}, None)  # first poll
    # Illiquid markets are ignored entirely.
    assert not score_momentum([mk("a", 0.46, 0.51, liq=100.0)], prev, None)
    print("strategies self-test OK (arb on real asks, momentum "
          "normalization, category/near-resolution filters, new-market age)")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
