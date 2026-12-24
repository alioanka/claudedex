"""Entry screening for freshly listed Solana tokens.

Market data comes from DexScreener, on-chain powers from the mint account, and
holder data from RugCheck. Data that is missing rejects: an outage must not look
like a clean token.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

from modules.solana_strategies.rugcheck import RugReport


@dataclass
class Rejection:
    code: str                # stats bucket
    detail: str
    final: bool = False      # True: the token will not become acceptable later


@dataclass
class ScreenConfig:
    min_liquidity: float = 25_000.0
    min_buy_sell_ratio: float = 2.0
    skip_missing_ratio: bool = True
    min_holders: int = 50
    max_holder_pct: float = 15.0
    min_score: int = 70
    safety_checks: bool = True       # contract powers, RugCheck verdict
    quality_gates: bool = True       # buy/sell ratio, holders, score


@dataclass
class Market:
    """The deepest DexScreener pair of a token."""
    price_usd: float = 0.0
    liquidity_usd: float = 0.0
    buys: int = 0
    sells: int = 0
    symbol: str = ""

    @classmethod
    def from_pair(cls, pair: Dict) -> "Market":
        txns = pair.get("txns") or {}
        window = txns.get("m5") or {}
        if int(window.get("buys") or 0) + int(window.get("sells") or 0) < 10:
            window = txns.get("h1") or {}
        return cls(
            price_usd=float(pair.get("priceUsd") or 0),
            liquidity_usd=float((pair.get("liquidity") or {}).get("usd") or 0),
            buys=int(window.get("buys") or 0), sells=int(window.get("sells") or 0),
            symbol=str((pair.get("baseToken") or {}).get("symbol") or "")[:20])

    @property
    def ratio(self) -> Optional[float]:
        """Buys per sell, None without enough trades to say anything."""
        return self.buys / max(1, self.sells) if self.buys + self.sells >= 5 else None


def market_rejection(market: Market, cfg: ScreenConfig) -> Optional[Rejection]:
    if market.liquidity_usd < cfg.min_liquidity:
        return Rejection("low_liquidity", f"liquidity ${market.liquidity_usd:,.0f}")
    if market.buys >= 25 and market.sells == 0:
        return Rejection("honeypot", f"{market.buys} buys and not one sell", final=True)
    if cfg.quality_gates:
        if market.ratio is None:
            return None if cfg.skip_missing_ratio else Rejection("low_buy_sell_ratio", "too few trades")
        if market.ratio < cfg.min_buy_sell_ratio:
            return Rejection("low_buy_sell_ratio", f"{market.ratio:.2f} buys per sell")
    return None


def score(report: RugReport) -> int:
    """0-100, starting at 100. A coarse ordering of warnings, not a probability."""
    points = 100 - 10 * min(4, len(report.warn_risks))
    if report.lp_locked_pct is not None and report.lp_locked_pct < 50:
        points -= 20
    if report.top10_pct > 40:
        points -= 20
    elif report.top10_pct > 25:
        points -= 10
    if report.holders < 200:
        points -= 5
    return max(0, points)


def token_rejection(blockers: Optional[List[str]], report: Optional[RugReport],
                    cfg: ScreenConfig) -> Optional[Rejection]:
    """`blockers` and `report` are None when their source did not answer."""
    if cfg.safety_checks:
        if blockers is None:
            return Rejection("safety_unavailable", "mint account unreadable")
        if blockers:
            return Rejection("danger", ", ".join(blockers), final=True)
        if report is None:
            return Rejection("safety_unavailable", "no RugCheck report")
        if report.rugged or report.mint_authority or report.freeze_authority or report.danger_risks:
            return Rejection("danger", ", ".join(report.danger_risks) or "rugged or mintable", final=True)
    if cfg.quality_gates and report is not None:
        if report.holders < cfg.min_holders:
            return Rejection("low_holders", f"{report.holders} holders")
        largest = max(report.top_holder_pct, report.creator_pct)
        if largest > cfg.max_holder_pct:
            return Rejection("high_dev_holding", f"one wallet holds {largest:.1f}%")
        if score(report) < cfg.min_score:
            return Rejection("low_score", f"score {score(report)}")
    return None
