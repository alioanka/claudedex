"""RugCheck token report (https://api.rugcheck.xyz), parsed into the few facts we gate on."""
import asyncio
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

REPORT_URL = "https://api.rugcheck.xyz/v1/tokens/{mint}/report"


@dataclass
class RugReport:
    mint: str
    liquidity_usd: float = 0.0
    holders: int = 0
    top_holder_pct: float = 0.0     # largest wallet that is not a pool or a locker
    top10_pct: float = 0.0
    creator_pct: float = 0.0
    lp_locked_pct: Optional[float] = None
    mint_authority: bool = False
    freeze_authority: bool = False
    transfer_fee_pct: float = 0.0
    rugged: bool = False
    danger_risks: List[str] = field(default_factory=list)
    warn_risks: List[str] = field(default_factory=list)


def parse_report(mint: str, data: Dict) -> Optional[RugReport]:
    """None when the payload is not a usable report (never a clean bill of health)."""
    if not isinstance(data, dict) or data.get("totalMarketLiquidity") is None or data.get("totalHolders") is None:
        return None
    markets = [m for m in data.get("markets") or [] if isinstance(m, dict)]
    pools = {str(a) for a, info in (data.get("knownAccounts") or {}).items()
             if str((info or {}).get("type", "")).upper() in ("AMM", "LOCKER")}
    for market in markets:
        pools.update(str(market[k]) for k in ("pubkey", "liquidityA", "liquidityB") if market.get(k))
    wallets = sorted(
        (float(h.get("pct") or 0) for h in data.get("topHolders") or []
         if str(h.get("address")) not in pools and str(h.get("owner")) not in pools),
        reverse=True)
    token = data.get("token") or {}
    supply = float(token.get("supply") or 0)
    locks = [float((m.get("lp") or {}).get("lpLockedPct")) for m in markets
             if (m.get("lp") or {}).get("lpLockedPct") is not None]
    risks = [r for r in data.get("risks") or [] if isinstance(r, dict)]
    return RugReport(
        mint=mint,
        liquidity_usd=float(data["totalMarketLiquidity"]),
        holders=int(data["totalHolders"]),
        top_holder_pct=wallets[0] if wallets else 0.0,
        top10_pct=sum(wallets[:10]),
        creator_pct=100.0 * float(data.get("creatorBalance") or 0) / supply if supply else 0.0,
        lp_locked_pct=max(locks) if locks else None,
        mint_authority=bool(data.get("mintAuthority") or token.get("mintAuthority")),
        freeze_authority=bool(data.get("freezeAuthority") or token.get("freezeAuthority")),
        transfer_fee_pct=float((data.get("transferFee") or {}).get("pct") or 0),
        rugged=bool(data.get("rugged")),
        danger_risks=[str(r.get("name")) for r in risks if str(r.get("level")).lower() == "danger"],
        warn_risks=[str(r.get("name")) for r in risks if str(r.get("level")).lower() == "warn"],
    )


async def fetch_report(session: aiohttp.ClientSession, mint: str) -> Optional[RugReport]:
    """Report, or None when RugCheck did not answer or does not know the token yet."""
    try:
        async with session.get(REPORT_URL.format(mint=mint), timeout=aiohttp.ClientTimeout(total=12)) as resp:
            if resp.status != 200:
                logger.info("RugCheck HTTP %s for %s", resp.status, mint[:8])
                return None
            return parse_report(mint, await resp.json(content_type=None))
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, TypeError) as exc:
        logger.info("RugCheck unavailable for %s: %s", mint[:8], type(exc).__name__)
        return None
