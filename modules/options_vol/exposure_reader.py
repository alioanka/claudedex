"""Fleet net directional exposure (USD) read-only aggregator.

Uses the allocation guard's map of open positions. Futures and ai can be short,
so their notional is signed.

Net delta proxy:
    net = sum(spot module committed USD) + (futures long - futures short)

This is a crypto-BETA proxy, not a per-asset delta: the fleet's alt/SOL spot
exposure is mapped onto the hedge currency via the fleet_beta config knob
(default 1.0 — i.e., assume the book moves 1:1 with BTC in the correlated
drawdown we are insuring against; that is the scenario that justifies this
module at all).
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

from core.allocation_guard import _DIRECTIONAL, _committed

logger = logging.getLogger("OptionsVolModule.Exposure")
_CAN_BE_SHORT = ("futures", "ai")


async def _signed_usd(conn, module: str, live_only: bool) -> float:
    """Long minus short open notional of a module that can be short."""
    table, usd, is_open, is_real = _DIRECTIONAL[module]
    return float(await conn.fetchval(
        f"SELECT COALESCE(SUM(CASE WHEN LOWER(side) IN ('short', 'sell') THEN -1 ELSE 1 END "
        f"* {usd}), 0) FROM {table} WHERE {is_open}" + (f" AND {is_real}" if live_only else "")))


async def get_fleet_net_delta_usd(db_pool, fleet_beta: float = 1.0,
                                  live_only: bool = False) -> Optional[Dict]:
    """Net exposure of the open positions, or None when any of them cannot be
    read: a partial sum would size the hedge wrongly. Real money may only hedge
    real positions, hence `live_only`."""
    if not db_pool:
        return None
    try:
        async with db_pool.acquire() as conn:
            per_module = {
                m: (await _signed_usd(conn, m, live_only) if m in _CAN_BE_SHORT
                    else await _committed(conn, source, live_only))
                for m, source in _DIRECTIONAL.items()}
    except Exception as exc:
        logger.warning("fleet exposure unknown, no hedge advice this cycle: %s", exc)
        return None
    futures_net = per_module.pop("futures", 0.0)
    spot_long = sum(per_module.values())
    return {
        "net_delta_usd": (spot_long + futures_net) * float(fleet_beta),
        "spot_long_usd": spot_long,
        "futures_net_usd": futures_net,
        "fleet_beta": float(fleet_beta),
        "per_module": per_module,
    }
