"""Read closed trades and orchestrator recommendations for a date window.

Returns plain dataclasses with naive-UTC timestamps, so the replay engine is
testable without a database. Query errors propagate: an unreadable table must
not look like a module without trades.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional

from modules.orchestrator_ai.core.orchestrator_engine import _MODULE_QUERIES, trade_filter


@dataclass
class TradeRow:
    module: str
    ts: datetime          # exit time
    pnl_usd: float
    is_simulated: bool


@dataclass
class RecRow:
    ts: datetime
    module: str
    recommended: str
    confidence: float
    approved: Optional[bool]


def _naive_utc(ts: datetime) -> datetime:
    return ts.astimezone(timezone.utc).replace(tzinfo=None) if ts.tzinfo else ts


async def load_trades(
    pool,
    start_ts: datetime,
    end_ts: datetime,
    modules: Optional[List[str]] = None,
) -> Dict[str, List[TradeRow]]:
    """{module: closed trades by exit time} for the window."""
    unknown = set(modules or ()) - set(_MODULE_QUERIES)
    if unknown:
        raise ValueError(f"unknown module(s): {', '.join(sorted(map(str, unknown)))}")
    out: Dict[str, List[TradeRow]] = {}
    async with pool.acquire() as conn:
        for module in modules or _MODULE_QUERIES:
            schema = _MODULE_QUERIES[module]
            when = schema["time_col"]
            utc = f"({when} AT TIME ZONE 'UTC')" if schema["time_is_tz"] else when
            rows = await conn.fetch(
                f"SELECT {utc} AS ts, {schema['pnl_col']} AS pnl, "
                f"  {schema['sim_expr']} AS is_simulated FROM {schema['table']} "
                f"WHERE {trade_filter(schema)} AND {utc} BETWEEN $1 AND $2 ORDER BY 1",
                _naive_utc(start_ts), _naive_utc(end_ts))
            out[module] = [TradeRow(module, r["ts"], float(r["pnl"]), r["is_simulated"])
                           for r in rows]
    return out


async def load_recommendations(
    pool,
    start_ts: datetime,
    end_ts: datetime,
    modules: Optional[List[str]] = None,
) -> List[RecRow]:
    """orchestrator_recommendations of the window, oldest first."""
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT created_at, module, recommended, confidence, approved "
            "FROM orchestrator_recommendations "
            "WHERE created_at BETWEEN $1 AND $2 "
            "  AND ($3::text[] IS NULL OR module = ANY($3::text[])) ORDER BY created_at",
            _naive_utc(start_ts), _naive_utc(end_ts), modules or None)
    return [RecRow(ts=_naive_utc(r["created_at"]), module=r["module"],
                   recommended=r["recommended"], confidence=float(r["confidence"] or 0),
                   approved=r["approved"]) for r in rows]
