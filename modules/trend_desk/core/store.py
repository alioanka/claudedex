"""Persistence of the paper book. Tables: migration 166."""
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional

SKIP_REASON = "live_path_not_implemented"


@dataclass
class Position:
    units: float = 0.0
    avg_price: float = 0.0
    last_price: float = 0.0


@dataclass
class State:
    start_equity: float
    equity: float
    peak: float
    funding_through_ms: int
    fees: float = 0.0
    slippage: float = 0.0
    funding: float = 0.0
    decided_day: int = 0            # epoch day of the last decision
    positions: Dict[str, Position] = field(default_factory=dict)


@dataclass(frozen=True)
class FillRow:
    symbol: str
    units: float
    price: float
    fee: float
    slippage: float
    realized_pnl: float             # price PnL of the closed part, before fees and funding
    target_weight: float


class Store:
    def __init__(self, pool):
        self.pool = pool

    async def settings(self) -> Dict[str, str]:
        rows = await self.pool.fetch("SELECT key, value FROM config_settings WHERE config_type = 'trend_desk'")
        return {r["key"]: r["value"] for r in rows}

    async def load(self) -> Optional[State]:
        async with self.pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
            s = await conn.fetchrow("SELECT * FROM trend_desk_state WHERE id = 1")
            if s is None:
                return None
            rows = await conn.fetch("SELECT symbol, units, avg_price, last_price FROM trend_desk_positions")
        return State(start_equity=s["start_equity"], equity=s["equity"], peak=s["peak_equity"],
                     funding_through_ms=s["funding_through_ms"], fees=s["fees_usd"], slippage=s["slippage_usd"],
                     funding=s["funding_usd"], decided_day=s["decided_day"],
                     positions={r["symbol"]: Position(r["units"], r["avg_price"], r["last_price"]) for r in rows})

    async def save(self, st: State, now: float, fills: List[FillRow] = (), details: Optional[dict] = None) -> None:
        """Write everything or nothing, so a crash cannot leave fills without their positions."""
        held = {s: p for s, p in st.positions.items() if p.units}
        gross = sum(abs(p.units * p.last_price) for p in held.values())
        net = sum(p.units * p.last_price for p in held.values())
        at = datetime.fromtimestamp(now, timezone.utc)
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                """
                INSERT INTO trend_desk_state (id, start_equity, equity, peak_equity, funding_through_ms, fees_usd,
                    slippage_usd, funding_usd, decided_day, details, updated_at)
                VALUES (1,$1,$2,$3,$4,$5,$6,$7,$8,COALESCE($9::jsonb,'{}'),$10)
                ON CONFLICT (id) DO UPDATE SET equity=$2, peak_equity=$3, funding_through_ms=$4, fees_usd=$5,
                    slippage_usd=$6, funding_usd=$7, decided_day=$8,
                    details=COALESCE($9::jsonb, trend_desk_state.details), updated_at=$10
                """, st.start_equity, st.equity, st.peak, st.funding_through_ms, st.fees, st.slippage, st.funding,
                st.decided_day, json.dumps(details) if details else None, at)
            await conn.execute("DELETE FROM trend_desk_positions WHERE NOT symbol = ANY($1::text[])", list(held))
            await conn.executemany(
                """
                INSERT INTO trend_desk_positions (symbol, units, avg_price, last_price, unrealized_pnl, updated_at)
                VALUES ($1,$2,$3,$4,$5,$6)
                ON CONFLICT (symbol) DO UPDATE SET units=$2, avg_price=$3, last_price=$4, unrealized_pnl=$5, updated_at=$6
                """, [(s, p.units, p.avg_price, p.last_price, p.units * (p.last_price - p.avg_price), at)
                      for s, p in held.items()])
            await conn.executemany(
                """
                INSERT INTO trend_desk_fills (symbol, units, price, fee_usd, slippage_usd, realized_pnl,
                    target_weight, is_simulated, skip_reason, created_at)
                VALUES ($1,$2,$3,$4,$5,$6,$7,TRUE,$8,$9)
                """, [(f.symbol, f.units, f.price, f.fee, f.slippage, f.realized_pnl, f.target_weight,
                       SKIP_REASON, at) for f in fills])
            await conn.execute(
                """
                INSERT INTO trend_desk_equity (hour, equity, gross_usd, net_usd, fees_usd, slippage_usd, funding_usd)
                VALUES (date_trunc('hour', $1::timestamptz),$2,$3,$4,$5,$6,$7)
                ON CONFLICT (hour) DO UPDATE SET equity=$2, gross_usd=$3, net_usd=$4, fees_usd=$5,
                    slippage_usd=$6, funding_usd=$7
                """, at, st.equity, gross, net, st.fees, st.slippage, st.funding)
