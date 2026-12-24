"""Closed trades and open losses of every module, read in one consistent view."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import asyncpg

_SIM = "is_simulated IS FALSE"
_CLOSED = "status = 'closed'"
_WITH_FAILED = "status IN ('closed', 'failed')"
_DEX_LIVE = "metadata->>'is_dry_run' = 'false'"


@dataclass(frozen=True)
class Closed:
    """How to read one module's results. `when` must yield a timestamptz;
    columns without a zone hold UTC."""
    table: str
    pnl: str    # USD, net of fees, gas and funding
    when: str
    live: str = _SIM
    done: str = "TRUE"
    meta: str = "metadata"
    result: str = "TRUE"  # false for a failed attempt that only cost gas


CLOSED: Dict[str, Closed] = {
    "dex": Closed("trades", "profit_loss", "exit_timestamp", _DEX_LIVE,
                  _WITH_FAILED, result=_CLOSED),
    "futures": Closed("futures_trades", "net_pnl", "exit_time AT TIME ZONE 'UTC'"),
    "solana": Closed("solana_trades", "pnl_usd", "exit_time"),
    "sniper": Closed("sniper_trades", "profit_loss", "exit_timestamp AT TIME ZONE 'UTC'",
                     done=_WITH_FAILED, result=_CLOSED),
    "arbitrage": Closed("arbitrage_trades", "profit_loss", "exit_timestamp AT TIME ZONE 'UTC'",
                        done=_WITH_FAILED, result=_CLOSED),
    "copy_trading": Closed("copytrading_trades", "profit_loss",
                           "exit_timestamp AT TIME ZONE 'UTC'",
                           done=_WITH_FAILED, result=_CLOSED),
    "ai": Closed("ai_trades", "profit_loss", "exit_timestamp AT TIME ZONE 'UTC'",
                 done=_CLOSED),
    "stat_arb": Closed("stat_arb_trades", "pnl_usd", "closed_at", done=_CLOSED,
                       meta="details"),
    "polymarket": Closed("polymarket_trades", "realized_pnl_usd", "settled_at",
                         meta="details"),
}

# module -> open REAL positions as (net unrealised USD or NULL, marked at).
# Solana, sniper and copy publish a mark in metadata: unrealized_usd, marked_at (epoch).
_META_MARK = ("CASE WHEN metadata->>'unrealized_usd' ~ '^-?[0-9.]+(e-?[0-9]+)?$' "
              "THEN (metadata->>'unrealized_usd')::float8 END AS pnl, "
              "CASE WHEN metadata->>'marked_at' ~ '^[0-9.]+$' "
              "THEN to_timestamp((metadata->>'marked_at')::float8) END AS marked_at")
OPEN: Dict[str, str] = {
    "dex": "SELECT profit_loss::float8 AS pnl, updated_at AS marked_at FROM trades "
           f"WHERE status = 'open' AND {_DEX_LIVE}",
    "futures": "SELECT unrealized_pnl::float8 AS pnl, last_updated AT TIME ZONE 'UTC' AS marked_at "
               f"FROM futures_positions WHERE {_SIM}",
    "ai": "SELECT profit_loss::float8 AS pnl, CASE WHEN metadata->>'monitor_updated_at' ~ '^\\d{4}-' "
          "THEN (metadata->>'monitor_updated_at')::timestamp AT TIME ZONE 'UTC' END AS marked_at "
          f"FROM ai_trades WHERE status = 'open' AND {_SIM}",
    "solana": f"SELECT {_META_MARK} FROM solana_positions WHERE {_SIM}",
    "sniper": f"SELECT {_META_MARK} FROM sniper_trades WHERE status = 'open' AND {_SIM}",
    "copy_trading": f"SELECT {_META_MARK} FROM copytrading_trades WHERE status = 'open' AND {_SIM}",
    "stat_arb": "SELECT NULL::float8 AS pnl, NULL::timestamptz AS marked_at FROM stat_arb_trades "
                f"WHERE status = 'open' AND {_SIM}",
}


@dataclass(frozen=True)
class Trade:
    module: str
    pnl: float
    closed_at: datetime
    live: bool = True
    result: bool = True


@dataclass
class LiveBook:
    trades: List[Trade] = field(default_factory=list)  # real trades, oldest first
    open_loss: float = 0.0                              # USD, >= 0
    open_positions: int = 0
    unmarked: Dict[str, int] = field(default_factory=dict)  # no mark, or an old one
    errors: Dict[str, str] = field(default_factory=dict)    # module -> why unreadable


async def _closed(conn, module: str, since: datetime, live_only: bool, limit: int) -> List[Trade]:
    src = CLOSED[module]
    where = f"AND {src.live}" if live_only else ""
    rows = await conn.fetch(
        f"SELECT * FROM (SELECT {src.pnl}::float8 AS pnl, {src.when} AS closed_at, "
        f"COALESCE({src.live}, FALSE) AS live, "
        f"{src.result} AS result FROM {src.table} "
        f"WHERE {src.done} AND {src.pnl} IS NOT NULL "
        f"AND lower(COALESCE({src.meta}->>'excluded', 'false')) <> 'true' {where}) t "
        "WHERE closed_at >= $1 ORDER BY closed_at DESC LIMIT $2", since, limit)
    return [Trade(module, r["pnl"], r["closed_at"], r["live"], r["result"]) for r in reversed(rows)
            if r["pnl"] == r["pnl"]]  # NaN is not a result


async def read_live_book(conn: asyncpg.Connection, since: datetime, now: datetime,
                         mark_max_age: timedelta) -> LiveBook:
    book = LiveBook()
    # One snapshot: a position closing meanwhile is not missed or counted twice.
    async with conn.transaction(isolation="repeatable_read", readonly=True):
        for module in CLOSED:
            try:
                async with conn.transaction():  # savepoint: one bad table spares the rest
                    trades = await _closed(conn, module, since, True, 50_000)
                    rows = await conn.fetch(OPEN[module]) if module in OPEN else []
            except asyncpg.UndefinedTableError:
                continue  # the module creates it on its first start
            except asyncpg.PostgresError as e:
                book.errors[module] = f"{type(e).__name__}: {e}"
                continue
            book.trades += trades
            book.open_positions += len(rows)
            for r in rows:
                if r["pnl"] is not None and r["pnl"] == r["pnl"]:
                    book.open_loss += max(0.0, -r["pnl"])
                if r["pnl"] is None or r["marked_at"] is None or now - r["marked_at"] > mark_max_age:
                    book.unmarked[module] = book.unmarked.get(module, 0) + 1
    book.trades.sort(key=lambda t: t.closed_at)
    return book


async def read_evidence(conn, module: str, since: datetime) -> Optional[List[Trade]]:
    """Paper and real results, oldest first; None if the table does not exist."""
    try:
        return await _closed(conn, module, since, False, 20_000)
    except asyncpg.UndefinedTableError:
        return None


__all__: Tuple[str, ...] = ("CLOSED", "OPEN", "LiveBook", "Trade", "read_evidence", "read_live_book")
