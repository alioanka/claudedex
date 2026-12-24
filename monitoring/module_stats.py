"""
Realised results per trading module, paper and live kept apart.

One definition for every place that reports PnL (dashboard, Telegram digests).
All amounts are USD after the costs each module records. Rows tagged
metadata.excluded (known phantom or corrupt fills) are never counted, and
trades are dated by when they closed.
"""
import logging
from datetime import timezone
from typing import Any, Dict

logger = logging.getLogger(__name__)

_COLUMN = 'COALESCE(is_simulated, TRUE)'

# module -> (table, USD pnl, close time, closed?, open?, is paper?)
TRADE_SOURCES = {
    'dex': ('trades', 'profit_loss', 'exit_timestamp', "status = 'closed'", "status = 'open'",
            # Only the engine's explicit marker proves a real fill.
            "COALESCE(metadata->>'is_dry_run', 'true') <> 'false'"),
    'futures': ('futures_trades', 'net_pnl', 'exit_time', 'exit_time IS NOT NULL', None, _COLUMN),
    'solana': ('solana_trades', 'pnl_usd', 'exit_time', 'exit_time IS NOT NULL', None, _COLUMN),
    # Paper fills of the engine before migration 158 carry unit-mismatch profits
    # of thousands of percent. The current engine always records amount_raw.
    'sniper': ('sniper_trades', 'profit_loss', 'exit_timestamp',
               f"status = 'closed' AND (NOT {_COLUMN} OR metadata->>'amount_raw' IS NOT NULL"
               " OR COALESCE(profit_loss_pct, 0) BETWEEN -100 AND 200)", "status = 'open'", _COLUMN),
    'arbitrage': ('arbitrage_trades', 'profit_loss', 'exit_timestamp', "status = 'closed'", None, _COLUMN),
    'copy': ('copytrading_trades', 'profit_loss', 'exit_timestamp', "status = 'closed'",
             "status IN ('open', 'closing')", _COLUMN),
    'ai': ('ai_trades', 'profit_loss', 'exit_timestamp', "status = 'closed'", "status = 'open'", _COLUMN),
}
# Futures and Solana keep open positions in their own table.
POSITION_TABLES = {'futures': 'futures_positions', 'solana': 'solana_positions'}

# A live transaction that failed still burned its fee. That loss is part of the
# P&L, but the row is not a trade. Paper rows never have one.
_FEE_LOSS = "status = 'failed'"
FEE_LOSS_MODULES = ('dex', 'sniper', 'arbitrage', 'copy')

NOT_EXCLUDED = "COALESCE(metadata->>'excluded', 'false') <> 'true'"


def _finite(column: str) -> str:
    # One NaN fill would turn every sum into NaN.
    return f"(CASE WHEN {column}::float8 IN ('NaN', 'Infinity', '-Infinity') THEN 0 ELSE {column}::float8 END)"


def _realised(module: str, closed: str) -> str:
    return f"({closed} OR {_FEE_LOSS})" if module in FEE_LOSS_MODULES else f"({closed})"


def usd(value) -> str:
    """-7.5 -> '-$7.50'"""
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def _empty() -> Dict[str, Any]:
    return {'trades': 0, 'wins': 0, 'pnl': 0.0, 'pnl_24h': 0.0, 'pnl_today': 0.0, 'pnl_7d': 0.0, 'open': 0, 'win_rate': 0.0, 'last5': ''}


async def _module(conn, module: str) -> Dict[str, Any]:
    table, pnl, closed_at, closed, is_open, paper = TRADE_SOURCES[module]
    pnl, realised = _finite(pnl), _realised(module, closed)
    result = {'paper': _empty(), 'live': _empty()}
    for row in await conn.fetch(f"""
            SELECT {paper} AS paper,
                   COUNT(*) FILTER (WHERE {closed}) AS trades,
                   COUNT(*) FILTER (WHERE {closed} AND {pnl} > 0) AS wins,
                   COALESCE(SUM({pnl}) FILTER (WHERE {realised}), 0) AS pnl,
                   COALESCE(SUM({pnl}) FILTER (
                       WHERE {realised} AND {closed_at} > NOW() - INTERVAL '24 hours'), 0) AS pnl_24h,
                   COALESCE(SUM({pnl}) FILTER (
                       WHERE {realised} AND {closed_at} >= date_trunc('day', NOW())), 0) AS pnl_today,
                   COALESCE(SUM({pnl}) FILTER (
                       WHERE {realised} AND {closed_at} > NOW() - INTERVAL '7 days'), 0) AS pnl_7d,
                   COUNT(*) FILTER (WHERE {is_open or 'FALSE'}) AS open
            FROM {table} WHERE {NOT_EXCLUDED} GROUP BY 1"""):
        book = result['paper' if row['paper'] else 'live']
        book.update({k: row[k] for k in ('trades', 'wins', 'pnl', 'pnl_24h', 'pnl_today', 'pnl_7d', 'open')})
        if book['trades']:
            book['win_rate'] = book['wins'] / book['trades'] * 100
    for name, book in result.items():
        if book['trades']:
            recent = await conn.fetch(f"""
                SELECT {pnl} > 0 AS won FROM {table}
                WHERE {NOT_EXCLUDED} AND {closed} AND ({paper}) = $1
                ORDER BY {closed_at} DESC NULLS LAST LIMIT 5""", name == 'paper')
            book['last5'] = ''.join('W' if r['won'] else 'L' for r in recent)
    if module in POSITION_TABLES:
        for row in await conn.fetch(
                f"SELECT {_COLUMN} AS paper, COUNT(*) AS n FROM {POSITION_TABLES[module]} GROUP BY 1"):
            result['paper' if row['paper'] else 'live']['open'] = row['n']
    return result


async def fetch_module_stats(db_pool, modules=tuple(TRADE_SOURCES)) -> Dict[str, Dict[str, Any]]:
    """{module: {'available': bool, 'paper': {...}, 'live': {...}}}"""
    stats = {}
    for module in modules:
        try:
            async with db_pool.acquire() as conn:
                stats[module] = {'available': True, **await _module(conn, module)}
        except Exception as e:
            logger.warning(f"Trade statistics of {module} unavailable: {e}")
            stats[module] = {'available': False, 'paper': _empty(), 'live': _empty()}
    return stats


def combine(stats: Dict[str, Dict[str, Any]], book: str) -> Dict[str, Any]:
    """Totals over all modules for one book ('paper' or 'live')."""
    total = {k: sum(s[book][k] for s in stats.values())
             for k in ('trades', 'wins', 'pnl', 'pnl_24h', 'pnl_today', 'pnl_7d', 'open')}
    total['win_rate'] = total['wins'] / total['trades'] * 100 if total['trades'] else 0.0
    return total


def _utc(ts):
    return ts if ts is None or ts.tzinfo else ts.replace(tzinfo=timezone.utc)


async def closed_trades(db_pool, module: str, book=None, hours=None, limit: int = 20000):
    """(book, newest `limit` closed trades of one module, oldest first).
    Without `book`: live once the module closed a live trade, else paper."""
    table, pnl, closed_at, closed, _, paper = TRADE_SOURCES[module]
    where = f"{NOT_EXCLUDED} AND {closed} AND {closed_at} IS NOT NULL"
    trade_id, token, size, opened_at = {
        'futures': ('id::text', 'symbol', 'size', 'entry_time'),
        'solana': ('trade_id', 'token_symbol', 'amount_sol', 'entry_time'),
    }.get(module, ('trade_id', 'token_address', 'amount', 'entry_timestamp'))
    pct = {'dex': 'profit_loss_percentage', 'futures': 'pnl_pct', 'solana': 'pnl_pct'}.get(module, 'profit_loss_pct')
    reason = ('exit_reason' if module in ('futures', 'solana', 'sniper', 'ai')
              else "COALESCE(metadata->>'exit_reason', metadata->>'close_reason')")
    async with db_pool.acquire() as conn:
        if book not in ('paper', 'live'):
            live = await conn.fetchval(f"SELECT EXISTS (SELECT 1 FROM {table} WHERE {where} AND NOT ({paper}))")
            book = 'live' if live else 'paper'
        rows = await conn.fetch(f"""
            SELECT {trade_id} AS trade_id, {token} AS token, UPPER(COALESCE(side, 'buy')) AS side,
                   COALESCE({_finite('entry_price')}, 0) AS entry_price,
                   COALESCE({_finite('exit_price')}, 0) AS exit_price,
                   COALESCE({_finite(size)}, 0) AS size, COALESCE({_finite(pnl)}, 0) AS pnl,
                   COALESCE({_finite(pct)}, 0) AS pnl_pct, {reason} AS exit_reason,
                   {opened_at} AS opened_at, {closed_at} AS closed_at
            FROM {table}
            WHERE {where} AND ({paper}) = $1
              AND ($2::float8 IS NULL OR {closed_at} >= NOW() - $2::float8 * INTERVAL '1 hour')
            ORDER BY {closed_at} DESC LIMIT $3""", book == 'paper', hours, limit)
    trades = [{**r, 'opened_at': _utc(r['opened_at']), 'closed_at': _utc(r['closed_at'])} for r in reversed(rows)]
    return book, trades


async def fetch_pnl_buckets(db_pool, book=None):
    """(book, [{module, ts, pnl, trades, wins}]) per module and closing hour,
    oldest first. Without `book`: live once any live trade closed, else paper."""
    found = {'paper': [], 'live': []}
    for module, (table, pnl, closed_at, closed, _, paper) in TRADE_SOURCES.items():
        pnl = _finite(pnl)
        try:
            async with db_pool.acquire() as conn:
                rows = await conn.fetch(f"""
                    SELECT date_trunc('hour', {closed_at}) AS ts, {paper} AS paper,
                           SUM({pnl}) AS pnl, COUNT(*) FILTER (WHERE {closed}) AS trades,
                           COUNT(*) FILTER (WHERE {closed} AND {pnl} > 0) AS wins
                    FROM {table}
                    WHERE {NOT_EXCLUDED} AND {_realised(module, closed)} AND {closed_at} IS NOT NULL
                    GROUP BY 1, 2""")
        except Exception as e:
            logger.warning(f"PnL history of {module} unavailable: {e}")
            continue
        for row in rows:
            found['paper' if row['paper'] else 'live'].append(
                {'module': module, 'ts': _utc(row['ts']), 'pnl': row['pnl'], 'trades': row['trades'], 'wins': row['wins']})
    if book not in found:
        book = 'live' if found['live'] else 'paper'
    return book, sorted(found[book], key=lambda b: b['ts'])
