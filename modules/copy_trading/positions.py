"""Storage of mirrored positions (table copytrading_trades).

Row life cycle: ``pending`` (order sent, outcome unknown) -> ``open`` ->
``closed``, or ``failed``. An exit is a request kept in ``metadata.exit`` until
it has gone through, so no restart or RPC outage can lose it.

Column meaning: entry_price/exit_price are USD per token including costs,
amount is the token count, entry_usd/exit_usd are net of fees.
"""
import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from modules.copy_trading.chains import STABLECOIN_MINTS
from modules.copy_trading.executor import Fill
from modules.copy_trading.leader_tx import LeaderTrade

_COLUMNS = ("trade_id, chain, token_address, source_wallet, source_tx, amount, entry_price, "
            "entry_usd, status, is_simulated, entry_timestamp, tx_hash, metadata")


def new_trade_id() -> str:
    return f"copy_{uuid.uuid4().hex[:12]}"


def utc_now() -> datetime:
    """Naive UTC, which is what the table's timestamp columns hold."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Position:
    def __init__(self, row: Any):
        self.trade_id: str = row['trade_id']
        self.chain: str = row['chain']
        self.token: str = row['token_address']
        self.leader: str = row['source_wallet']
        self.source_tx: Optional[str] = row['source_tx']
        self.entry_usd = float(row['entry_usd'] or 0)
        self.entry_price = float(row['entry_price'] or 0)
        self.status: str = row['status']
        self.simulated: bool = row['is_simulated']
        self.opened_at: datetime = row['entry_timestamp']
        meta = row['metadata']
        self.meta: Dict[str, Any] = json.loads(meta) if isinstance(meta, str) else dict(meta or {})

    @property
    def tokens(self) -> Optional[float]:
        """Tokens held. None for old rows, whose amount column held SOL."""
        value = self.meta.get('tokens_received')
        if not value or self.token in STABLECOIN_MINTS:
            return None
        return float(value)

    @property
    def decimals(self) -> Optional[int]:
        return self.meta.get('decimals')

    @property
    def exit(self) -> Optional[Dict[str, Any]]:
        return self.meta.get('exit')

    @property
    def age(self) -> timedelta:
        return utc_now() - self.opened_at


class PositionStore:
    def __init__(self, pool):
        self.pool = pool

    async def _select(self, where: str, *args) -> List[Position]:
        rows = await self.pool.fetch(
            f"SELECT {_COLUMNS} FROM copytrading_trades WHERE side = 'buy' AND {where} "
            "ORDER BY entry_timestamp", *args)
        return [Position(r) for r in rows]

    async def open_positions(self) -> List[Position]:
        return await self._select("status = 'open'")

    async def pending_entries(self) -> List[Position]:
        return await self._select("status = 'pending'")

    async def held_from(self, chain: str, token: str, leader: str) -> List[Position]:
        return await self._select(
            "status IN ('open', 'pending') AND chain = $1 AND lower(token_address) = lower($2) "
            "AND lower(source_wallet) = lower($3)", chain, token, leader)

    async def by_id(self, trade_id: str) -> Optional[Position]:
        found = await self._select("trade_id = $1", trade_id)
        return found[0] if found else None

    async def count_active(self, leader: Optional[str] = None) -> int:
        return int(await self.pool.fetchval(
            "SELECT COUNT(*) FROM copytrading_trades WHERE status IN ('open', 'pending') "
            "AND side = 'buy' AND ($1::text IS NULL OR lower(source_wallet) = lower($1))",
            leader))

    async def recent_live_results(self) -> List[tuple]:
        """(net pnl, exit time) of real trades, oldest first, to restore the
        loss streak and the daily loss after a restart."""
        rows = await self.pool.fetch(
            "SELECT profit_loss, exit_timestamp FROM copytrading_trades "
            "WHERE status = 'closed' AND NOT is_simulated AND exit_timestamp > NOW() - INTERVAL '7 days' "
            "AND NOT COALESCE((metadata->>'excluded')::boolean, false) "
            "ORDER BY exit_timestamp")
        return [(float(r['profit_loss']), r['exit_timestamp'].replace(tzinfo=timezone.utc))
                for r in rows]

    async def already_copied(self, source_tx: str) -> bool:
        return bool(await self.pool.fetchval(
            "SELECT EXISTS (SELECT 1 FROM copytrading_trades WHERE source_tx = $1)", source_tx))

    async def exit_already_mirrored(self, source_tx: str) -> bool:
        return bool(await self.pool.fetchval(
            "SELECT EXISTS (SELECT 1 FROM copytrading_trades "
            "WHERE metadata->'exit'->>'source_tx' = $1)", source_tx))

    async def create_pending(self, trade: LeaderTrade, usd: float, simulated: bool,
                             meta: Dict[str, Any]) -> str:
        """Written before the order goes out: a fill can then never exist
        without a row, and a restart cannot copy the same signal twice."""
        trade_id = new_trade_id()
        await self.pool.execute(
            "INSERT INTO copytrading_trades (trade_id, token_address, chain, source_wallet, "
            "source_tx, side, entry_usd, status, is_simulated, entry_timestamp, metadata) "
            "VALUES ($1, $2, $3, $4, $5, 'buy', $6, 'pending', $7, $8, $9)",
            trade_id, trade.token, trade.chain, trade.wallet, trade.tx_hash, usd, simulated,
            utc_now(), json.dumps(meta))
        return trade_id

    async def mark_open(self, trade_id: str, fill: Fill, meta: Dict[str, Any]) -> None:
        meta = {**meta, 'tokens_received': fill.tokens, 'entry_fee_usd':
                round(fill.fee_native * fill.native_price, 6), 'fill_source': fill.source}
        await self.pool.execute(
            "UPDATE copytrading_trades SET status = 'open', amount = $2, entry_price = $3, "
            "entry_usd = $4, tx_hash = $5, native_price_at_trade = $6, "
            # Merged: an exit may have been requested while the buy was settling.
            "metadata = COALESCE(metadata, '{}'::jsonb) || $7::jsonb "
            "WHERE trade_id = $1",
            trade_id, fill.tokens, fill.token_price, fill.value_usd, fill.tx_hash,
            fill.native_price, json.dumps(meta))

    async def mark_failed(self, trade_id: str, fill: Fill) -> None:
        """A buy that never left is no event; one that failed on chain cost gas."""
        if not fill.tx_hash:
            await self.pool.execute(
                "DELETE FROM copytrading_trades WHERE trade_id = $1 AND status = 'pending'",
                trade_id)
            return
        fee = fill.fee_native * fill.native_price
        await self.pool.execute(
            "UPDATE copytrading_trades SET status = 'failed', entry_usd = 0, tx_hash = $2, "
            "profit_loss = $3, exit_timestamp = $4, "
            "metadata = COALESCE(metadata, '{}'::jsonb) || $5::jsonb WHERE trade_id = $1",
            trade_id, fill.tx_hash, -fee, utc_now(), json.dumps({'error': fill.error}))

    async def merge_meta(self, trade_id: str, meta: Dict[str, Any]) -> None:
        await self.pool.execute(
            "UPDATE copytrading_trades SET metadata = COALESCE(metadata, '{}'::jsonb) || $2::jsonb "
            "WHERE trade_id = $1", trade_id, json.dumps(meta))

    async def save_entry_tx(self, trade_id: str, tx_hash: str) -> None:
        await self.merge_meta(trade_id, {'entry_tx': tx_hash})

    async def save_meta(self, position: Position) -> None:
        await self.pool.execute(
            "UPDATE copytrading_trades SET metadata = $2 WHERE trade_id = $1",
            position.trade_id, json.dumps(position.meta))

    async def save_mark(self, position: Position, unrealized_usd: float) -> None:
        """Result if sold now, before exit costs; capital_guard reads it."""
        mark = {'unrealized_usd': round(unrealized_usd, 4),
                'marked_at': round(datetime.now(timezone.utc).timestamp(), 1)}
        position.meta.update(mark)
        await self.pool.execute(
            "UPDATE copytrading_trades SET metadata = metadata || $2::jsonb WHERE trade_id = $1",
            position.trade_id, json.dumps(mark))

    async def request_exit(self, position: Position, reason: str,
                           source_tx: Optional[str] = None,
                           leader_price: Optional[float] = None) -> None:
        position.meta['exit'] = {
            'reason': reason, 'source_tx': source_tx, 'leader_price': leader_price,
            'requested_at': datetime.now(timezone.utc).timestamp(), 'attempts': 0, 'next_try': 0,
        }
        await self.save_meta(position)

    async def split(self, position: Position, fraction: float) -> Position:
        """Carve ``fraction`` of a position into its own row so it can be sold
        and accounted for separately."""
        part_id = new_trade_id()
        part_meta = {**position.meta, 'partial_of': position.trade_id,
                     'tokens_received': position.tokens * fraction}
        rest = 1 - fraction
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute(
                "INSERT INTO copytrading_trades (trade_id, token_address, chain, source_wallet, "
                "source_tx, side, entry_price, amount, entry_usd, status, is_simulated, "
                "entry_timestamp, tx_hash, native_price_at_trade, metadata) "
                "SELECT $2, token_address, chain, source_wallet, source_tx, side, entry_price, "
                "amount * $3::numeric, entry_usd * $3::numeric, status, is_simulated, "
                "entry_timestamp, tx_hash, native_price_at_trade, $4 "
                "FROM copytrading_trades WHERE trade_id = $1",
                position.trade_id, part_id, fraction, json.dumps(part_meta))
            position.meta['tokens_received'] = position.tokens * rest
            await conn.execute(
                "UPDATE copytrading_trades SET amount = amount * $2::numeric, "
                "entry_usd = entry_usd * $2::numeric, metadata = $3 WHERE trade_id = $1",
                position.trade_id, rest, json.dumps(position.meta))
        position.entry_usd *= rest
        return await self.by_id(part_id)

    async def close(self, position: Position, exit_usd: float, exit_price: float,
                    tx_hash: Optional[str], extra: Dict[str, Any]) -> float:
        """Book the exit; returns the net result in USD."""
        pnl = exit_usd - position.entry_usd
        pct = pnl / position.entry_usd * 100 if position.entry_usd > 0 else 0.0
        position.meta.update(extra)
        if tx_hash:
            position.meta['exit_tx_hash'] = tx_hash
        await self.pool.execute(
            "UPDATE copytrading_trades SET status = 'closed', exit_price = $2, exit_usd = $3, "
            "profit_loss = $4, profit_loss_pct = $5, exit_timestamp = $6, metadata = $7 "
            "WHERE trade_id = $1 AND status = 'open'",
            position.trade_id, exit_price, exit_usd, pnl, pct, utc_now(),
            json.dumps(position.meta))
        return pnl

    async def close_unpriced(self, position: Position, why: str) -> None:
        """Close a row whose result cannot be known, outside every statistic."""
        await self.close(position, position.entry_usd, 0.0, None,
                         {'excluded': True, 'excluded_reason': why})
