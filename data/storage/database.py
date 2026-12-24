# data/storage/database.py

import json
import logging
import math
import os
import re
import urllib.parse
from typing import Dict, List, Optional, Any, Union
from contextlib import asynccontextmanager
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from enum import Enum

import asyncpg
from asyncpg.pool import Pool


def _jsonable(value):
    """Plain JSON types. NaN and infinity, which jsonb rejects, become null."""
    if value is None or isinstance(value, (str, bool, int)):
        return value.value if isinstance(value, Enum) else value
    if isinstance(value, (float, Decimal)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if hasattr(value, 'tolist'):  # numpy scalars and arrays
        return _jsonable(value.tolist())
    return str(value)


def _dumps(value) -> str:
    """JSON for a jsonb column. Never raises on odd metadata: a trade row that
    cannot be written leaves the position open forever."""
    return json.dumps(_jsonable(value))


logger = logging.getLogger(__name__)

_CANDLE_SIZES = {
    '1m': timedelta(minutes=1), '5m': timedelta(minutes=5), '15m': timedelta(minutes=15),
    '30m': timedelta(minutes=30), '1h': timedelta(hours=1), '4h': timedelta(hours=4),
    '1d': timedelta(days=1),
}


def _check_column(name: str) -> None:
    """Column names cannot be bound as parameters, so allow only identifiers."""
    if not re.fullmatch(r'[a-z_][a-z0-9_]*', name):
        raise ValueError(f"Invalid column name: {name!r}")


def _get_db_password() -> str:
    """Get database password from Docker secrets or environment."""
    # Try Docker secrets first
    try:
        from security.docker_secrets import get_secret
        password = get_secret('db_password', env_var='DB_PASSWORD')
        if password:
            return password
    except ImportError:
        pass

    # Fall back to environment
    return os.getenv('DB_PASSWORD', '')


class DatabaseManager:
    """
    PostgreSQL database manager. Uses TimescaleDB when it is installed.
    Handles all database operations for the trading bot.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.pool: Optional[Pool] = None
        self.is_connected = False

    async def connect(self) -> None:
        """Establish connection pool to PostgreSQL database."""
        try:
            # DATABASE_URL wins; individual settings and docker secrets fill the rest.
            url = urllib.parse.urlparse(
                self.config.get('DATABASE_URL') or os.getenv('DATABASE_URL') or '')
            unquote = urllib.parse.unquote
            host = url.hostname or self.config.get('DB_HOST') or os.getenv('DB_HOST', 'postgres')
            port = int(url.port or self.config.get('DB_PORT') or os.getenv('DB_PORT', '5432'))
            user = (unquote(url.username) if url.username else None) \
                or self.config.get('DB_USER') or os.getenv('DB_USER', 'bot_user')
            password = (unquote(url.password) if url.password else None) \
                or self.config.get('DB_PASSWORD') or _get_db_password()
            database = url.path.lstrip('/') or self.config.get('DB_NAME') or os.getenv('DB_NAME', 'tradingbot')

            logger.info(f"Connecting to database at {host}:{port}/{database}")
            self.pool = await asyncpg.create_pool(
                host=host,
                port=port,
                user=user,
                password=password,
                database=database,
                min_size=int(self.config.get('DB_POOL_MIN', 2)),
                max_size=int(self.config.get('DB_POOL_MAX', 8)),
                max_queries=self.config.get('DB_MAX_QUERIES', 50000),
                max_inactive_connection_lifetime=self.config.get('DB_CONN_LIFETIME', 300),
                command_timeout=self.config.get('DB_COMMAND_TIMEOUT', 60),
                timeout=30,
            )

            await self._run_migrations()

            self.is_connected = True
            logger.info("✅ Successfully connected to PostgreSQL database")
            
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            if self.pool:
                self.pool.terminate()
                self.pool = None
            raise
    
    async def disconnect(self) -> None:
        """Close database connection pool."""
        if self.pool:
            await self.pool.close()
            self.is_connected = False
            logger.info("Disconnected from database")
    
    @asynccontextmanager
    async def acquire(self):
        """Acquire a connection from the pool."""
        async with self.pool.acquire() as connection:
            yield connection

    @asynccontextmanager
    async def transaction(self):
        """
        Transaction context manager for ACID guarantees.

        Wraps multi-step database operations in a transaction to ensure:
        - Atomicity: All operations succeed or all fail
        - Consistency: Database remains in valid state
        - Isolation: Concurrent transactions don't interfere
        - Durability: Committed changes are permanent

        Usage:
            async with db.transaction() as conn:
                await conn.execute("INSERT INTO trades ...")
                await conn.execute("UPDATE portfolio ...")
                # Auto-commit on success, auto-rollback on exception
        """
        async with self.pool.acquire() as connection:
            async with connection.transaction():
                yield connection

    async def fetch_all(self, query: str, *args):
        """
        Execute a SELECT query and return all results.

        Args:
            query: SQL query string
            *args: Query parameters

        Returns:
            List of Row objects from asyncpg
        """
        if not self.pool or not self.is_connected:
            return []

        async with self.pool.acquire() as conn:
            return await conn.fetch(query, *args)

    async def fetch_one(self, query: str, *args):
        """
        Execute a SELECT query and return a single result.

        Args:
            query: SQL query string
            *args: Query parameters

        Returns:
            Single Row object from asyncpg or None
        """
        if not self.pool or not self.is_connected:
            return None

        async with self.pool.acquire() as conn:
            return await conn.fetchrow(query, *args)

    async def execute(self, query: str, *args):
        """
        Execute a query (INSERT, UPDATE, DELETE).

        Args:
            query: SQL query string
            *args: Query parameters

        Returns:
            Query result status
        """
        if not self.pool or not self.is_connected:
            return None

        async with self.pool.acquire() as conn:
            return await conn.execute(query, *args)

    async def _run_migrations(self) -> None:
        """Bring the schema up to date. In Docker the entrypoint has already
        done it, and refuses to start the bot when it fails."""
        from data.migration_manager import MigrationManager
        try:
            applied = await MigrationManager(self.pool).run_migrations()
            if applied:
                logger.info(f"Applied {applied} migration(s)")
        except Exception as e:
            logger.error(f"❌ Migrations failed, the schema may be out of date: {e}")

    async def save_trade(self, trade: Dict[str, Any]) -> str:
        """Save a trade record to the database."""
        
        # ✅ Helper function to prevent database numeric overflow
        def safe_float(value, default=0.0, max_val=1e11):
            """Ensure float values don't overflow database precision (max 10^12)"""
            try:
                f = float(value) if value is not None else default
                return min(max(-max_val, f), max_val)
            except (ValueError, TypeError):
                return default
        
        async with self.acquire() as conn:
            result = await conn.fetchrow("""
                INSERT INTO trades (
                    trade_id, token_address, chain, side, entry_price, exit_price,
                    amount, usd_value, gas_fee, slippage, profit_loss, profit_loss_percentage,
                    strategy, risk_score, ml_confidence, entry_timestamp, exit_timestamp,
                    status, metadata
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19)
                RETURNING id, trade_id
            """,
                trade['trade_id'], 
                trade['token_address'], 
                trade['chain'],
                trade['side'], 
                safe_float(trade['entry_price']),
                safe_float(trade.get('exit_price')),
                safe_float(trade['amount']),
                safe_float(trade['usd_value']),
                safe_float(trade.get('gas_fee')),
                safe_float(trade.get('slippage')),
                safe_float(trade.get('profit_loss')),
                safe_float(trade.get('profit_loss_percentage')),
                trade['strategy'],
                safe_float(trade.get('risk_score')),
                safe_float(trade.get('ml_confidence')),
                trade['entry_timestamp'], 
                trade.get('exit_timestamp'),
                trade.get('status', 'open'),
                _dumps(trade.get('metadata', {}))
            )
            
            logger.info(f"Saved trade: {result['trade_id']}")
            return result['trade_id']
    
    async def update_trade(self, trade_id: Union[str, int], updates: Dict[str, Any]) -> bool:
        """Update an existing trade record."""
        async with self.acquire() as conn:
            # Build update query dynamically
            set_clauses = []
            values = []
            for i, (key, value) in enumerate(updates.items(), 1):
                _check_column(key)
                if key == 'metadata':
                    set_clauses.append(f"{key} = ${i}::jsonb")
                    values.append(_dumps(value))
                else:
                    set_clauses.append(f"{key} = ${i}")
                    values.append(value)
            
            # ✅ Convert trade_id to appropriate type based on what we're matching
            # If trade_id is an integer, we're matching against 'id' column
            # If it's a string, we're matching against 'trade_id' column
            if isinstance(trade_id, int):
                # Match by integer id column
                values.append(trade_id)
                query = f"""
                    UPDATE trades 
                    SET {', '.join(set_clauses)}, updated_at = NOW()
                    WHERE id = ${len(values)}
                """
            else:
                # Match by text trade_id column
                values.append(str(trade_id))
                query = f"""
                    UPDATE trades 
                    SET {', '.join(set_clauses)}, updated_at = NOW()
                    WHERE trade_id = ${len(values)}
                """
            
            result = await conn.execute(query, *values)
            return result != "UPDATE 0"
    
    async def save_position(self, position: Dict[str, Any]) -> str:
        """Save a position record to the database."""
        async with self.acquire() as conn:
            result = await conn.fetchrow("""
                INSERT INTO positions (
                    position_id, token_address, chain, entry_price, current_price,
                    stop_loss, take_profit, amount, usd_value, unrealized_pnl,
                    unrealized_pnl_percentage, risk_score, correlation_score,
                    opened_at, status, metadata
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
                RETURNING id, position_id
            """,
                position['position_id'], position['token_address'], position['chain'],
                position['entry_price'], position.get('current_price'),
                position.get('stop_loss'),
                _dumps(position.get('take_profit', [])),
                position['amount'], position['usd_value'],
                position.get('unrealized_pnl'), position.get('unrealized_pnl_percentage'),
                position.get('risk_score'), position.get('correlation_score'),
                position['opened_at'], position.get('status', 'open'),
                _dumps(position.get('metadata', {}))
            )
            
            logger.info(f"Saved position: {result['position_id']}")
            return result['position_id']
    
    async def update_position(self, position_id: str, updates: Dict[str, Any]) -> bool:
        """Update an existing position."""
        async with self.acquire() as conn:
            # Build update query
            set_clauses = []
            values = []
            for i, (key, value) in enumerate(updates.items(), 1):
                _check_column(key)
                if key in ['metadata', 'take_profit']:
                    set_clauses.append(f"{key} = ${i}::jsonb")
                    values.append(_dumps(value))
                else:
                    set_clauses.append(f"{key} = ${i}")
                    values.append(value)
            
            values.append(position_id)
            query = f"""
                UPDATE positions 
                SET {', '.join(set_clauses)}, last_updated = NOW()
                WHERE position_id = ${len(values)}
            """
            
            result = await conn.execute(query, *values)
            return result != "UPDATE 0"
    
    async def save_market_data(self, data: Dict[str, Any]) -> None:
        """Save market data point to time-series table."""
        async with self.acquire() as conn:
            await conn.execute("""
                INSERT INTO market_data (
                    time, token_address, chain, price, volume_24h, volume_5m,
                    liquidity_usd, market_cap, holders, buy_count_5m, sell_count_5m,
                    unique_buyers_5m, unique_sellers_5m, price_change_5m,
                    price_change_1h, price_change_24h, metadata
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17)
                ON CONFLICT (time, token_address, chain) DO UPDATE
                SET price = EXCLUDED.price,
                    volume_24h = EXCLUDED.volume_24h,
                    volume_5m = EXCLUDED.volume_5m,
                    liquidity_usd = EXCLUDED.liquidity_usd,
                    market_cap = EXCLUDED.market_cap,
                    holders = EXCLUDED.holders,
                    buy_count_5m = EXCLUDED.buy_count_5m,
                    sell_count_5m = EXCLUDED.sell_count_5m,
                    unique_buyers_5m = EXCLUDED.unique_buyers_5m,
                    unique_sellers_5m = EXCLUDED.unique_sellers_5m,
                    price_change_5m = EXCLUDED.price_change_5m,
                    price_change_1h = EXCLUDED.price_change_1h,
                    price_change_24h = EXCLUDED.price_change_24h,
                    metadata = EXCLUDED.metadata
            """,
                data['time'], data['token_address'], data['chain'],
                data['price'], data.get('volume_24h'), data.get('volume_5m'),
                data.get('liquidity_usd'), data.get('market_cap'),
                data.get('holders'), data.get('buy_count_5m'),
                data.get('sell_count_5m'), data.get('unique_buyers_5m'),
                data.get('unique_sellers_5m'), data.get('price_change_5m'),
                data.get('price_change_1h'), data.get('price_change_24h'),
                _dumps(data.get('metadata', {}))
            )
    
    async def save_market_data_batch(self, data_points: List[Dict[str, Any]]) -> None:
        """Save multiple market data points efficiently."""
        async with self.acquire() as conn:
            # Prepare data for batch insert
            records = [
                (
                    d['time'], d['token_address'], d['chain'], d['price'],
                    d.get('volume_24h'), d.get('volume_5m'), d.get('liquidity_usd'),
                    d.get('market_cap'), d.get('holders'), d.get('buy_count_5m'),
                    d.get('sell_count_5m'), d.get('unique_buyers_5m'),
                    d.get('unique_sellers_5m'), d.get('price_change_5m'),
                    d.get('price_change_1h'), d.get('price_change_24h'),
                    _dumps(d.get('metadata', {}))
                )
                for d in data_points
            ]
            
            await conn.copy_records_to_table(
                'market_data',
                records=records,
                columns=[
                    'time', 'token_address', 'chain', 'price', 'volume_24h',
                    'volume_5m', 'liquidity_usd', 'market_cap', 'holders',
                    'buy_count_5m', 'sell_count_5m', 'unique_buyers_5m',
                    'unique_sellers_5m', 'price_change_5m', 'price_change_1h',
                    'price_change_24h', 'metadata'
                ]
            )
            
            logger.debug(f"Saved {len(data_points)} market data points")
    
    async def get_historical_data(
        self,
        token: str,
        timeframe: str = '1h',
        chain: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """Candles for a token from market_data, newest first.

        Args:
            token: Token address
            timeframe: 1m, 5m, 15m, 30m, 1h, 4h or 1d
            chain: Restrict to one chain; None takes whichever has data
        """
        async with self.acquire() as conn:
            rows = await conn.fetch("""
                SELECT
                    date_bin($1, time, TIMESTAMPTZ '2000-01-01') AS bucket,
                    (array_agg(price ORDER BY time))[1] AS open,
                    max(price) AS high,
                    min(price) AS low,
                    (array_agg(price ORDER BY time DESC))[1] AS close,
                    avg(volume_5m) AS volume,
                    avg(liquidity_usd) AS liquidity,
                    avg(holders) AS holders,
                    (array_agg(price_change_5m ORDER BY time DESC))[1] AS price_change_5m,
                    (array_agg(price_change_1h ORDER BY time DESC))[1] AS price_change_1h,
                    (array_agg(price_change_24h ORDER BY time DESC))[1] AS price_change_24h
                FROM market_data
                WHERE token_address = $2 AND ($3::text IS NULL OR chain = $3)
                    AND time > NOW() - INTERVAL '30 days'
                GROUP BY bucket
                ORDER BY bucket DESC
                LIMIT $4
            """, _CANDLE_SIZES.get(timeframe, timedelta(hours=1)), token, chain, limit)
            return [dict(row) for row in rows]

    async def get_active_positions(self) -> List[Dict[str, Any]]:
        """Get all active trading positions."""
        async with self.acquire() as conn:
            rows = await conn.fetch("""
                SELECT * FROM positions
                WHERE status = 'open'
                ORDER BY opened_at DESC
            """)
            
            return [dict(row) for row in rows]
    
    async def get_recent_trades(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent trades."""
        if not self.pool or not self.is_connected:
            return []
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT *
                FROM trades
                ORDER BY entry_timestamp DESC
                LIMIT $1
            """, limit)
            
            return [dict(row) for row in rows]

    async def get_closed_trades(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get closed trades (positions that have been exited)."""
        if not self.pool or not self.is_connected:
            return []
        
        async with self.pool.acquire() as conn:
            rows = await conn.fetch("""
                SELECT *
                FROM trades
                WHERE status = 'closed' 
                AND side = 'buy'
                AND exit_timestamp IS NOT NULL
                ORDER BY exit_timestamp DESC
                LIMIT $1
            """, limit)
            
            return [dict(row) for row in rows]
    
    async def save_token_analysis(self, analysis: Dict[str, Any]) -> None:
        """Save token analysis results."""
        async with self.acquire() as conn:
            await conn.execute("""
                INSERT INTO token_analysis (
                    token_address, chain, analysis_timestamp, risk_score,
                    honeypot_risk, rug_probability, pump_probability,
                    liquidity_score, holder_score, contract_score,
                    developer_score, social_score, technical_score,
                    volume_score, metadata
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                ON CONFLICT (token_address, chain, analysis_timestamp) DO UPDATE
                SET risk_score = EXCLUDED.risk_score,
                    honeypot_risk = EXCLUDED.honeypot_risk,
                    rug_probability = EXCLUDED.rug_probability,
                    pump_probability = EXCLUDED.pump_probability,
                    liquidity_score = EXCLUDED.liquidity_score,
                    holder_score = EXCLUDED.holder_score,
                    contract_score = EXCLUDED.contract_score,
                    developer_score = EXCLUDED.developer_score,
                    social_score = EXCLUDED.social_score,
                    technical_score = EXCLUDED.technical_score,
                    volume_score = EXCLUDED.volume_score,
                    metadata = EXCLUDED.metadata
            """,
                analysis['token_address'], analysis['chain'],
                analysis['analysis_timestamp'], analysis.get('risk_score'),
                analysis.get('honeypot_risk'), analysis.get('rug_probability'),
                analysis.get('pump_probability'), analysis.get('liquidity_score'),
                analysis.get('holder_score'), analysis.get('contract_score'),
                analysis.get('developer_score'), analysis.get('social_score'),
                analysis.get('technical_score'), analysis.get('volume_score'),
                _dumps(analysis.get('metadata', {}))
            )
    
    async def get_token_analysis(
        self,
        token_address: str,
        chain: str = 'ethereum',
        hours_back: int = 24
    ) -> List[Dict[str, Any]]:
        """Get recent token analysis results."""
        async with self.acquire() as conn:
            rows = await conn.fetch("""
                SELECT * FROM token_analysis
                WHERE token_address = $1 AND chain = $2
                    AND analysis_timestamp > NOW() - make_interval(hours => $3)
                ORDER BY analysis_timestamp DESC
            """, token_address, chain, int(hours_back))
            
            return [dict(row) for row in rows]
    
    async def save_performance_metrics(self, metrics: Dict[str, Any]) -> None:
        """Save performance metrics snapshot."""
        async with self.acquire() as conn:
            await conn.execute("""
                INSERT INTO performance_metrics (
                    period, start_date, end_date, total_trades,
                    winning_trades, losing_trades, total_pnl,
                    total_pnl_percentage, sharpe_ratio, sortino_ratio,
                    calmar_ratio, max_drawdown, win_rate, avg_win,
                    avg_loss, best_trade, worst_trade, var_95,
                    cvar_95, metadata
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                         $11, $12, $13, $14, $15, $16, $17, $18, $19, $20)
            """,
                metrics['period'], metrics['start_date'], metrics['end_date'],
                metrics['total_trades'], metrics['winning_trades'],
                metrics['losing_trades'], metrics['total_pnl'],
                metrics['total_pnl_percentage'], metrics.get('sharpe_ratio'),
                metrics.get('sortino_ratio'), metrics.get('calmar_ratio'),
                metrics.get('max_drawdown'), metrics['win_rate'],
                metrics.get('avg_win'), metrics.get('avg_loss'),
                metrics.get('best_trade'), metrics.get('worst_trade'),
                metrics.get('var_95'), metrics.get('cvar_95'),
                _dumps(metrics.get('metadata', {}))
            )
    
    async def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        async with self.acquire() as conn:
            stats = {}
            
            # Table sizes
            tables = ['trades', 'positions', 'market_data', 'alerts', 'token_analysis']
            for table in tables:
                result = await conn.fetchrow(f"SELECT COUNT(*) as count FROM {table}")
                stats[f"{table}_count"] = result['count']
            
            # Active positions
            result = await conn.fetchrow(
                "SELECT COUNT(*) as count FROM positions WHERE status = 'open'"
            )
            stats['active_positions'] = result['count']
            
            # Today's trades
            result = await conn.fetchrow("""
                SELECT COUNT(*) as count FROM trades 
                WHERE entry_timestamp > NOW() - INTERVAL '24 hours'
            """)
            stats['trades_24h'] = result['count']
            
            # Database size
            result = await conn.fetchrow("""
                SELECT pg_database_size(current_database()) as size
            """)
            stats['db_size_mb'] = result['size'] / (1024 * 1024)
            
            return stats

    async def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary from database"""
        try:
            if not self.pool or not self.is_connected:
                return {'error': 'Database not connected'}
            
            async with self.pool.acquire() as conn:
                # Get all closed trades
                trades = await conn.fetch("""
                    SELECT 
                        COUNT(*) as total_trades,
                        COUNT(*) FILTER (WHERE profit_loss > 0) as winning_trades,
                        COUNT(*) FILTER (WHERE profit_loss <= 0) as losing_trades,
                        SUM(profit_loss) as total_pnl,
                        AVG(profit_loss) as avg_pnl,
                        AVG(profit_loss) FILTER (WHERE profit_loss > 0) as avg_win,
                        AVG(profit_loss) FILTER (WHERE profit_loss <= 0) as avg_loss,
                        MAX(profit_loss) as best_trade,
                        MIN(profit_loss) as worst_trade
                    FROM trades
                    WHERE status = 'closed' AND side = 'buy'
                      AND COALESCE(metadata->>'excluded', 'false') <> 'true'
                """)
                
                row = trades[0] if trades else None
                if not row:
                    return {
                        'total_trades': 0,
                        'winning_trades': 0,
                        'losing_trades': 0,
                        'total_pnl': 0,
                        'win_rate': 0,
                        'message': 'No closed trades yet'
                    }
                
                total = row['total_trades'] or 0
                wins = row['winning_trades'] or 0
                losses = row['losing_trades'] or 0
                
                return {
                    'total_trades': total,
                    'winning_trades': wins,
                    'losing_trades': losses,
                    'win_rate': (wins / total * 100) if total > 0 else 0,
                    'total_pnl': float(row['total_pnl'] or 0),
                    'avg_pnl': float(row['avg_pnl'] or 0),
                    'avg_win': float(row['avg_win'] or 0),
                    'avg_loss': float(row['avg_loss'] or 0),
                    'best_trade': float(row['best_trade'] or 0),
                    'worst_trade': float(row['worst_trade'] or 0),
                    'active_positions': len(self.active_positions) if hasattr(self, 'active_positions') else 0,
                    'positions_on_cooldown': len(self.recently_closed) if hasattr(self, 'recently_closed') else 0
                }
        except Exception as e:
            logger.error(f"Error getting performance summary: {e}")
            return {'error': str(e)}

    async def find_trade_by_token(self, token_address: str) -> Optional[int]:
        """
        Find most recent trade ID by token address
        
        Args:
            token_address: Token contract address
            
        Returns:
            Trade ID if found, None otherwise
        """
        try:
            query = """
                SELECT id FROM trades 
                WHERE token_address = $1 
                ORDER BY created_at DESC 
                LIMIT 1
            """
            result = await self.pool.fetchval(query, token_address)
            
            if result:
                logger.debug(f"Found trade {result} for token {token_address}")
            else:
                logger.warning(f"No trade found for token {token_address}")
                
            return result
            
        except Exception as e:
            logger.error(f"Error finding trade by token {token_address}: {e}")
            return None

    async def find_position_by_token(self, token_address: str) -> Optional[int]:
        """
        Find most recent position ID by token address
        
        Args:
            token_address: Token contract address
            
        Returns:
            Position ID if found, None otherwise
        """
        try:
            query = """
                SELECT id FROM positions 
                WHERE token_address = $1 
                ORDER BY opened_at DESC 
                LIMIT 1
            """
            result = await self.pool.fetchval(query, token_address)
            
            if result:
                logger.debug(f"Found position {result} for token {token_address}")
            else:
                logger.warning(f"No position found for token {token_address}")
                
            return result
            
        except Exception as e:
            logger.error(f"Error finding position by token {token_address}: {e}")
            return None