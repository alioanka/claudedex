"""
Performance Tracker and Logger for DexScreener Trading Bot
Comprehensive performance analytics and structured logging system
"""

import asyncio
import copy
import logging
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from decimal import Decimal
from enum import Enum
import statistics
import numpy as np
from collections import defaultdict, deque
import sqlite3
from pathlib import Path
import sys
import traceback
import uuid

# Custom log levels
TRADE_LOG = 25  # Between INFO and WARNING
PROFIT_LOG = 26
LOSS_LOG = 27

logging.addLevelName(TRADE_LOG, "TRADE")
logging.addLevelName(PROFIT_LOG, "PROFIT")
logging.addLevelName(LOSS_LOG, "LOSS")

logger = logging.getLogger(__name__)


# ==============================================================================
# PATCH 1: Add Port Scanner Filter Class
# Location: Add after imports, before setup_logging() function
# ==============================================================================

class IgnorePortScannersFilter(logging.Filter):
    """
    Filter to ignore harmless port scanner errors from aiohttp
    
    These errors occur when bots/scanners try non-HTTP protocols
    on your HTTP port (SSL, SSH, SOCKS, etc.)
    
    They are completely harmless and just noise in the logs.
    """
    
    # Patterns to ignore
    IGNORED_PATTERNS = [
        'BadStatusLine',          # Generic bad HTTP
        'Invalid method encountered',  # Non-HTTP protocol attempts
        'Error handling request', # Generic aiohttp error wrapper
    ]
    
    # Byte patterns from port scanners (hex representation)
    SCANNER_BYTES = [
        '\\x16\\x03\\x01',  # SSL/TLS handshake
        '\\x04\\x01',       # SOCKS4 request
        '\\x05\\x01',       # SOCKS5 request
        'SSH-2.0',          # SSH scanner
        'GET / HTTP',       # Sometimes legitimate but often scanners
    ]
    
    def filter(self, record: logging.LogRecord) -> bool:
        """
        Return False to filter out (not log) the record
        Return True to allow the record to be logged
        
        Args:
            record: Log record to evaluate
            
        Returns:
            False if record should be filtered, True otherwise
        """
        # Only filter aiohttp.server logger
        if 'aiohttp.server' not in record.name:
            return True  # Allow all non-aiohttp logs
        
        # Get the log message
        message = record.getMessage() if hasattr(record, 'getMessage') else str(record.msg)
        
        # Check if it's a port scanner error
        for pattern in self.IGNORED_PATTERNS:
            if pattern in message:
                # Check if any scanner byte pattern is in the message
                for scanner_byte in self.SCANNER_BYTES:
                    if scanner_byte in message:
                        # This is a port scanner - filter it out
                        return False
                        
                # Also filter if it mentions "Invalid method" with byte sequences
                if 'Invalid method' in message and ("b'" in message or 'b"' in message):
                    return False
        
        # Allow all other aiohttp errors through
        return True

class MetricType(Enum):
    """Types of performance metrics"""
    RETURN = "return"
    RISK = "risk"
    EFFICIENCY = "efficiency"
    VOLUME = "volume"
    WIN_RATE = "win_rate"
    DRAWDOWN = "drawdown"

@dataclass
class TradeRecord:
    """Complete trade record"""
    trade_id: str
    timestamp: datetime
    token_address: str
    token_symbol: str
    strategy: str
    signal_id: Optional[str]
    
    # Entry
    entry_time: datetime
    entry_price: Decimal
    entry_amount: Decimal
    entry_value: Decimal
    entry_fees: Decimal
    
    # Exit
    exit_time: datetime
    exit_price: Decimal
    exit_amount: Decimal
    exit_value: Decimal
    exit_fees: Decimal
    
    # Performance
    pnl: Decimal
    pnl_percent: float
    roi: float
    holding_period: timedelta
    max_profit: Decimal
    max_loss: Decimal
    
    # Risk metrics
    risk_score: float
    sharpe_contribution: float
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class PerformanceSnapshot:
    """Performance snapshot at a point in time"""
    timestamp: datetime
    period: str  # hourly, daily, weekly, monthly
    
    # Returns
    period_return: float
    cumulative_return: float
    
    # P&L
    period_pnl: Decimal
    cumulative_pnl: Decimal
    
    # Risk metrics
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    
    # Trading metrics
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    profit_factor: float
    expectancy: Decimal
    
    # Volume metrics
    volume_traded: Decimal
    fees_paid: Decimal
    
    # Efficiency
    avg_holding_time: Optional[timedelta]
    trades_per_day: float
    
    # By strategy breakdown
    strategy_performance: Dict[str, Dict] = field(default_factory=dict)

class PerformanceTracker:
    """
    Comprehensive performance tracking and analytics
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize performance tracker"""
        self.config = config or self._default_config()
        
        # Trade records
        self.trades: List[TradeRecord] = []
        self.trades_by_date: Dict[date, List[TradeRecord]] = defaultdict(list)
        self.trades_by_strategy: Dict[str, List[TradeRecord]] = defaultdict(list)
        
        # Performance snapshots
        self.hourly_snapshots: deque = deque(maxlen=24*7)  # 1 week
        self.daily_snapshots: deque = deque(maxlen=365)    # 1 year
        self.weekly_snapshots: deque = deque(maxlen=52)    # 1 year
        self.monthly_snapshots: deque = deque(maxlen=24)   # 2 years
        
        # Real-time metrics
        self.current_metrics = self._initialize_metrics()
        
        # Database
        self.db_path = Path(self.config["db_path"])
        self._init_database()
        
        # Start background tasks
        asyncio.create_task(self._calculate_snapshots())
        asyncio.create_task(self._persist_data())
    
    def _default_config(self) -> Dict:
        """Default configuration"""
        return {
            "db_path": "data/performance.db",
            "snapshot_intervals": {
                "hourly": 3600,
                "daily": 86400,
                "weekly": 604800,
                "monthly": 2592000
            },
            "persist_interval": 300,  # 5 minutes
            "benchmark_returns": 0.0,  # Risk-free rate for Sharpe
            "min_trades_for_stats": 10,
            "outlier_threshold": 3.0,  # Standard deviations
        }
    
    def _initialize_metrics(self) -> Dict:
        """Initialize current metrics"""
        return {
            "total_trades": 0,
            "open_trades": 0,
            "total_pnl": Decimal("0"),
            "total_fees": Decimal("0"),
            "total_volume": Decimal("0"),
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "current_drawdown": 0.0,
            "peak_value": Decimal("10000"),  # Starting capital
            "current_value": Decimal("10000"),
            "best_trade": None,
            "worst_trade": None,
            "longest_winning_streak": 0,
            "longest_losing_streak": 0,
            "current_streak": 0,
            "avg_win": Decimal("0"),
            "avg_loss": Decimal("0"),
            "largest_win": Decimal("0"),
            "largest_loss": Decimal("0"),
            "avg_holding_time": timedelta(0),
            "strategy_metrics": {}
        }
    
    def _init_database(self):
        """Initialize SQLite database"""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        conn = sqlite3.connect(str(self.db_path))
        cursor = conn.cursor()
        
        # Create trades table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                timestamp TEXT,
                token_address TEXT,
                token_symbol TEXT,
                strategy TEXT,
                signal_id TEXT,
                entry_time TEXT,
                entry_price REAL,
                entry_amount REAL,
                entry_value REAL,
                entry_fees REAL,
                exit_time TEXT,
                exit_price REAL,
                exit_amount REAL,
                exit_value REAL,
                exit_fees REAL,
                pnl REAL,
                pnl_percent REAL,
                roi REAL,
                holding_period_seconds INTEGER,
                max_profit REAL,
                max_loss REAL,
                risk_score REAL,
                sharpe_contribution REAL,
                metadata TEXT
            )
        """)
        
        # Create snapshots table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS snapshots (
                timestamp TEXT,
                period TEXT,
                period_return REAL,
                cumulative_return REAL,
                period_pnl REAL,
                cumulative_pnl REAL,
                volatility REAL,
                sharpe_ratio REAL,
                sortino_ratio REAL,
                calmar_ratio REAL,
                max_drawdown REAL,
                var_95 REAL,
                cvar_95 REAL,
                total_trades INTEGER,
                winning_trades INTEGER,
                losing_trades INTEGER,
                win_rate REAL,
                profit_factor REAL,
                expectancy REAL,
                volume_traded REAL,
                fees_paid REAL,
                avg_holding_seconds INTEGER,
                trades_per_day REAL,
                strategy_performance TEXT,
                PRIMARY KEY (timestamp, period)
            )
        """)
        
        # Create indices
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_snapshots_period ON snapshots(period)")
        
        conn.commit()
        conn.close()
    
    def record_trade(self, trade: TradeRecord):
        """Record completed trade"""
        try:
            # Add to memory
            self.trades.append(trade)
            self.trades_by_date[trade.exit_time.date()].append(trade)
            self.trades_by_strategy[trade.strategy].append(trade)
            
            # Update metrics
            self._update_metrics(trade)
            
            # Log trade
            self._log_trade(trade)
            
        except Exception as e:
            logger.error(f"Error recording trade: {e}")
    
    def _update_metrics(self, trade: TradeRecord):
        """Update real-time metrics with new trade"""
        metrics = self.current_metrics
        
        # Update counts
        metrics["total_trades"] += 1
        metrics["total_pnl"] += trade.pnl
        metrics["total_fees"] += trade.entry_fees + trade.exit_fees
        metrics["total_volume"] += trade.entry_value + trade.exit_value
        
        # Update win/loss stats
        if trade.pnl > 0:
            metrics["win_rate"] = (
                metrics.get("winning_trades", 0) + 1
            ) / metrics["total_trades"]
            
            if metrics["current_streak"] > 0:
                metrics["current_streak"] += 1
            else:
                metrics["current_streak"] = 1
            
            metrics["longest_winning_streak"] = max(
                metrics["longest_winning_streak"],
                metrics["current_streak"]
            )
            
            # Update average win
            wins = [t.pnl for t in self.trades if t.pnl > 0]
            metrics["avg_win"] = sum(wins) / len(wins) if wins else Decimal("0")
            metrics["largest_win"] = max(metrics["largest_win"], trade.pnl)
            
        else:
            if metrics["current_streak"] < 0:
                metrics["current_streak"] -= 1
            else:
                metrics["current_streak"] = -1
            
            metrics["longest_losing_streak"] = max(
                metrics["longest_losing_streak"],
                abs(metrics["current_streak"])
            )
            
            # Update average loss
            losses = [abs(t.pnl) for t in self.trades if t.pnl <= 0]
            metrics["avg_loss"] = sum(losses) / len(losses) if losses else Decimal("0")
            metrics["largest_loss"] = min(metrics["largest_loss"], trade.pnl)
        
        # Update best/worst trade
        if not metrics["best_trade"] or trade.roi > metrics["best_trade"].roi:
            metrics["best_trade"] = trade
        
        if not metrics["worst_trade"] or trade.roi < metrics["worst_trade"].roi:
            metrics["worst_trade"] = trade
        
        # Update profit factor
        total_wins = sum(t.pnl for t in self.trades if t.pnl > 0)
        total_losses = abs(sum(t.pnl for t in self.trades if t.pnl <= 0))
        metrics["profit_factor"] = float(total_wins / total_losses) if total_losses > 0 else 0
        
        # Update holding time
        holding_times = [t.holding_period for t in self.trades]
        if holding_times:
            metrics["avg_holding_time"] = sum(holding_times, timedelta()) / len(holding_times)
        
        # Update portfolio value
        metrics["current_value"] += trade.pnl
        
        # Update drawdown
        if metrics["current_value"] > metrics["peak_value"]:
            metrics["peak_value"] = metrics["current_value"]
            metrics["current_drawdown"] = 0
        else:
            metrics["current_drawdown"] = float(
                (metrics["peak_value"] - metrics["current_value"]) / metrics["peak_value"]
            )
            metrics["max_drawdown"] = max(metrics["max_drawdown"], metrics["current_drawdown"])
        
        # Update Sharpe ratio
        if len(self.trades) >= self.config["min_trades_for_stats"]:
            returns = [float(t.pnl / t.entry_value) for t in self.trades]
            if len(returns) > 1:
                avg_return = statistics.mean(returns)
                std_return = statistics.stdev(returns)
                risk_free_rate = self.config["benchmark_returns"]
                
                if std_return > 0:
                    metrics["sharpe_ratio"] = (avg_return - risk_free_rate) / std_return * np.sqrt(252)
        
        # Update strategy metrics
        if trade.strategy not in metrics["strategy_metrics"]:
            metrics["strategy_metrics"][trade.strategy] = {
                "trades": 0,
                "pnl": Decimal("0"),
                "win_rate": 0.0,
                "avg_return": 0.0
            }
        
        strategy_metrics = metrics["strategy_metrics"][trade.strategy]
        strategy_metrics["trades"] += 1
        strategy_metrics["pnl"] += trade.pnl
        
        strategy_trades = self.trades_by_strategy[trade.strategy]
        strategy_wins = sum(1 for t in strategy_trades if t.pnl > 0)
        strategy_metrics["win_rate"] = strategy_wins / len(strategy_trades) if strategy_trades else 0
        
        strategy_returns = [float(t.roi) for t in strategy_trades]
        strategy_metrics["avg_return"] = statistics.mean(strategy_returns) if strategy_returns else 0
    
    def _log_trade(self, trade: TradeRecord):
        """Log trade with custom level"""
        if trade.pnl > 0:
            level = PROFIT_LOG
            emoji = "💰"
        else:
            level = LOSS_LOG
            emoji = "💸"
        
        logger.log(
            level,
            f"{emoji} Trade {trade.trade_id}: {trade.token_symbol} "
            f"P&L: ${trade.pnl:.2f} ({trade.roi:.2%}) "
            f"Strategy: {trade.strategy}"
        )
    
    async def _calculate_snapshots(self):
        """Background task to calculate periodic snapshots"""
        while True:
            try:
                current_time = datetime.utcnow()
                
                # Hourly snapshot
                if not self.hourly_snapshots or \
                   (current_time - self.hourly_snapshots[-1].timestamp).total_seconds() >= 3600:
                    snapshot = self._create_snapshot("hourly")
                    self.hourly_snapshots.append(snapshot)
                
                # Daily snapshot
                if not self.daily_snapshots or \
                   (current_time - self.daily_snapshots[-1].timestamp).total_seconds() >= 86400:
                    snapshot = self._create_snapshot("daily")
                    self.daily_snapshots.append(snapshot)
                
                # Weekly snapshot
                if not self.weekly_snapshots or \
                   (current_time - self.weekly_snapshots[-1].timestamp).total_seconds() >= 604800:
                    snapshot = self._create_snapshot("weekly")
                    self.weekly_snapshots.append(snapshot)
                
                # Monthly snapshot
                if not self.monthly_snapshots or \
                   (current_time - self.monthly_snapshots[-1].timestamp).total_seconds() >= 2592000:
                    snapshot = self._create_snapshot("monthly")
                    self.monthly_snapshots.append(snapshot)
                
                await asyncio.sleep(3600)  # Check every hour
                
            except Exception as e:
                logger.error(f"Error calculating snapshots: {e}")
                await asyncio.sleep(3600)
    
    def _create_snapshot(self, period: str) -> PerformanceSnapshot:
        """Create performance snapshot"""
        metrics = self.current_metrics
        
        # Get period trades
        if period == "hourly":
            cutoff = datetime.utcnow() - timedelta(hours=1)
        elif period == "daily":
            cutoff = datetime.utcnow() - timedelta(days=1)
        elif period == "weekly":
            cutoff = datetime.utcnow() - timedelta(weeks=1)
        else:  # monthly
            cutoff = datetime.utcnow() - timedelta(days=30)
        
        period_trades = [t for t in self.trades if t.exit_time >= cutoff]
        
        # Calculate period metrics
        period_pnl = sum(t.pnl for t in period_trades)
        period_return = float(period_pnl / metrics["peak_value"]) if metrics["peak_value"] > 0 else 0
        
        # Risk metrics
        returns = [float(t.roi) for t in period_trades]
        volatility = statistics.stdev(returns) if len(returns) > 1 else 0
        
        # Sortino ratio (downside deviation)
        negative_returns = [r for r in returns if r < 0]
        downside_dev = statistics.stdev(negative_returns) if len(negative_returns) > 1 else 0
        sortino_ratio = (period_return / downside_dev) * np.sqrt(252) if downside_dev > 0 else 0
        
        # Calmar ratio (return / max drawdown)
        calmar_ratio = period_return / metrics["max_drawdown"] if metrics["max_drawdown"] > 0 else 0
        
        # VaR and CVaR
        if returns:
            sorted_returns = sorted(returns)
            var_index = int(len(sorted_returns) * 0.05)
            var_95 = abs(sorted_returns[var_index]) if var_index < len(sorted_returns) else 0
            cvar_95 = abs(statistics.mean(sorted_returns[:var_index])) if var_index > 0 else 0
        else:
            var_95 = cvar_95 = 0
        
        # Trading metrics
        period_wins = sum(1 for t in period_trades if t.pnl > 0)
        period_losses = len(period_trades) - period_wins
        period_win_rate = period_wins / len(period_trades) if period_trades else 0
        
        # Profit factor
        period_gross_profit = sum(t.pnl for t in period_trades if t.pnl > 0)
        period_gross_loss = abs(sum(t.pnl for t in period_trades if t.pnl <= 0))
        period_profit_factor = float(period_gross_profit / period_gross_loss) if period_gross_loss > 0 else 0
        
        # Expectancy
        period_expectancy = period_pnl / len(period_trades) if period_trades else Decimal("0")
        
        # Volume metrics
        period_volume = sum(t.entry_value + t.exit_value for t in period_trades)
        period_fees = sum(t.entry_fees + t.exit_fees for t in period_trades)
        
        # Efficiency
        if period_trades:
            avg_holding = sum(
                [t.holding_period for t in period_trades],
                timedelta()
            ) / len(period_trades)
            trades_per_day = len(period_trades) / max(
                (datetime.utcnow() - period_trades[0].exit_time).total_seconds() / 86400,
                1
            )
        else:
            avg_holding = None
            trades_per_day = 0
        
        # Strategy breakdown
        strategy_performance = {}
        for strategy, trades in self.trades_by_strategy.items():
            strategy_period_trades = [t for t in trades if t.exit_time >= cutoff]
            if strategy_period_trades:
                strategy_performance[strategy] = {
                    "trades": len(strategy_period_trades),
                    "pnl": float(sum(t.pnl for t in strategy_period_trades)),
                    "win_rate": sum(1 for t in strategy_period_trades if t.pnl > 0) / len(strategy_period_trades),
                    "avg_return": statistics.mean([t.roi for t in strategy_period_trades])
                }
        
        return PerformanceSnapshot(
            timestamp=datetime.utcnow(),
            period=period,
            period_return=period_return,
            cumulative_return=float(metrics["total_pnl"] / Decimal("10000")),
            period_pnl=period_pnl,
            cumulative_pnl=metrics["total_pnl"],
            volatility=volatility,
            sharpe_ratio=metrics["sharpe_ratio"],
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            max_drawdown=metrics["max_drawdown"],
            var_95=var_95,
            cvar_95=cvar_95,
            total_trades=len(period_trades),
            winning_trades=period_wins,
            losing_trades=period_losses,
            win_rate=period_win_rate,
            profit_factor=period_profit_factor,
            expectancy=period_expectancy,
            volume_traded=period_volume,
            fees_paid=period_fees,
            avg_holding_time=avg_holding,
            trades_per_day=trades_per_day,
            strategy_performance=strategy_performance
        )
    
    async def _persist_data(self):
        """Persist data to database"""
        while True:
            try:
                await asyncio.sleep(self.config.get("persist_interval", 300))
                
                conn = sqlite3.connect(str(self.db_path))
                cursor = conn.cursor()
                
                # Save recent trades
                for trade in self.trades[-100:]:  # Last 100 trades
                    cursor.execute("""
                        INSERT OR REPLACE INTO trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        trade.trade_id,
                        trade.timestamp.isoformat(),
                        trade.token_address,
                        trade.token_symbol,
                        trade.strategy,
                        trade.signal_id,
                        trade.entry_time.isoformat(),
                        float(trade.entry_price),
                        float(trade.entry_amount),
                        float(trade.entry_value),
                        float(trade.entry_fees),
                        trade.exit_time.isoformat(),
                        float(trade.exit_price),
                        float(trade.exit_amount),
                        float(trade.exit_value),
                        float(trade.exit_fees),
                        float(trade.pnl),
                        trade.pnl_percent,
                        trade.roi,
                        int(trade.holding_period.total_seconds()),
                        float(trade.max_profit),
                        float(trade.max_loss),
                        trade.risk_score,
                        trade.sharpe_contribution,
                        json.dumps(trade.metadata)
                    ))
                
                # Save recent snapshots
                all_snapshots = list(self.hourly_snapshots) + list(self.daily_snapshots) + \
                               list(self.weekly_snapshots) + list(self.monthly_snapshots)
                
                for snapshot in all_snapshots:
                    cursor.execute("""
                        INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        snapshot.timestamp.isoformat(),
                        snapshot.period,
                        snapshot.period_return,
                        snapshot.cumulative_return,
                        float(snapshot.period_pnl),
                        float(snapshot.cumulative_pnl),
                        snapshot.volatility,
                        snapshot.sharpe_ratio,
                        snapshot.sortino_ratio,
                        snapshot.calmar_ratio,
                        snapshot.max_drawdown,
                        snapshot.var_95,
                        snapshot.cvar_95,
                        snapshot.total_trades,
                        snapshot.winning_trades,
                        snapshot.losing_trades,
                        snapshot.win_rate,
                        snapshot.profit_factor,
                        float(snapshot.expectancy),
                        float(snapshot.volume_traded),
                        float(snapshot.fees_paid),
                        int(snapshot.avg_holding_time.total_seconds()) if snapshot.avg_holding_time else None,
                        snapshot.trades_per_day,
                        json.dumps(snapshot.strategy_performance)
                    ))
                
                conn.commit()
                conn.close()
                
            except Exception as e:
                logger.error(f"Error persisting data: {e}")
    
    def get_performance_report(self, period: str = "all") -> Dict:
        """Get comprehensive performance report"""
        if period == "all":
            trades = self.trades
        elif period == "daily":
            trades = [t for t in self.trades if t.exit_time.date() == date.today()]
        elif period == "weekly":
            week_start = date.today() - timedelta(days=date.today().weekday())
            trades = [t for t in self.trades if t.exit_time.date() >= week_start]
        elif period == "monthly":
            month_start = date.today().replace(day=1)
            trades = [t for t in self.trades if t.exit_time.date() >= month_start]
        else:
            trades = self.trades
        
        if not trades:
            return {"error": "No trades in period"}
        
        return {
            "period": period,
            "summary": {
                "total_trades": len(trades),
                "total_pnl": float(sum(t.pnl for t in trades)),
                "win_rate": sum(1 for t in trades if t.pnl > 0) / len(trades),
                "avg_return": statistics.mean([t.roi for t in trades]),
                "sharpe_ratio": self.current_metrics["sharpe_ratio"],
                "max_drawdown": self.current_metrics["max_drawdown"]
            },
            "trades": [
                {
                    "id": t.trade_id,
                    "symbol": t.token_symbol,
                    "pnl": float(t.pnl),
                    "roi": t.roi,
                    "strategy": t.strategy
                }
                for t in trades[-10:]  # Last 10 trades
            ],
            "by_strategy": self.current_metrics["strategy_metrics"]
        }


class StructuredLogger:
    """
    Structured logging system with multiple outputs
    """
    
    def __init__(self, name: str = "TradingBot", config: Optional[Dict] = None):
        """Initialize structured logger"""
        self.name = name
        
        # Always start with full default config
        default_config = self._default_config()
        
        # Merge provided config into defaults (doesn't replace, just updates)
        if config:
            default_config.update(config)
        
        self.config = default_config
        self.setup_logging()
        
    def _default_config(self) -> Dict:
        """Default logging configuration"""
        return {
            "log_level": "INFO",
            "log_dir": "logs",
            "max_file_size": 10 * 1024 * 1024,  # 10MB
            "backup_count": 10,
            "format": "json",  # json or text
            "outputs": ["console", "file", "database"],
            "performance_tracking": True,
            "error_tracking": True
        }
    
    
    def _get_formatter(self, output_type: str):
        """Get appropriate formatter for output type"""
        if self.config["format"] == "json" and output_type != "console":
            return JsonFormatter()
        elif output_type == "trade":
            return TradeFormatter()
        else:
            return ColoredFormatter() if output_type == "console" else StandardFormatter()

    def log_trade(self, trade: Dict) -> None:
        """
        Log trade information
        
        Args:
            trade: Dictionary containing trade details
        """
        # Create a logger if not exists
        trade_logger = logging.getLogger(f"{self.name}.trades")
        
        # Prepare trade data
        trade_data = {
            "trade_id": trade.get("trade_id", str(uuid.uuid4())),
            "timestamp": trade.get("timestamp", datetime.utcnow()).isoformat(),
            "symbol": trade.get("token_symbol", trade.get("symbol", "UNKNOWN")),
            "action": trade.get("action", "TRADE"),
            "pnl": float(trade.get("pnl", 0)),
            "roi": float(trade.get("roi", 0)),
            "strategy": trade.get("strategy", "unknown"),
            "entry_price": float(trade.get("entry_price", 0)),
            "exit_price": float(trade.get("exit_price", 0)),
            "amount": float(trade.get("entry_amount", 0))
        }
        
        # Create log record with trade data
        record = trade_logger.makeRecord(
            trade_logger.name,
            TRADE_LOG if trade_data["pnl"] >= 0 else LOSS_LOG,
            "trades",
            0,
            f"Trade executed: {trade_data['symbol']}",
            (),
            None
        )
        record.trade_data = trade_data
        
        # Log it
        trade_logger.handle(record)
        
        # Also log to standard logger
        if trade_data["pnl"] > 0:
            logger.info(
                f"✅ Profitable trade: {trade_data['symbol']} "
                f"P&L: ${trade_data['pnl']:.2f} ({trade_data['roi']:.2%})"
            )
        else:
            logger.info(
                f"❌ Loss trade: {trade_data['symbol']} "
                f"P&L: ${trade_data['pnl']:.2f} ({trade_data['roi']:.2%})"
            )
    
    def log_error(self, error: Exception, context: Dict) -> None:
        """
        Log error with context
        
        Args:
            error: Exception that occurred
            context: Dictionary containing error context
        """
        error_logger = logging.getLogger(f"{self.name}.errors")
        
        # Prepare error data
        error_data = {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "timestamp": datetime.utcnow().isoformat(),
            "context": context,
            "traceback": traceback.format_exc()
        }
        
        # Log with different severity based on error type
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            return  # Don't log these
        elif isinstance(error, (ValueError, TypeError, KeyError)):
            error_logger.warning(
                f"Validation error in {context.get('function', 'unknown')}: {error}",
                extra={"error_data": error_data}
            )
        elif isinstance(error, (ConnectionError, TimeoutError)):
            error_logger.error(
                f"Network error in {context.get('function', 'unknown')}: {error}",
                extra={"error_data": error_data}
            )
        else:
            error_logger.error(
                f"Unexpected error in {context.get('function', 'unknown')}: {error}",
                extra={"error_data": error_data},
                exc_info=True
            )
        
        # Also save to error log file if configured
        if self.config.get("error_tracking"):
            self._save_error_to_file(error_data)
    
    def log_performance(self, metrics: Dict) -> None:
        """
        Log performance metrics
        
        Args:
            metrics: Dictionary containing performance metrics
        """
        perf_logger = logging.getLogger(f"{self.name}.performance")
        
        # Prepare performance data
        perf_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "total_trades": metrics.get("total_trades", 0),
            "win_rate": metrics.get("win_rate", 0),
            "sharpe_ratio": metrics.get("sharpe_ratio", 0),
            "max_drawdown": metrics.get("max_drawdown", 0),
            "total_pnl": float(metrics.get("total_pnl", 0)),
            "profit_factor": metrics.get("profit_factor", 0),
            "current_value": float(metrics.get("current_value", 0))
        }
        
        # Log at INFO level
        perf_logger.info(
            f"Performance Update: Win Rate: {perf_data['win_rate']:.2%}, "
            f"Sharpe: {perf_data['sharpe_ratio']:.2f}, "
            f"Drawdown: {perf_data['max_drawdown']:.2%}",
            extra={"performance_data": perf_data}
        )
        
        # Check for warnings
        if perf_data["max_drawdown"] > 0.15:  # 15% drawdown warning
            perf_logger.warning(
                f"⚠️ High drawdown detected: {perf_data['max_drawdown']:.2%}"
            )
        
        if perf_data["win_rate"] < 0.4:  # Low win rate warning
            perf_logger.warning(
                f"⚠️ Low win rate: {perf_data['win_rate']:.2%}"
            )
    
    # In StructuredLogger class, remove the duplicate setup_logging method
    # Keep only this version:

    def setup_logging(self, config: Optional[Dict] = None) -> None:
        """
        Setup logging configuration
        
        Args:
            config: Optional configuration dictionary
        """
        # Update config if provided
        if config:
            self.config.update(config)
        
        log_dir = Path(self.config["log_dir"])
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Root logger
        logger = logging.getLogger()
        logger.setLevel(getattr(logging, self.config["log_level"]))
        
        # Remove existing handlers
        logger.handlers = []

        # Set higher level for noisy loggers
        logging.getLogger("aiohttp.server").setLevel(logging.CRITICAL)
        
        # Console handler
        if "console" in self.config["outputs"]:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(self._get_formatter("console"))
            console_handler.addFilter(IgnorePortScannersFilter())
            logger.addHandler(console_handler)
        
        # File handler
        if "file" in self.config["outputs"]:
            from logging.handlers import RotatingFileHandler
            
            file_handler = RotatingFileHandler(
                log_dir / f"{self.name}.log",
                maxBytes=self.config["max_file_size"],
                backupCount=self.config["backup_count"]
            )
            file_handler.setFormatter(self._get_formatter("file"))
            logger.addHandler(file_handler)
            
            # Separate error log
            if self.config["error_tracking"]:
                error_handler = RotatingFileHandler(
                    log_dir / f"{self.name}_errors.log",
                    maxBytes=self.config["max_file_size"],
                    backupCount=self.config["backup_count"]
                )
                error_handler.setLevel(logging.ERROR)
                error_handler.setFormatter(self._get_formatter("file"))
                error_handler.addFilter(IgnorePortScannersFilter())
                logger.addHandler(error_handler)
            
            # Separate trade log
            if self.config["performance_tracking"]:
                trade_handler = RotatingFileHandler(
                    log_dir / f"{self.name}_trades.log",
                    maxBytes=self.config["max_file_size"],
                    backupCount=self.config["backup_count"]
                )
                trade_handler.setLevel(TRADE_LOG)
                trade_handler.setFormatter(self._get_formatter("trade"))
                logger.addHandler(trade_handler)
        
        if config:
            logger.info(f"Logging reconfigured with: {config}")
    
    def _save_error_to_file(self, error_data: Dict) -> None:
        """Save error to dedicated error file"""
        try:
            error_file = Path(self.config["log_dir"]) / "errors.json"
            
            # Load existing errors or create new list
            if error_file.exists():
                with open(error_file, 'r') as f:
                    errors = json.load(f)
            else:
                errors = []
            
            # Add new error
            errors.append(error_data)
            
            # Keep only last 1000 errors
            errors = errors[-1000:]
            
            # Save back
            with open(error_file, 'w') as f:
                json.dump(errors, f, indent=2, default=str)
                
        except Exception as e:
            logger.error(f"Failed to save error to file: {e}")


class JsonFormatter(logging.Formatter):
    """JSON log formatter"""
    
    def format(self, record):
        log_obj = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        
        if hasattr(record, 'trade_data'):
            log_obj["trade"] = record.trade_data
        
        return json.dumps(log_obj)


class ColoredFormatter(logging.Formatter):
    """Colored console formatter"""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'TRADE': '\033[35m',     # Magenta
        'PROFIT': '\033[92m',    # Bright Green
        'LOSS': '\033[91m',      # Bright Red
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[41m'   # Red Background
    }
    RESET = '\033[0m'
    
    def format(self, record):
        # The other handlers format the same record: colour a copy.
        record = copy.copy(record)
        log_color = self.COLORS.get(record.levelname, '')
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        return super().format(record)


class StandardFormatter(logging.Formatter):
    """Standard text formatter"""
    
    def __init__(self):
        super().__init__(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )


class TradeFormatter(logging.Formatter):
    """Trade-specific formatter"""
    
    def format(self, record):
        if hasattr(record, 'trade_data'):
            trade = record.trade_data
            timestamp = datetime.fromtimestamp(record.created).strftime('%Y-%m-%d %H:%M:%S')
            return (
                f"{timestamp} | {trade['symbol']} | "
                f"{trade['action']} | P&L: ${trade['pnl']:.2f} | "
                f"ROI: {trade['roi']:.2%} | {trade['strategy']}"
            )
        return super().format(record)

#there is only one file provided as Performance Tracker & Logger System

def get_logger(name: str) -> logging.Logger:
    """Get or create a logger instance"""
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.DEBUG)
        
        try:
            formatter = ColoredFormatter(
                '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        except:
            formatter = logging.Formatter(
                '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def log_trade_entry(
    chain: str,
    symbol: str,
    token_address: str,
    trade_id: str,
    entry_price: float,
    amount: float,
    size_usd: float,
    reason: str = "opportunity_signal"
) -> None:
    """
    Log trade entry event to trades log file
    
    Args:
        chain: Blockchain network (e.g., 'BASE', 'ETHEREUM', 'BSC', 'SOLANA')
        symbol: Token symbol
        token_address: Contract address
        trade_id: Unique trade identifier
        entry_price: Entry price in USD
        amount: Token amount purchased
        size_usd: Position size in USD
        reason: Reason for entry (default: "opportunity_signal")
    """
    from pathlib import Path
    
    # Get or create trades logger
    trades_logger = logging.getLogger('TradingBot_trades')
    
    # Ensure handler exists
    if not trades_logger.handlers:
        log_file = Path("logs/dex_trading/TradingBot_trades.log")
        log_file.parent.mkdir(exist_ok=True)
        
        handler = logging.FileHandler(log_file)
        handler.setFormatter(logging.Formatter('%(message)s'))
        trades_logger.addHandler(handler)
        trades_logger.setLevel(logging.INFO)
        trades_logger.propagate = False
    
    # Human-readable log
    trades_logger.info(
        f"🟢 TRADE_ENTRY | {chain.upper()} | {symbol} ({token_address[:8]}...) | "
        f"Entry: ${entry_price:.4f} | Amount: {amount:.2f} | Size: ${size_usd:.2f}"
    )
    
    # Structured JSON log
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "type": "TRADE_ENTRY",
        "chain": chain.upper(),
        "symbol": symbol,
        "token_address": token_address,
        "trade_id": str(trade_id),
        "entry_price": float(entry_price),
        "amount": float(amount),
        "size_usd": float(size_usd),
        "reason": reason
    }
    
    trades_logger.info(json.dumps(log_data))


def log_trade_exit(
    chain: str,
    symbol: str,
    trade_id: str,
    entry_price: float,
    exit_price: float,
    profit_loss: float,
    pnl_pct: float,
    reason: str,
    hold_time_minutes: int = 0
) -> None:
    """
    Log trade exit event to trades log file
    
    Args:
        chain: Blockchain network (e.g., 'BASE', 'ETHEREUM', 'BSC', 'SOLANA')
        symbol: Token symbol
        trade_id: Unique trade identifier
        entry_price: Entry price in USD
        exit_price: Exit price in USD
        profit_loss: Profit or loss in USD
        pnl_pct: Profit or loss percentage
        reason: Exit reason (e.g., 'take_profit', 'stop_loss', 'manual_close')
        hold_time_minutes: How long position was held (minutes)
    """
    from pathlib import Path
    
    # Get or create trades logger
    trades_logger = logging.getLogger('TradingBot_trades')
    
    # Ensure handler exists
    if not trades_logger.handlers:
        log_file = Path("logs/dex_trading/TradingBot_trades.log")
        log_file.parent.mkdir(exist_ok=True)
        
        handler = logging.FileHandler(log_file)
        handler.setFormatter(logging.Formatter('%(message)s'))
        trades_logger.addHandler(handler)
        trades_logger.setLevel(logging.INFO)
        trades_logger.propagate = False
    
    # Format P&L with sign
    pnl_sign = "+" if profit_loss >= 0 else ""
    emoji = "🟢" if profit_loss >= 0 else "🔴"
    
    # Human-readable log
    trades_logger.info(
        f"{emoji} TRADE_EXIT | {chain.upper()} | {symbol} | "
        f"Entry: ${entry_price:.4f} → Exit: ${exit_price:.4f} | "
        f"P&L: ${pnl_sign}{profit_loss:.2f} ({pnl_sign}{pnl_pct:.1f}%) | "
        f"Reason: {reason}"
    )
    
    # Structured JSON log
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "type": "TRADE_EXIT",
        "chain": chain.upper(),
        "symbol": symbol,
        "trade_id": str(trade_id),
        "entry_price": float(entry_price),
        "exit_price": float(exit_price),
        "pnl_usd": float(profit_loss),
        "pnl_pct": float(pnl_pct),
        "reason": reason,
        "hold_time_minutes": hold_time_minutes
    }
    
    trades_logger.info(json.dumps(log_data))


def log_portfolio_update(
    balance_before: float,
    balance_after: float,
    trades_executed: int,
    wins: int,
    losses: int,
    total_pnl: float
) -> None:
    """
    Log portfolio performance update
    
    Args:
        balance_before: Balance before trade
        balance_after: Balance after trade
        trades_executed: Total number of trades executed
        wins: Number of winning trades
        losses: Number of losing trades
        total_pnl: Total profit/loss in USD
    """
    from pathlib import Path
    
    # Get or create trades logger
    trades_logger = logging.getLogger('TradingBot_trades')
    
    # Ensure handler exists
    if not trades_logger.handlers:
        log_file = Path("logs/dex_trading/TradingBot_trades.log")
        log_file.parent.mkdir(exist_ok=True)
        
        handler = logging.FileHandler(log_file)
        handler.setFormatter(logging.Formatter('%(message)s'))
        trades_logger.addHandler(handler)
        trades_logger.setLevel(logging.INFO)
        trades_logger.propagate = False
    
    # Calculate metrics
    change = balance_after - balance_before
    win_rate = (wins / trades_executed * 100) if trades_executed > 0 else 0
    total_pnl_pct = (total_pnl / balance_before * 100) if balance_before > 0 else 0
    
    # Format with signs
    change_sign = "+" if change >= 0 else ""
    pnl_sign = "+" if total_pnl >= 0 else ""
    
    # Human-readable log
    trades_logger.info(
        f"💰 PORTFOLIO_UPDATE | "
        f"Balance: ${balance_before:.2f} → ${balance_after:.2f} | "
        f"Trades: {trades_executed} | Wins: {wins} ({win_rate:.1f}%) | "
        f"Total P&L: ${pnl_sign}{total_pnl:.2f} ({pnl_sign}{total_pnl_pct:.2f}%)"
    )
    
    # Structured JSON log
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "type": "PORTFOLIO_UPDATE",
        "balance_before": float(balance_before),
        "balance_after": float(balance_after),
        "change": float(change),
        "trades_executed": trades_executed,
        "wins": wins,
        "losses": losses,
        "win_rate": float(win_rate),
        "total_pnl": float(total_pnl),
        "total_pnl_pct": float(total_pnl_pct)
    }
    
    trades_logger.info(json.dumps(log_data))