"""Paper ledger for stat_arb pairs (table stat_arb_trades). There is no live path.

The live path was removed because the strategy has no gross edge over five
years of data (research/RESULTS.md). skip_reason() still reports which gate
stopped a trade, so flipping the flags cannot look like it enabled anything.
"""
import json
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("StatArbModule.Executor")

NO_LIVE_PATH = "live_path_removed_no_edge"


class StatArbExecutor:
    def __init__(self, db_pool, config: Dict[str, Any]):
        self.db_pool = db_pool
        self.config = config or {}
        self.simulated_records = 0

    def skip_reason(self, module_dry_run: bool) -> str:
        if self.config.get("shadow_mode", True):
            return "shadow_mode"
        if not self.config.get("live_execution_enabled", False):
            return "live_execution_disabled"
        from core.dry_run import should_skip_live
        if should_skip_live(module_dry_run, module="stat_arb"):
            return "dry_run_or_killswitch_or_pause"
        return NO_LIVE_PATH

    async def open_pair(self, *, pair_key: str, long_symbol: str, short_symbol: str, beta: float,
                        z_at_entry: float, long_price: float, short_price: float,
                        notional_per_leg_usd: float, module_dry_run: bool, details: dict) -> Optional[int]:
        """Record a paper pair. Returns its row id, or None if it was not stored."""
        try:
            trade_id = await self.db_pool.fetchval(
                """
                INSERT INTO stat_arb_trades
                    (pair_key, long_symbol, short_symbol, beta, notional_per_leg_usd, z_at_entry,
                     entry_long_price, entry_short_price, status, skip_reason, is_simulated, details)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'open',$9,TRUE,$10)
                RETURNING id
                """,
                pair_key, long_symbol, short_symbol, beta, notional_per_leg_usd, z_at_entry,
                long_price, short_price, self.skip_reason(module_dry_run), json.dumps(details))
        except Exception as e:
            logger.error("stat_arb_trades insert failed: %s", e)
            return None
        self.simulated_records += 1
        return trade_id

    async def close_pair(self, *, trade_id: int, long_price: float, short_price: float,
                         z_at_exit: Optional[float], exit_reason: str, pnl_usd: float,
                         details: dict) -> bool:
        """Close a paper pair. False means the row is still open and must be retried."""
        try:
            await self.db_pool.execute(
                """
                UPDATE stat_arb_trades
                SET status='closed', exit_reason=$2, z_at_exit=$3, exit_long_price=$4,
                    exit_short_price=$5, pnl_usd=$6, closed_at=NOW(),
                    details = COALESCE(details, '{}'::jsonb) || $7::jsonb
                WHERE id = $1 AND status = 'open' AND is_simulated
                """,
                trade_id, exit_reason, z_at_exit, long_price, short_price, pnl_usd, json.dumps(details))
        except Exception as e:
            logger.error("stat_arb_trades close failed for id %s: %s", trade_id, e)
            return False
        return True
