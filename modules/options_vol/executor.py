"""options_vol suggestion recorder. Advice only: there is no order code.

Every leg becomes one simulated options_vol_suggestions row for the operator,
who can place the hedge on Deribit by hand.
"""
from __future__ import annotations

import json
import logging
import uuid
from typing import Any, Dict

logger = logging.getLogger("OptionsVolModule.Executor")


class OptionsVolExecutor:
    def __init__(self, db_pool):
        self.db_pool = db_pool
        self.simulated_records = 0

    async def record_leg(self, *, structure_id: str, suggestion_type: str,
                         currency: str, leg: Dict[str, Any],
                         signal: Dict[str, Any]) -> str:
        """Record one hedge leg and return why no order was sent.

        leg: {side, instrument_name, option_type, strike, expiry, contracts,
              iv, delta, premium_usd}.  signal: advisory context (index, rv,
              ivrv, fleet delta, hedged delta).
        """
        skip_reason = ("advice_only" if signal.get("executable", True)
                       else "below_min_order_size")
        await self._record(
            structure_id=structure_id, suggestion_type=suggestion_type,
            currency=currency, leg=leg, signal=signal, skip_reason=skip_reason)
        return skip_reason

    async def _record(self, *, structure_id: str, suggestion_type: str,
                      currency: str, leg: Dict[str, Any], signal: Dict[str, Any],
                      skip_reason: str) -> None:
        """Persist to options_vol_suggestions. Fail-soft."""
        if not self.db_pool:
            return
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO options_vol_suggestions
                        (structure_id, suggestion_type, currency, instrument_name,
                         side, option_type, strike, expiry, contracts, index_price,
                         mark_iv, rv, ivrv_ratio, delta, premium_usd,
                         fleet_net_delta_usd, hedged_delta_usd, status, order_id,
                         skip_reason, is_simulated, details)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,
                            $16,$17,$18,$19,$20,$21,$22)
                    """,
                    structure_id, suggestion_type, currency,
                    leg.get("instrument_name"), str(leg["side"]).upper(),
                    leg.get("option_type"), leg.get("strike"), leg.get("expiry"),
                    leg.get("contracts"), signal.get("index_price"),
                    leg.get("iv"), signal.get("rv"), signal.get("ivrv_ratio"),
                    leg.get("delta"), float(leg.get("premium_usd") or 0.0),
                    signal.get("fleet_net_delta_usd"),
                    signal.get("hedged_delta_usd"), "simulated", None,
                    skip_reason, True,
                    json.dumps({k: v for k, v in signal.items()
                                if k not in ("legs",)}, default=str),
                )
            self.simulated_records += 1
        except Exception as e:
            logger.error("options_vol_suggestions insert failed: %s", e)


def new_structure_id() -> str:
    return uuid.uuid4().hex[:16]
