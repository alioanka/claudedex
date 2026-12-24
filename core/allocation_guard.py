"""Cross-module capital caps: may module X commit another $N right now?

Several modules spend from the same wallets, so no per-module cap can see the
total. RiskManager asks this guard last, for LIVE entries only; exits never
come here. Limits live in config_settings, config_type
'allocation_guard_config': budget_usd_<module>, one cap per wallet group and a
total cap. A configured 0 means no limit.

The orchestrator may lower a module's budget through
orchestrator_recommendations.budget_usd, never raise it. An orchestrator budget
of 0 ("disable") blocks entries.

With dry_run=False only real positions count and any failure to read them
refuses the entry. With dry_run=True decisions are only logged.

Two modules asking within the same moment can both pass, because a position is
visible here only once its module has stored it. The overshoot is bounded by
the modules' own per-trade caps.
"""
from __future__ import annotations

import json
import logging
import math
from typing import Any, Dict, Optional, Tuple

import asyncpg

logger = logging.getLogger("allocation_guard")

_DEFAULT_GROUPS = {
    "evm_wallet_modules": ["dex", "arbitrage", "ai", "futures"],
    "solana_wallet_modules": ["solana", "sniper", "copy_trading"],
}
_GROUP_CAPS = {
    "evm_wallet_modules": "global_evm_wallet_cap_usd",
    "solana_wallet_modules": "global_solana_wallet_cap_usd",
}

# module -> (table, USD committed per row, open rows, real rows). Arbitrage is
# absent: its flash loans are repaid inside one transaction.
_OPEN, _REAL = "status = 'open'", "is_simulated IS FALSE"
_DIRECTIONAL = {
    "dex": ("trades", "usd_value", _OPEN, "metadata->>'is_dry_run' = 'false'"),
    "sniper": ("sniper_trades", "entry_usd", _OPEN, _REAL),
    "ai": ("ai_trades", "entry_usd", _OPEN, _REAL),
    # A pending row counts once its transaction is out; before that it is the
    # request being checked.
    "copy_trading": ("copytrading_trades", "entry_usd",
                     "(status = 'open' OR (status = 'pending' AND metadata->>'entry_tx' IS NOT NULL))", _REAL),
    "futures": ("futures_positions", "notional_value", "TRUE", _REAL),
    "solana": ("solana_positions", "COALESCE(entry_usd, entry_price * amount)", "TRUE", _REAL),
}
# Capital that is tied up without being exposed to the market's direction.
_NEUTRAL = {
    "stat_arb": ("stat_arb_trades", "2 * notional_per_leg_usd", _OPEN, _REAL),
    "polymarket": ("polymarket_trades", "size_usd",
                   "settled_at IS NULL AND status IN ('live_pending', 'live_filled', 'live_leg2_failed')",
                   _REAL),
}


async def _committed(conn, source: Tuple[str, str, str, str], live_only: bool) -> float:
    table, usd, is_open, is_real = source
    where = f"{is_open} AND {is_real}" if live_only else is_open
    try:
        return float(await conn.fetchval(
            f"SELECT COALESCE(SUM({usd}), 0)::float FROM {table} WHERE {where}"))
    except asyncpg.UndefinedTableError:
        return 0.0  # created by the module on its first start


async def get_all_committed(conn) -> Dict[str, float]:
    """{module: USD in open directional positions, paper included}. Never
    raises: a table that cannot be read counts as 0."""
    result: Dict[str, float] = {}
    for module, source in _DIRECTIONAL.items():
        try:
            result[module] = await _committed(conn, source, live_only=False)
        except Exception as exc:
            logger.warning("open %s exposure unreadable, counted as 0: %s", module, exc)
            result[module] = 0.0
    return result


def _parse(raw: str, value_type: str) -> Any:
    if value_type in ("float", "int"):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("not a finite number")
        return value
    if value_type in ("bool", "boolean"):
        text = raw.strip().lower()
        if text not in ("true", "1", "yes", "on", "false", "0", "no", "off"):
            raise ValueError(f"not a boolean: {raw!r}")
        return text in ("true", "1", "yes", "on")
    if value_type == "json":
        return json.loads(raw)
    return raw


async def _load_config(conn) -> Dict[str, Any]:
    """Raises on a malformed value: a cap that cannot be read is not "no cap"."""
    rows = await conn.fetch(
        "SELECT key, value, value_type FROM config_settings "
        "WHERE config_type = 'allocation_guard_config'")
    return {r["key"]: _parse(r["value"], r["value_type"]) for r in rows}


async def _orchestrator_budget(conn, module: str, ttl_minutes: float) -> Optional[float]:
    value = await conn.fetchval(
        "SELECT budget_usd FROM orchestrator_recommendations "
        "WHERE module = $1 AND budget_usd IS NOT NULL "
        "  AND approved IS DISTINCT FROM FALSE AND superseded_at IS NULL "
        "  AND created_at >= NOW() - make_interval(mins => $2) "
        "ORDER BY created_at DESC LIMIT 1", module, int(ttl_minutes))
    return None if value is None else float(value)


class AllocationGuard:
    """Stateless; one instance per module process on its asyncpg pool."""

    def __init__(self, db_pool, *, dry_run: bool = True, module: str = "unknown"):
        self._pool = db_pool
        self._dry_run = dry_run
        self._module = module

    async def check(self, module: str, requested_usd: float) -> Tuple[bool, str]:
        """(allowed, reason) for committing `requested_usd` more."""
        try:
            if not math.isfinite(requested_usd) or requested_usd < 0:
                raise ValueError(f"invalid amount {requested_usd}")
            async with self._pool.acquire() as conn:
                refusal = await self._refusal(conn, module, float(requested_usd))
        except Exception as exc:
            refusal = f"open exposure or caps unreadable: {type(exc).__name__}: {exc}"
        if refusal is None:
            return True, "ok"
        if self._dry_run:
            logger.warning("[DRY_RUN] allocation veto (would block): %s", refusal)
            return True, f"[DRY_RUN] veto logged (not enforced): {refusal}"
        logger.warning("allocation veto: %s", refusal)
        return False, refusal

    async def _refusal(self, conn, module: str, requested: float) -> Optional[str]:
        cfg = await _load_config(conn)
        if not cfg.get("enabled", True):
            return None

        budget: Optional[float] = cfg.get(f"budget_usd_{module}") or None  # 0 = no limit
        source = "config"
        if cfg.get("use_orchestrator_budget", True):
            advised = await _orchestrator_budget(
                conn, module, cfg.get("orchestrator_budget_ttl_minutes", 120))
            if advised is not None and (budget is None or advised < budget):
                budget, source = advised, "orchestrator"

        committed = {m: await _committed(conn, src, live_only=not self._dry_run)
                     for m, src in {**_DIRECTIONAL, **_NEUTRAL}.items()}

        limits = [(f"{module} budget ({source})", budget, [module])]
        for group, default in _DEFAULT_GROUPS.items():
            members = cfg.get(group, default)
            if module in members:
                limits.append((_GROUP_CAPS[group], cfg.get(_GROUP_CAPS[group]) or None, members))
        limits.append(("global_total_cap_usd", cfg.get("global_total_cap_usd") or None,
                       list(committed)))
        for name, cap, members in limits:
            used = sum(committed.get(m, 0.0) for m in members)
            if cap is not None and used + requested > cap:
                return (f"{name} exceeded: ${used:.2f} committed + ${requested:.2f} "
                        f"requested > ${cap:.2f}")
        return None


__all__ = ["AllocationGuard", "get_all_committed"]
