"""execution_quality engine — fetch → normalize → score → persist. READ-ONLY.

One tick:
  1. For every trading module, fetch the lookback window of closed trades from
     its own table (schema names single-sourced against orchestrator_ai's
     _MODULE_QUERIES; any drift is logged, never fatal).
  2. Normalize each row into a cost_model.TradeCostInputs — the normalization
     layer is the deliberately boring 70% of this module and is fail-soft per
     row: a bad row is skipped and counted, never raises.
  3. cost_model.compute_trade_cost() per trade (pure), persist idempotently to
     tca_trade_costs (unique module+trade_ref — re-scores are no-ops).
  4. cost_model.aggregate_scorecard() per module, insert one tca_scorecards row.

NEVER trades, NEVER writes a pause/killswitch flag, NEVER touches an order
path. The only DB writes are to the two tca_* tables. No paid LLM.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from modules.execution_quality.core.cost_model import (
    TradeCostInputs,
    TradeCostResult,
    aggregate_scorecard,
    compute_trade_cost,
)

from modules.orchestrator_ai.core.orchestrator_engine import _MODULE_QUERIES, trade_filter

logger = logging.getLogger("execution_quality")

_LOGS = Path("logs")
_KILLSWITCH = _LOGS / ".killswitch"
_PAUSE = _LOGS / ".pause_execution_quality"

# Metadata keys modules may use for intent capture / costs. First hit wins.
_QUOTE_ENTRY_KEYS = ("quoted_entry_price", "expected_entry_price",
                     "expected_price", "quote_price", "quoted_price",
                     "entry_market_price")
_QUOTE_EXIT_KEYS = ("quoted_exit_price", "expected_exit_price")
_GAS_KEYS = ("gas_cost_usd", "gas_usd", "gas_cost", "gas_fee_usd")
_FEE_KEYS = ("fees_usd", "fee_usd", "total_fees_usd")
_EXTRA_KEYS = ("flash_loan_cost", "jito_tip_usd", "priority_fee_usd", "tip_usd")


def _f(v: Any) -> Optional[float]:
    """Decimal/str/None -> float|None, never raises."""
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _meta(row: Any) -> Dict[str, Any]:
    raw = row["metadata"] if "metadata" in row.keys() else None
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw)
        return out if isinstance(out, dict) else {}
    except (TypeError, ValueError):
        return {}


def _meta_f(meta: Dict[str, Any], keys) -> Optional[float]:
    for k in keys:
        if k in meta:
            v = _f(meta.get(k))
            if v is not None:
                return v
    return None


# ───────────────────────── per-module normalizers ─────────────────────────
# Each returns TradeCostInputs or None (row unusable). Fail-soft per row.

def _sum_meta(meta: Dict[str, Any], *keys: str) -> float:
    return sum(_f(meta.get(k)) or 0.0 for k in keys)


def _common_quotes(meta: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {
        "quoted_entry_price": _meta_f(meta, _QUOTE_ENTRY_KEYS),
        "quoted_exit_price": _meta_f(meta, _QUOTE_EXIT_KEYS),
    }


def _norm_dex(r) -> Optional[TradeCostInputs]:
    meta = _meta(r)
    gas = _f(r["gas_fee"]) or 0.0
    fee = _meta_f(meta, _FEE_KEYS) or 0.0
    net = _f(r["profit_loss"])
    slip = _f(r["slippage"])  # fraction
    return TradeCostInputs(
        module="dex", trade_ref=str(r["trade_id"]), venue=str(r["chain"] or ""),
        side=str(r["side"] or "buy"), is_simulated=bool(r["simulated"]),
        notional_usd=_f(r["usd_value"]) or 0.0,
        entry_price=_f(r["entry_price"]), exit_price=_f(r["exit_price"]),
        recorded_entry_slippage_bps=None if slip is None else slip * 10_000.0,
        fee_usd=fee, gas_usd=gas,
        gross_pnl_usd=None if net is None else net + gas + fee, net_pnl_usd=net,
        trade_time=r["trade_time"], **_common_quotes(meta),
    )


def _norm_solana(r) -> Optional[TradeCostInputs]:
    meta = _meta(r)
    sol_usd = _f(r["sol_price_usd"]) or 0.0
    notional = (_f(r["amount_sol"]) or 0.0) * sol_usd
    fee_usd = _meta_f(meta, _FEE_KEYS)
    if fee_usd is None:
        fee_usd = (_f(r["fees_sol"]) or 0.0) * sol_usd
    net = _f(r["pnl_usd"])
    return TradeCostInputs(
        module="solana", trade_ref=str(r["trade_id"] or r["id"]), venue="solana",
        side=str(r["side"] or "buy"), is_simulated=bool(r["simulated"]),
        notional_usd=notional,
        entry_price=_f(r["entry_price"]), exit_price=_f(r["exit_price"]),
        fee_usd=fee_usd or 0.0, gas_usd=_meta_f(meta, _GAS_KEYS) or 0.0,
        extra_cost_usd=_meta_f(meta, _EXTRA_KEYS) or 0.0,
        gross_pnl_usd=None if net is None else net + (fee_usd or 0.0),
        net_pnl_usd=net, trade_time=r["trade_time"],
        components={"strategy": str(r["strategy"] or "")},
        **_common_quotes(meta),
    )


def _norm_futures(r) -> Optional[TradeCostInputs]:
    meta = _meta(r)
    return TradeCostInputs(
        module="futures", trade_ref=str(r["id"]),
        venue=str(r["exchange"] or ""), side=str(r["side"] or "long"),
        is_simulated=bool(r["simulated"]),
        notional_usd=_f(r["notional_value"]) or 0.0,
        entry_price=_f(r["entry_price"]), exit_price=_f(r["exit_price"]),
        fee_usd=_f(r["fees"]) or 0.0, gas_usd=0.0,
        extra_cost_usd=max(0.0, -(_f(meta.get("funding_usd")) or 0.0)),  # funding paid
        gross_pnl_usd=_f(r["pnl"]), net_pnl_usd=_f(r["net_pnl"]),
        trade_time=r["trade_time"], components={},
        **_common_quotes(meta),
    )


def _norm_arbitrage(r) -> Optional[TradeCostInputs]:
    meta = _meta(r)
    net = _f(r["profit_loss"])
    gas = _meta_f(meta, _GAS_KEYS) or 0.0
    flash = _f(meta.get("flash_loan_cost")) or 0.0
    modeled_slip = _f(meta.get("slippage_cost")) or 0.0
    total_costs = _f(meta.get("total_costs"))
    gross = None
    if net is not None and total_costs is not None:
        gross = net + total_costs  # costs were deducted upstream
    components: Dict[str, Any] = {}
    if modeled_slip:
        components["modeled_slippage_usd"] = modeled_slip  # estimate, not realized
    return TradeCostInputs(
        module="arbitrage", trade_ref=str(r["trade_id"]),
        venue=str(r["chain"] or ""), side=str(r["side"] or "buy"),
        is_simulated=bool(r["simulated"]),
        notional_usd=_f(r["entry_usd"]) or 0.0,
        entry_price=_f(r["entry_price"]), exit_price=_f(r["exit_price"]),
        fee_usd=_meta_f(meta, _FEE_KEYS) or 0.0, gas_usd=gas,
        extra_cost_usd=flash + modeled_slip,
        gross_pnl_usd=gross, net_pnl_usd=net,
        trade_time=r["trade_time"], components=components,
        **_common_quotes(meta),
    )


def _norm_generic_usd(module: str):
    """sniper / copy_trading / ai share the entry_usd + profit_loss shape."""
    def norm(r) -> Optional[TradeCostInputs]:
        meta = _meta(r)
        net = _f(r["profit_loss"])
        fee = _meta_f(meta, _FEE_KEYS)
        if fee is None:
            fee = _sum_meta(meta, "entry_fee_usd", "exit_fee_usd")
        if module == "sniper":
            fee += _sum_meta(meta, "exit_fee_sol") * (_f(r["native_price_at_exit"]) or 0.0)
            if r["side"] != "sell":  # the entry fee belongs to the final row, once
                fee += _sum_meta(meta, "entry_fees_sol") * (_f(r["native_price_at_entry"]) or 0.0)
        gas = _meta_f(meta, _GAS_KEYS) or 0.0
        extra = _meta_f(meta, _EXTRA_KEYS) or 0.0
        return TradeCostInputs(
            module=module, trade_ref=str(r["trade_id"]), venue=str(r["chain"] or ""),
            # A sniper partial exit is stored as side='sell', but its entry was a buy.
            side="buy" if module == "sniper" else str(r["side"] or "buy"),
            is_simulated=bool(r["simulated"]),
            notional_usd=_f(r["entry_usd"]) or 0.0,
            entry_price=_f(r["entry_price"]), exit_price=_f(r["exit_price"]),
            fee_usd=fee, gas_usd=gas, extra_cost_usd=extra,
            gross_pnl_usd=None if net is None else net + fee + gas + extra,
            net_pnl_usd=net, trade_time=r["trade_time"], **_common_quotes(meta),
        )
    return norm


_NORMALIZERS: Dict[str, Callable] = {
    "dex": _norm_dex,
    "solana": _norm_solana,
    "futures": _norm_futures,
    "arbitrage": _norm_arbitrage,
    "sniper": _norm_generic_usd("sniper"),
    "copy_trading": _norm_generic_usd("copy_trading"),
    "ai": _norm_generic_usd("ai"),
}


async def _fetch_closed(conn, module: str, hours: int, limit: int):
    schema = _MODULE_QUERIES[module]
    when = schema["time_col"]
    utc = when if schema["time_is_tz"] else f"({when} AT TIME ZONE 'UTC')"
    return await conn.fetch(
        f"SELECT *, {utc} AS trade_time, {schema['sim_expr']} AS simulated "
        f"FROM {schema['table']} WHERE {trade_filter(schema)} "
        f"AND {when} > NOW() - make_interval(hours => $1) ORDER BY {when} DESC LIMIT $2",
        hours, limit)


# ───────────────────────────── config / persist ─────────────────────────────

async def load_tca_config(pool) -> dict:
    """config_type='execution_quality' rows -> typed dict. Fail-soft to {}."""
    out: dict = {}
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT key, value FROM config_settings "
                "WHERE config_type='execution_quality'"
            )
        for r in rows:
            v = r["value"]
            if isinstance(v, str):
                low = v.lower()
                if low in ("true", "false"):
                    v = low == "true"
                else:
                    try:
                        v = float(v) if "." in v else int(v)
                    except ValueError:
                        pass
            out[r["key"]] = v
    except Exception as exc:
        logger.error("load_tca_config fail-soft: %s", exc)
    return out


async def _persist_trade_cost(conn, r: TradeCostResult) -> bool:
    """Insert one per-trade row; returns True iff a new row was written."""
    inserted = await conn.fetchval(
        "INSERT INTO tca_trade_costs ("
        " module, trade_ref, venue, side, is_simulated, notional_usd,"
        " fee_bps, gas_bps, extra_bps, entry_slippage_bps, exit_slippage_bps,"
        " total_cost_bps, total_cost_usd, gross_pnl_usd, net_pnl_usd,"
        " cost_to_gross_pct, quote_covered, mev_suspect, components, trade_time"
        ") VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20) "
        "ON CONFLICT (module, trade_ref) DO NOTHING RETURNING 1",
        r.module, r.trade_ref, r.venue, r.side, r.is_simulated, r.notional_usd,
        r.fee_bps, r.gas_bps, r.extra_bps, r.entry_slippage_bps,
        r.exit_slippage_bps, r.total_cost_bps, r.total_cost_usd,
        r.gross_pnl_usd, r.net_pnl_usd, r.cost_to_gross_pct, r.quote_covered,
        r.mev_suspect, json.dumps(r.components, default=str), r.trade_time,
    )
    return inserted is not None


async def _persist_scorecard(conn, module: str, window_hours: int,
                             card: Dict[str, Any], extra: Dict[str, Any]) -> None:
    await conn.execute(
        "INSERT INTO tca_scorecards ("
        " module, window_hours, trades_scored, quote_coverage_pct, avg_fee_bps,"
        " avg_gas_bps, avg_extra_bps, avg_entry_slippage_bps,"
        " median_entry_slippage_bps, avg_total_cost_bps, median_total_cost_bps,"
        " total_cost_usd, gross_pnl_usd, net_pnl_usd, cost_to_gross_pct,"
        " mev_suspect_count, breaches, components"
        ") VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)",
        module, window_hours, card["trades_scored"], card["quote_coverage_pct"],
        card["avg_fee_bps"], card["avg_gas_bps"], card["avg_extra_bps"],
        card["avg_entry_slippage_bps"], card["median_entry_slippage_bps"],
        card["avg_total_cost_bps"], card["median_total_cost_bps"],
        card["total_cost_usd"], card["gross_pnl_usd"], card["net_pnl_usd"],
        card["cost_to_gross_pct"], card["mev_suspect_count"],
        json.dumps(card["breaches"], default=str),
        json.dumps(extra, default=str),
    )


# ─────────────────────────────── tick / loop ───────────────────────────────

async def run_tick(pool, cfg: dict) -> Dict[str, Any]:
    """Score one window. Per-module errors are logged and skipped."""
    hours = max(int(cfg.get("lookback_hours", 24)), 1)
    limit = max(int(cfg.get("max_rows_per_module", 500)), 1)
    min_trades = int(cfg.get("min_trades_for_scorecard", 3))
    include_sim = bool(cfg.get("include_simulated", True))
    sandwich_bps = float(cfg.get("sandwich_suspect_bps", 150.0))
    thresholds = {
        k: float(cfg[k]) for k in
        ("fee_warn_bps", "gas_warn_bps", "slippage_warn_bps", "total_cost_warn_bps")
        if k in cfg
    }

    summary: Dict[str, Any] = {
        "modules_scored": 0, "trades_scored": 0, "rows_inserted": 0,
        "rows_skipped_bad": 0, "modules": {},
    }

    for module, normalize in _NORMALIZERS.items():
        try:
            async with pool.acquire() as conn:
                rows = await _fetch_closed(conn, module, hours, limit)
                results: List[TradeCostResult] = []
                inserted = 0
                for row in rows:
                    try:
                        inp = normalize(row)
                        if inp.is_simulated and not include_sim:
                            continue
                        res = compute_trade_cost(inp, sandwich_suspect_bps=sandwich_bps)
                        inserted += await _persist_trade_cost(conn, res)
                        results.append(res)
                    except Exception as exc:
                        if not summary["rows_skipped_bad"]:
                            logger.warning("%s trade skipped: %s", module, exc)
                        summary["rows_skipped_bad"] += 1

                # Paper costs are modelled and live costs are measured, so the
                # two never share an average.
                live = [r for r in results if not r.is_simulated]
                scored, track = (live, "live") if live else (results, "paper")
                card = aggregate_scorecard(scored, thresholds=thresholds,
                                           min_trades_for_breaches=min_trades)
                await _persist_scorecard(conn, module, hours, card, {
                    "track": track, "rows_fetched": len(rows),
                    "truncated": len(rows) >= limit,
                    "include_simulated": include_sim,
                    "sandwich_suspect_bps": sandwich_bps,
                })

            summary["modules_scored"] += 1
            summary["trades_scored"] += card["trades_scored"]
            summary["rows_inserted"] += inserted
            summary["modules"][module] = {
                "trades": card["trades_scored"], "track": track,
                "coverage_pct": card["quote_coverage_pct"],
                "avg_total_cost_bps": card["avg_total_cost_bps"],
                "breaches": len(card["breaches"]),
            }
            if card["breaches"]:
                logger.warning("TCA breach %s (%s): %s", module, track, card["breaches"])
        except Exception as exc:
            logger.error("TCA tick failed for %s: %s", module, exc)

    return summary


async def run_loop(pool, *, get_config: Optional[Callable] = None) -> None:
    """Forever: load config, run a tick, sleep tick_interval_seconds."""
    cfg: dict = {}
    while True:
        try:
            if get_config:
                cfg = await get_config()
            if _KILLSWITCH.exists() or _PAUSE.exists():
                logger.info("kill switch or pause is set: tick skipped")
            else:
                s = await run_tick(pool, cfg)
                logger.info("tick: modules=%d trades=%d new_rows=%d bad_rows=%d",
                            s["modules_scored"], s["trades_scored"],
                            s["rows_inserted"], s["rows_skipped_bad"])
        except Exception as exc:
            logger.error("tick failed: %s", exc)
        await asyncio.sleep(int(cfg.get("tick_interval_seconds", 1800)))
