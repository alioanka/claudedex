"""
AdvisorConfigManager — loads all advisor_config rows from config_settings.

Pattern mirrors FuturesConfigManager (config/futures_config_manager.py):
  - SELECT key, value, value_type FROM config_settings
    WHERE config_type = 'advisor_config'
  - Casts value by value_type (boolean, integer, float, string, json).
  - Returns dict for use by AdviceEngine, analyzers, risk engine, etc.
  - main_advisor reloads it before every cycle, so changes need no restart
    (except the Kronos keys, which are read at start).

Key inventory (seeded by migration 058):
  Core
    advisor_anthropic_model        : Anthropic model ID for LLM rationale
    advisor_anthropic_api_key      : (resolved via secrets_manager, NOT plain text)
    enabled_markets                : comma-sep Market values
    enabled_horizons               : comma-sep Horizon values
    run_interval_minutes           : how often to run advice cycle

  Risk / Sim
    min_confidence                 : float, advice gate
    max_sim_positions              : int, open sim cap
    blocked_symbols                : comma-sep blocklist
    sim_default_enabled            : bool, auto-open sim positions
    sim_default_amount_usd         : float, notional per sim

  Watchlists (per-market, comma-separated symbols)
    watchlist_crypto
    watchlist_us_equities
    watchlist_bist
    watchlist_fx
    watchlist_midas_funds

  Data sources
    advisor_crypto_exchange        : ccxt exchange id (default "binance")
    advisor_bist_data_source       : "yfinance" | "matriks" | ""
    advisor_fx_data_source         : "yfinance" | "alphavantage" | "stooq" | ""
    advisor_midas_data_source      : "tefas_crawler" | "tefasfon" | "fonoloji" | "manual" | "" (automatic)

  Telegram (separate bot)
    advisor_telegram_enabled       : bool
    advisor_telegram_bot_token     : (resolved via secrets_manager)
    advisor_telegram_chat_id       : target chat ID

  Kronos
    advisor_kronos_enabled         : bool (default false)
    advisor_kronos_variant         : "Kronos-mini" | "Kronos-small" | "Kronos-base"
    advisor_kronos_device          : "cpu" | "cuda"

  ML
    advisor_ml_enabled             : bool (default false)
    advisor_ml_daily_learning      : bool (default false)
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

logger = logging.getLogger("advisor.config")

# config_type value in the config_settings table
ADVISOR_CONFIG_TYPE = "advisor_config"

# Fallback defaults (used when key is missing from DB)
DEFAULTS: Dict[str, Any] = {
    "advisor_anthropic_model": "claude-opus-4-8",
    "enabled_markets": "crypto,us_equities",
    "enabled_horizons": "short,mid,long",
    "run_interval_minutes": "60",
    "min_confidence": "0.35",
    "max_sim_positions": "20",
    "blocked_symbols": "",
    "sim_default_enabled": "false",
    "sim_default_amount_usd": "1000.0",
    "watchlist_crypto": "BTC/USDT,ETH/USDT",
    "watchlist_us_equities": "AAPL,MSFT,NVDA",
    "watchlist_bist": "",
    "watchlist_fx": "",
    "watchlist_midas_funds": "",
    "advisor_crypto_exchange": "binance",
    "advisor_bist_data_source": "",
    "advisor_fx_data_source": "yfinance",
    "advisor_midas_data_source": "",
    # Fonoloji optional data source (migrations 078/080) — OFF unless a key is
    # set. VERIFIED contract (migration 080): base /v1, X-API-Key (bare key).
    "advisor_fonoloji_api_key": "",
    "advisor_fonoloji_base_url": "https://fonoloji.com/v1",
    "advisor_fonoloji_auth_header": "X-API-Key",
    "advisor_fonoloji_cache_ttl_s": "21600",
    # Fonoloji AI-advisor layer (migration 081) — all gated on the Fonoloji
    # key. No key => behaviour UNCHANGED. ai_summary REPLACES the paid
    # Anthropic rationale for Turkish funds (a saving, not a swap). analyst
    # recommendations add a broker-consensus VOTE to the BIST directional
    # signal. market_digest is light/optional (default off).
    "advisor_fonoloji_ai_summary_enabled": "true",
    "advisor_bist_use_analyst_recommendations": "true",
    "advisor_fonoloji_market_digest_enabled": "false",
    # GEMS BIST screener batch knobs (migration 080).
    "advisor_discovery_bist_screener_enabled": "true",
    "advisor_discovery_bist_pe_max": "25",
    "advisor_discovery_bist_roe_min": "15",
    "advisor_discovery_bist_pb_max": "",
    "advisor_discovery_bist_div_min": "",
    "advisor_discovery_bist_sort_by": "roe",
    "advisor_discovery_bist_sort_order": "desc",
    "advisor_discovery_bist_screener_limit": "30",
    # BIST / FX universe scan. 'watchlist' scans the watchlist only.
    "advisor_bist_universe": "bist50",
    "advisor_bist_universe_custom": "",
    "advisor_fx_universe": "watchlist",
    "advisor_fx_universe_custom": "",
    "advisor_universe_max": "60",
    # Discovery robustness (migration 078).
    "advisor_discovery_us_fallback_universe": "",
    "advisor_discovery_bist_use_universe": "true",
    # KAP-driven sim moderate polarity (migration 078).
    "advisor_kap_sim_include_moderate": "false",
    "advisor_telegram_enabled": "true",
    "advisor_telegram_bot_token": "",
    "advisor_telegram_chat_id": "",
    "advisor_kronos_enabled": "false",
    "advisor_kronos_variant": "Kronos-mini",
    "advisor_kronos_device": "cpu",
    "advisor_ml_enabled": "false",
    "advisor_ml_daily_learning": "false",
}


class AdvisorConfigManager:
    """Loads advisor_config rows from the config_settings table."""

    def __init__(self, db_pool):
        self.db_pool = db_pool

    async def load(self) -> Optional[Dict[str, Any]]:
        """DEFAULTS overlaid with the stored rows, or None when the database
        cannot be read (the caller keeps what it has)."""
        try:
            rows = await self.db_pool.fetch(
                "SELECT key, value, value_type FROM config_settings WHERE config_type=$1",
                ADVISOR_CONFIG_TYPE)
        except Exception as exc:
            logger.error("[config] could not load advisor_config: %s", exc)
            return None
        return {**DEFAULTS, **{r["key"]: _cast(r["key"], r["value"], r["value_type"])
                               for r in rows}}


def _cast(key: str, value: str, vtype: str) -> Any:
    """Cast a stored string to its declared type. A row that is empty or does
    not parse falls back to the default instead of crashing a cycle later."""
    vtype = (vtype or "string").lower()
    try:
        if vtype in ("boolean", "bool"):
            return str(value).strip().lower() in ("true", "1", "yes", "on")
        if vtype in ("integer", "int"):
            return int(float(value))
        if vtype in ("float", "number"):
            return float(value)
        if vtype == "json":
            return json.loads(value)
        return value or ""
    except (TypeError, ValueError):
        if value:
            logger.warning("[config] %s=%r is not a valid %s", key, value, vtype)
        return DEFAULTS.get(key, "")
