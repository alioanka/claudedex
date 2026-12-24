"""
FXAnalyzer — FX pairs and metals (XAU/USD, XAG/USD) analyzer.

Default data source: yfinance (free, no key). Covers major FX pairs
via "EURUSD=X" format and metals via "GC=F" (gold futures) / "SI=F"
(silver futures). Data may be delayed ~15 min for futures contracts.

Optional upgrade: Alpha Vantage (free tier 25 req/day). Set
  advisor_fx_data_source='alphavantage' in advisor_config DB AND
  ADVISOR_FX_ALPHAVANTAGE_KEY in Secure Credentials (alphavantage.co).

Optional Turkish spot source: Fonoloji (advisor_fx_data_source='fonoloji' +
  ADVISOR_FONOLOJI_API_KEY). Exposes CURRENT TRY-denominated spot for gold
  (gram/çeyrek/ons via /gold/live), silver, USD/TRY and EUR/TRY (via
  /market/live). This is current-price-only (no daily history) => NEUTRAL,
  informational advice with no technicals. Keep 'yfinance' for FX technicals.

Watchlist format (watchlist_fx config key):
  yfinance    : "EURUSD=X,GBPUSD=X,XAUUSD=X,XAGUSD=X,GC=F,SI=F"
  alphavantage: "EUR/USD,GBP/USD,XAU/USD,XAG/USD"

Alpha Vantage metal mapping (handled internally):
  XAU/USD → function=FX_DAILY from_symbol=XAU to_symbol=USD
  XAG/USD → function=FX_DAILY from_symbol=XAG to_symbol=USD

Data source status:
  yfinance     → AVAILABLE (yfinance installed)
  alphavantage → AVAILABLE (key present) or NOT_CONFIGURED (key missing)
  neither set  → NOT_CONFIGURED

Technical indicators (identical suite to us_equities):
  SMA20/50, RSI-14, Bollinger Bands, volume ratio.
  Volume may be zero for spot FX pairs (yfinance); handled gracefully.

LLM rationale: shared rationale_helper.build_rationale().

ADVICE-ONLY. analyze() never raises.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Optional

from modules.advisor.core.base_analyzer import BaseAnalyzer
from modules.advisor.core.models import (
    AdviceResult,
    DataSourceStatus,
    Direction,
    Horizon,
    Market,
)
from modules.advisor.core.analyzers.technicals import compute_technicals, vote_direction
from modules.advisor.core.data.yf_bars import last_close, yfinance_daily

logger = logging.getLogger("advisor.analyzer.fx")

_KEEP_BARS: dict = {Horizon.SHORT: 30, Horizon.MID: 180, Horizon.LONG: 730}

_NOT_CONFIGURED_NOTE = (
    "FX data source not configured. "
    "Set advisor_fx_data_source='yfinance' in advisor_config (no key needed; "
    "covers major FX pairs via EURUSD=X and metals via GC=F / SI=F). "
    "Optional paid upgrade: set advisor_fx_data_source='alphavantage' and add "
    "ADVISOR_FX_ALPHAVANTAGE_KEY to Secure Credentials (free signup at alphavantage.co). "
    "Example watchlist: watchlist_fx='EURUSD=X,GBPUSD=X,GC=F,SI=F'."
)

# Alpha Vantage: max 25 requests/day on free tier
_AV_RATE_LIMIT_MSG = (
    "[fx] Alpha Vantage free tier: 25 requests/day. "
    "Consider reducing watchlist_fx or upgrading to paid tier."
)


class FXAnalyzer(BaseAnalyzer):
    """
    FX pairs and metals (XAU/USD, XAG/USD) analyzer.

    Default data source: yfinance (free, no key).
    Optional: Alpha Vantage (ADVISOR_FX_ALPHAVANTAGE_KEY).
    """

    market = Market.FX

    def __init__(self, config: dict, db_pool=None):
        super().__init__(config, db_pool)
        self._av_warned = False   # rate limit advisory shown once per run

    # ------------------------------------------------------------------
    # BaseAnalyzer contract
    # ------------------------------------------------------------------

    def data_source_status(self) -> DataSourceStatus:
        source = self.config.get("advisor_fx_data_source", "yfinance")
        if source == "yfinance":
            try:
                import yfinance  # noqa: F401
                return DataSourceStatus.AVAILABLE
            except ImportError:
                return DataSourceStatus.NOT_CONFIGURED
        if source == "alphavantage":
            key = (
                self.config.get("advisor_fx_alphavantage_key")
                or os.getenv("ADVISOR_FX_ALPHAVANTAGE_KEY", "")
            )
            return DataSourceStatus.AVAILABLE if key else DataSourceStatus.NOT_CONFIGURED
        if source == "fonoloji":
            # Spot TRY prices via Fonoloji /gold/live + /market/live. Current
            # price ONLY (no daily history) => current-price/NEUTRAL advice.
            from modules.advisor.core.data.fonoloji_client import resolve_api_key
            return (DataSourceStatus.AVAILABLE if resolve_api_key(self.config)
                    else DataSourceStatus.NOT_CONFIGURED)
        return DataSourceStatus.NOT_CONFIGURED

    async def analyze(self, symbol: str, horizon: Horizon) -> AdviceResult:
        """
        Produce an AdviceResult for an FX pair or metal symbol.
        Never raises — _error_result on any failure.
        """
        status = self.data_source_status()
        if status == DataSourceStatus.NOT_CONFIGURED:
            return self._not_configured(symbol, horizon, _NOT_CONFIGURED_NOTE)
        try:
            if self.config.get("advisor_fx_data_source", "yfinance") == "fonoloji":
                return await self._analyze_fonoloji(symbol, horizon)
            return await self._analyze_internal(symbol, horizon, status)
        except Exception as exc:
            return self._error_result(symbol, horizon, exc)

    # ------------------------------------------------------------------
    # Fonoloji spot path (current TRY price only — NEUTRAL, no technicals)
    # ------------------------------------------------------------------

    async def _analyze_fonoloji(self, symbol: str, horizon: Horizon) -> AdviceResult:
        """
        Current TRY-denominated spot price via Fonoloji /gold/live + /market/live.
        These are LIVE-PRICE endpoints (no daily history), so there are no
        SMA/RSI/BB technicals — this path emits a NEUTRAL, current-price-only
        AdviceResult (informational). Use yfinance (default) for FX technicals.

        Recognised symbols (case-insensitive, flexible):
          gold      : XAU, XAUUSD=X, GC=F, GRAM_ALTIN, GRAMALTIN, ALTIN, ONS
          silver    : XAG, XAGUSD=X, SI=F, GUMUS, SILVER
          USD/TRY   : USDTRY=X, USDTRY, USD
          EUR/TRY   : EURTRY=X, EURTRY, EUR
        FAIL-SOFT: unknown symbol / no data => _error_result (advice cycle ok).
        """
        price, label = await asyncio.to_thread(self._fetch_fonoloji_spot, symbol)
        if price is None:
            return self._error_result(
                symbol, horizon,
                Exception(
                    f"Fonoloji spot has no current price for '{symbol}'. "
                    "Recognised: gold (XAU/GC=F/GRAM_ALTIN/ONS), silver "
                    "(XAG/SI=F/GUMUS), USDTRY, EURTRY. For FX technicals use "
                    "advisor_fx_data_source='yfinance'."
                ),
            )

        note = (
            f"{label} current spot via Fonoloji /gold/live + /market/live "
            "(TRY-denominated). CURRENT PRICE ONLY — no daily history, so no "
            "SMA/RSI/BB technicals and direction is NEUTRAL. For FX technicals "
            "set advisor_fx_data_source='yfinance'."
        )
        return AdviceResult(
            market=self.market,
            symbol=symbol,
            horizon=horizon,
            direction=Direction.NEUTRAL,
            entry_low=round(price * 0.999, 6),
            entry_high=round(price * 1.001, 6),
            target_price=None,
            stop_price=None,
            confidence=0.0,
            rationale=(
                f"{label}: current Fonoloji spot {price} TRY. Informational "
                "current-price reference only (no technical history)."
            ),
            model_id="",
            data_source_status=DataSourceStatus.AVAILABLE,
            data_source_note=note,
            sim_enabled=False,  # no history => cannot mark-to-market a sim safely
            sim_amount_usd=float(self.config.get("sim_default_amount_usd", 1000)),
            extra={"data_source": "fonoloji", "current_price_try": price,
                   "instrument": label},
        )

    def _fetch_fonoloji_spot(self, symbol: str):
        """Resolve a current TRY spot price for `symbol` from Fonoloji live
        endpoints. Returns (price, human_label) or (None, '') on no data."""
        from modules.advisor.core.data.fonoloji_client import FonolojiClient
        client = FonolojiClient(self.config)
        if not client.enabled:
            return None, ""

        s = str(symbol or "").strip().upper().replace("=X", "").replace("=F", "")
        s = s.replace("/", "").replace("-", "_")

        gold_aliases = {"XAU", "XAUUSD", "GC", "ALTIN", "GRAM_ALTIN", "GRAMALTIN",
                        "GRAM", "ONS", "CEYREK", "GOLD"}
        silver_aliases = {"XAG", "XAGUSD", "SI", "GUMUS", "SILVER", "GUMUSH"}

        if s in gold_aliases:
            gold = client.gold_live() or {}
            # /gold/live -> gram/çeyrek/ons; pick the requested cut, default gram.
            key = ("ons" if "ONS" in s else
                   "ceyrek" if "CEYREK" in s else "gram")
            price = _pick_price(gold, [key, "gram", "gram_altin", "price",
                                       "value", "buying", "selling", "ask"])
            return (price, f"Gold ({key})") if price is not None else (None, "")

        if s in silver_aliases:
            live = client.market_live() or {}
            price = _pick_price(live, ["silver", "gumus", "xag", "price", "value"])
            if price is None:
                gold = client.gold_live() or {}
                price = _pick_price(gold, ["silver", "gumus"])
            return (price, "Silver") if price is not None else (None, "")

        # FX pairs against TRY from /market/live.
        live = client.market_live() or {}
        if s in ("USDTRY", "USD"):
            price = _pick_price(live, ["usdtry", "usd_try", "usd", "dollar", "dolar"])
            return (price, "USD/TRY") if price is not None else (None, "")
        if s in ("EURTRY", "EUR"):
            price = _pick_price(live, ["eurtry", "eur_try", "eur", "euro"])
            return (price, "EUR/TRY") if price is not None else (None, "")

        return None, ""

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    async def _analyze_internal(
        self, symbol: str, horizon: Horizon, status: DataSourceStatus
    ) -> AdviceResult:
        source = self.config.get("advisor_fx_data_source", "yfinance")
        bars = await asyncio.to_thread(self._load_bars, symbol)
        signals = None if bars is None else compute_technicals(bars, _KEEP_BARS[horizon])
        if signals is None:
            raise RuntimeError(f"FX source '{source}' returned no usable history for {symbol}")
        direction = vote_direction(
            signals["sma_signal"], signals["rsi_signal"], signals["bb_signal"])
        return await self._technical_result(
            symbol, horizon, signals, direction, source=source, status=status,
            price_decimals=6)

    async def _fetch_price(self, symbol: str) -> Optional[float]:
        price = last_close(await asyncio.to_thread(self._load_bars, symbol))
        if price is None and symbol.upper().removesuffix("=X").endswith("TRY"):
            # Fonoloji quotes in TRY, so it can only stand in for TRY pairs.
            price = (await asyncio.to_thread(self._fetch_fonoloji_spot, symbol))[0]
        return price

    def _load_bars(self, symbol: str) -> Any:
        if self.config.get("advisor_fx_data_source", "yfinance") == "alphavantage":
            return self._cached_bars(  # 25 requests a day on the free tier
                symbol, lambda: self._fetch_alphavantage(symbol), ttl=6 * 3600.0)
        return self._cached_bars(symbol, lambda: yfinance_daily(symbol))

    # ------------------------------------------------------------------
    # Alpha Vantage path (AVAILABLE when key set — optional upgrade)
    # ------------------------------------------------------------------

    def _fetch_alphavantage(self, symbol: str) -> Any:
        """
        Fetch via Alpha Vantage FX_DAILY endpoint.
        Free tier: 25 req/day, 500/month.
        Symbol format: "EUR/USD", "XAU/USD" etc.
        Operator upgrade: set advisor_fx_data_source='alphavantage' and
        ADVISOR_FX_ALPHAVANTAGE_KEY in Secure Credentials.
        """
        try:
            import requests
            import pandas as pd
        except ImportError:
            raise RuntimeError("requests/pandas not installed")

        key = (
            self.config.get("advisor_fx_alphavantage_key")
            or os.getenv("ADVISOR_FX_ALPHAVANTAGE_KEY", "")
        )
        if not key:
            raise RuntimeError("ADVISOR_FX_ALPHAVANTAGE_KEY not set")

        if not self._av_warned:
            self.logger.info(_AV_RATE_LIMIT_MSG)
            self._av_warned = True

        # "EUR/USD" and the yfinance form "EURUSD=X" both mean EUR -> USD.
        pair = symbol.upper().removesuffix("=X").replace("/", "")
        if len(pair) != 6:
            raise RuntimeError(f"Alpha Vantage FX needs a currency pair, got {symbol!r}")
        from_sym, to_sym = pair[:3], pair[3:]

        url = "https://www.alphavantage.co/query"
        params = {
            "function": "FX_DAILY",
            "from_symbol": from_sym.strip().upper(),
            "to_symbol": to_sym.strip().upper(),
            "outputsize": "full",
            "apikey": key,
        }
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            # The message of a requests error contains the URL, API key included.
            raise RuntimeError(
                f"Alpha Vantage request failed: {type(exc).__name__}") from None

        ts_key = "Time Series FX (Daily)"
        if ts_key not in data:
            err = data.get("Note") or data.get("Information") or "unexpected response"
            raise RuntimeError(f"Alpha Vantage response error: {str(err).replace(key, '***')[:200]}")

        records = []
        for date_str, vals in data[ts_key].items():
            records.append({
                "date": date_str,
                "open": float(vals["1. open"]),
                "high": float(vals["2. high"]),
                "low": float(vals["3. low"]),
                "close": float(vals["4. close"]),
                "volume": 0.0,  # FX has no volume in AV FX_DAILY
            })

        df = pd.DataFrame(records)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()

        return df.tail(790)


def _pick_price(payload, keys) -> Optional[float]:
    """
    Pull the first usable numeric price from a Fonoloji live payload.

    Tolerates: flat {key: number}, flat {key: {selling/buying/price/value: ...}},
    and a top-level {data/result: {...}} wrapper. Keys are matched
    case-insensitively. Returns None if nothing parses (fail-soft).
    """
    if not isinstance(payload, dict):
        return None
    # Descend one wrapper level if present.
    for w in ("data", "result", "results"):
        inner = payload.get(w)
        if isinstance(inner, dict):
            got = _pick_price(inner, keys)
            if got is not None:
                return got
    lower = {str(k).lower(): v for k, v in payload.items()}
    for k in keys:
        v = lower.get(str(k).lower())
        if v is None:
            continue
        if isinstance(v, dict):
            for sub in ("selling", "buying", "price", "value", "last", "ask",
                        "satis", "alis"):
                got = _coerce_num(v.get(sub))
                if got is not None:
                    return got
            continue
        got = _coerce_num(v)
        if got is not None:
            return got
    return None


def _coerce_num(v) -> Optional[float]:
    try:
        if v is None or isinstance(v, bool):
            return None
        # Handle "1.234,56" (TR) and "1,234.56" and plain numbers.
        if isinstance(v, str):
            s = v.strip().replace(" ", "")
            # The last separator is the decimal one: "1.234,56" or "1,234.56".
            if s.rfind(",") > s.rfind("."):
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", "")
            f = float(s)
        else:
            f = float(v)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Guarded self-test (no network) — Fonoloji live-price picker.
# Run: python -m modules.advisor.core.analyzers.fx
# ---------------------------------------------------------------------------

def _self_test() -> int:
    failures = 0

    def chk(name, cond):
        nonlocal failures
        print(f"{'OK' if cond else 'FAIL'}[{name}]")
        failures += 0 if cond else 1

    chk("flat-gram", _pick_price({"gram": 2500.0}, ["gram"]) == 2500.0)
    chk("nested-sell", _pick_price({"gram": {"selling": "2.510,00"}}, ["gram"]) == 2510.0)
    chk("wrapper", _pick_price({"data": {"usdtry": 38.5}}, ["usdtry"]) == 38.5)
    chk("us-decimal", _pick_price({"eur": "41.2"}, ["eur"]) == 41.2)
    chk("us-thousands", _coerce_num("1,234.56") == 1234.56)
    chk("none", _pick_price({"foo": "bar"}, ["gram"]) is None)
    chk("nonzero", _pick_price({"gram": 0}, ["gram"]) is None)
    chk("not-dict", _pick_price([1, 2], ["gram"]) is None)

    print("SELF-TEST", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    import sys
    sys.exit(_self_test())
