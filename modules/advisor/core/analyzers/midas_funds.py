"""
MidasFundsAnalyzer: Turkish mutual funds (TEFAS codes such as TPP) on Midas.

NAV history sources, first one that answers wins:
  1. Fonoloji API, when ADVISOR_FONOLOJI_API_KEY is set (or the source is
     'fonoloji'). FonolojiClient owns caching, back-off and the quota.
  2. tefas-crawler (package `tefas`), the free default.
  3. tefasfon, an alternative wrapper (DEGRADED).
advisor_midas_data_source='manual' uses the NAV entered on /advisor/portfolio
and gives no technical advice. The old 'tefas_scrape' value means "automatic":
the endpoint it named has returned 404 since TEFAS replaced its site.

Funds publish one NAV a day, so only SMA and RSI vote. ADVICE-ONLY.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from modules.advisor.core.analyzers.technicals import rsi, rsi_vote, sma_vote, vote_direction
from modules.advisor.core.base_analyzer import BaseAnalyzer
from modules.advisor.core.data.activation import (
    prefer_fonoloji_midas as _prefer_fonoloji,
)
from modules.advisor.core.data.fonoloji_client import (
    FonolojiClient,
    resolve_api_key as _fonoloji_api_key,
)
from modules.advisor.core.data.yf_bars import HISTORY_DAYS
from modules.advisor.core.models import (
    AdviceResult,
    DataSourceStatus,
    Direction,
    Horizon,
    Market,
)

logger = logging.getLogger("advisor.analyzer.midas_funds")

_KEEP_BARS: dict = {Horizon.SHORT: 30, Horizon.MID: 180, Horizon.LONG: 730}
_MIN_NAVS = 20

_NOT_CONFIGURED_NOTE = (
    "No fund data source. Install tefas-crawler (free), or set "
    "ADVISOR_FONOLOJI_API_KEY in Secure Credentials, or set "
    "advisor_midas_data_source='manual' and enter NAVs on /advisor/portfolio. "
    "watchlist_midas_funds takes TEFAS codes, e.g. 'TPP,AKP' "
    "(see https://www.tefas.gov.tr)."
)


def _flag(config: dict, key: str, default: bool) -> bool:
    return str((config or {}).get(key, default)).strip().lower() in ("true", "1", "yes", "on")


def _tefas_crawler_available() -> bool:
    try:
        import tefas  # noqa: F401  (tefas-crawler installs as 'tefas')
        return True
    except ImportError:
        return False


def _tefasfon_available() -> bool:
    try:
        import tefasfon  # noqa: F401
        return True
    except ImportError:
        return False


class MidasFundsAnalyzer(BaseAnalyzer):
    """Turkish mutual fund analyzer. See the module docstring for sources."""

    market = Market.MIDAS_FUNDS

    KNOWN_FUNDS = {
        "TPP": "Tera Portfoy Para Piyasasi Fonu",
        "AKP": "Ak Portfoy Para Piyasasi Katilim Fonu",
        "MAC": "Midas AI Cathie Wood Fonu",
        "TI2": "Tacirler Portfoy BIST-100 Endeks Fonu",
        "TTE": "Tacirler Portfoy Teknoloji Yabanci HISSE Fonu",
    }

    def __init__(self, config: dict, db_pool=None):
        super().__init__(config, db_pool)
        self._source: dict = {}  # symbol -> source of its cached NAVs

    def _sources(self) -> list:
        """(name, loader, status) of every usable source, best first."""
        wanted = self.config.get("advisor_midas_data_source", "")
        sources = []
        if _prefer_fonoloji(self.config):
            sources.append(("fonoloji", self._fetch_fonoloji, DataSourceStatus.AVAILABLE))
        if wanted != "tefasfon" and _tefas_crawler_available():
            sources.append(("tefas_crawler", _fetch_tefas_crawler, DataSourceStatus.AVAILABLE))
        if wanted != "tefas_crawler" and _tefasfon_available():
            sources.append(("tefasfon", _fetch_tefasfon, DataSourceStatus.DEGRADED))
        return sources

    def data_source_status(self) -> DataSourceStatus:
        if self.config.get("advisor_midas_data_source", "") == "manual":
            return DataSourceStatus.DEGRADED
        sources = self._sources()
        return sources[0][2] if sources else DataSourceStatus.NOT_CONFIGURED

    async def analyze(self, symbol: str, horizon: Horizon) -> AdviceResult:
        """Advice for a fund code. Never raises."""
        try:
            if self.config.get("advisor_midas_data_source", "") == "manual":
                return await self._analyze_manual(symbol, horizon)
            if not self._sources():
                return self._not_configured(symbol, horizon, _NOT_CONFIGURED_NOTE)
            navs = await asyncio.to_thread(self._load_navs, symbol)
            if navs is None:
                return self._not_configured(
                    symbol, horizon,
                    f"No source returned NAV history for fund '{symbol}'. Check the "
                    "code on https://www.tefas.gov.tr and the network.")
            return await self._advise(symbol, horizon, navs)
        except Exception as exc:
            return self._error_result(symbol, horizon, exc)

    async def _fetch_price(self, symbol: str) -> Optional[float]:
        if self.config.get("advisor_midas_data_source", "") == "manual":
            return await self._read_last_manual_nav(symbol)
        navs = await asyncio.to_thread(self._load_navs, symbol)
        return None if navs is None else float(navs["close"].iloc[-1])

    def _load_navs(self, symbol: str) -> Any:
        return self._cached_bars(symbol, lambda: self._download_navs(symbol.upper()))

    def _download_navs(self, code: str) -> Any:
        for name, fetch, status in self._sources():
            try:
                navs = _normalize_nav_df(fetch(code))
            except Exception as exc:
                logger.warning("[midas_funds] %s failed for %s: %s: %s",
                               name, code, type(exc).__name__, str(exc)[:200])
                continue
            if navs is not None and len(navs) >= _MIN_NAVS:
                self._source[code] = (name, status)
                return navs
        return None

    def _fetch_fonoloji(self, code: str) -> Any:
        client = FonolojiClient(self.config)
        if not client.enabled:
            return None
        return _fonoloji_payload_to_df(client.fund_history(code, period="5y"))

    async def _advise(self, symbol: str, horizon: Horizon, navs: Any) -> AdviceResult:
        signals = _compute_fund_signals(navs, _KEEP_BARS[horizon])
        source, status = self._source[symbol.upper()]
        rationale, model_id = await self._ai_summary(symbol)
        return await self._technical_result(
            symbol, horizon, signals,
            vote_direction(signals["sma_signal"], signals["rsi_signal"]),
            source=source, price_decimals=4, status=status, n_votes=2,
            note=f"Daily NAV via {source}. "
                 f"Fund: {self.KNOWN_FUNDS.get(symbol.upper(), symbol)}.",
            rationale=rationale, model_id=model_id,
            extra={"rationale_source": "fonoloji_ai_summary" if rationale else "llm"})

    async def _ai_summary(self, symbol: str) -> tuple:
        """Fonoloji's free fund summary as (rationale, model), or (None, "").
        It replaces a paid LLM call."""
        if not (_fonoloji_api_key(self.config)
                and _flag(self.config, "advisor_fonoloji_ai_summary_enabled", True)):
            return None, ""
        try:
            answer = await asyncio.to_thread(
                FonolojiClient(self.config).fund_ai_summary, symbol.upper())
            text = str(answer["summary"] or "").strip() if isinstance(answer, dict) else ""
        except Exception as exc:
            logger.debug("[midas_funds] no Fonoloji summary for %s: %s", symbol, exc)
            return None, ""
        if not text:
            return None, ""
        return ("[Fonoloji AI ozeti — yatirim tavsiyesi DEGILDIR / ADVICE-ONLY] " + text,
                f"fonoloji:{answer.get('model', 'ai-summary')}")

    async def _analyze_manual(self, symbol: str, horizon: Horizon) -> AdviceResult:
        """
        Manual NAV entry path. Operator enters current NAV via
        /advisor/portfolio dashboard page. No historical series -> NEUTRAL.
        """
        fund_name = self.KNOWN_FUNDS.get(symbol.upper(), symbol)
        note = (
            f"Manual NAV entry mode for {fund_name} ({symbol}). "
            "No historical series available -- technical analysis not possible. "
            "Enter current NAV and notes via /advisor/portfolio. "
            "Upgrade: pip install tefas-crawler for AVAILABLE data source."
        )

        last_nav = await self._read_last_manual_nav(symbol)
        if last_nav:
            self.remember_price(symbol, last_nav)

        return AdviceResult(
            market=self.market,
            symbol=symbol,
            horizon=horizon,
            direction=Direction.NEUTRAL,
            entry_low=round(last_nav * 0.999, 4) if last_nav else None,
            entry_high=round(last_nav * 1.001, 4) if last_nav else None,
            confidence=0.0,
            rationale=(
                f"Manual NAV entry for {fund_name}. "
                "No technical analysis without historical price data. "
                "Review fund performance on tefas.gov.tr and enter notes "
                "in the portfolio page."
            ),
            model_id="",
            data_source_status=DataSourceStatus.DEGRADED,
            data_source_note=note,
            sim_enabled=False,  # can't open a sim without price history
            sim_amount_usd=float(self.config.get("sim_default_amount_usd", 1000)),
            extra={"data_source": "manual", "last_nav": last_nav},
        )

    async def _read_last_manual_nav(self, symbol: str) -> Optional[float]:
        """
        Try to read the last operator-entered NAV from advisor_portfolio table.
        Returns None if DB unavailable or no entry exists.
        """
        if self.db_pool is None:
            return None
        try:
            async with self.db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT current_price FROM advisor_portfolio
                    WHERE symbol = $1 AND market = 'midas_funds'
                    ORDER BY updated_at DESC LIMIT 1
                    """,
                    symbol.upper(),
                )
                if row and row["current_price"] is not None:
                    return float(row["current_price"])
        except Exception as exc:
            self.logger.debug(
                "[midas_funds] Could not read manual NAV for %s: %s", symbol, exc
            )
        return None


def _fetch_tefas_crawler(code: str) -> Any:
    from tefas import Crawler

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=HISTORY_DAYS)
    return Crawler().fetch(
        start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
        name=code, columns=["code", "date", "price"])


def _fetch_tefasfon(code: str) -> Any:
    from tefasfon import get_funds

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=HISTORY_DAYS)
    for fund_type in ("YAT", "EMK", "BYF"):  # securities, pension, exchange traded
        df = get_funds(
            fund_type=fund_type, fund_codes=[code],
            start_date=start.strftime("%d.%m.%Y"), end_date=end.strftime("%d.%m.%Y"))
        if df is not None and not getattr(df, "empty", True):
            return df
    return None


def _compute_fund_signals(df: Any, keep_bars: int) -> dict:
    """SMA and RSI of a NAV series. There is no OHLCV, so no Bollinger vote and
    the volatility unit is the deviation of daily returns instead of ATR."""
    close = df["close"]
    sma20 = float(close.rolling(20, min_periods=1).mean().iloc[-1])
    sma50 = float(close.rolling(50 if len(close) >= 50 else 20, min_periods=1).mean().iloc[-1])
    rsi_value = float(rsi(close).iloc[-1])
    volatility = float(close.pct_change().tail(20).std())
    return {
        "close": float(close.iloc[-1]),
        "sma20": sma20,
        "sma50": sma50,
        "rsi": rsi_value,
        "sma_signal": sma_vote(sma20, sma50),
        "rsi_signal": rsi_vote(rsi_value),
        "bb_signal": 0,
        "vol_ratio": 1.0,
        "atr_pct": volatility if volatility > 0 else None,
        "df": df[["close"]].tail(keep_bars),
    }


def _fonoloji_payload_to_df(payload):
    """
    Turn a Fonoloji NAV JSON payload (list, or dict wrapping the list) into a
    normalised NAV DataFrame via `_normalize_nav_df`. Returns None on any shape
    we can't recognise. Pure + offline-testable.
    """
    try:
        import pandas as pd
    except ImportError:
        return None
    if payload is None:
        return None

    records = None
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        # Verified Fonoloji NAV shape wraps the series under "points"; keep the
        # other common TEFAS-ish wrapper keys for defensive tolerance.
        for k in ("points", "data", "result", "results", "history", "items",
                  "prices", "navs", "nav", "rows", "list"):
            v = payload.get(k)
            if isinstance(v, list) and v:
                records = v
                break
            # Sometimes nested one level deeper, e.g. {"data": {"history": [...]}}
            if isinstance(v, dict):
                for k2 in ("history", "items", "data", "prices", "navs", "list"):
                    v2 = v.get(k2)
                    if isinstance(v2, list) and v2:
                        records = v2
                        break
            if records:
                break
    if not records or not isinstance(records, list):
        return None
    # Filter to dict rows only.
    records = [r for r in records if isinstance(r, dict)]
    if not records:
        return None
    try:
        df = pd.DataFrame(records)
    except Exception:
        return None
    return _normalize_nav_df(df)


def _normalize_nav_df(df):
    """
    Normalise any TEFAS-source DataFrame to a DatetimeIndex + numeric 'close'.

    Accepts the column names every supported source emits:
      tefas-crawler : date, price
      tefasfon      : tarih, fiyat, borsaBultenFiyat
      raw scrape    : TARIH (epoch-ms), FIYAT, BORSABULTENFIYAT
      fonoloji      : date/tarih/datetime + price/fiyat/nav/value
    Returns a cleaned DataFrame with a single 'close' column indexed by date,
    or None if no usable price/date columns are present. Pure + offline-testable.
    """
    try:
        import pandas as pd
    except ImportError:
        return None
    if df is None or getattr(df, "empty", True):
        return None

    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]

    col_map = {}
    for c in df.columns:
        if c in ("price", "fiyat", "nav", "value", "borsabultenfiyat"):
            col_map[c] = "close"
        elif c in ("date", "tarih", "datetime", "timestamp"):
            col_map[c] = "date"
    df = df.rename(columns=col_map)
    df = df.loc[:, ~df.columns.duplicated()]

    if "close" not in df.columns:
        return None

    # date may be a column or already the index
    if "date" in df.columns:
        raw = df["date"]
        num = pd.to_numeric(raw, errors="coerce")
        # Treat large numerics as epoch-ms (TEFAS BindHistoryInfo TARIH).
        if num.notna().mean() > 0.5 and float(num.dropna().abs().max() or 0) > 1e11:
            df["date"] = pd.to_datetime(num, unit="ms", errors="coerce")
        else:
            # ISO (YYYY-MM-DD, from tefas-crawler/tefasfon) must NOT use
            # dayfirst; only the dotted dd.mm.yyyy TEFAS form does.
            sample = raw.astype(str).str.strip()
            is_iso = sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.5
            df["date"] = pd.to_datetime(
                raw, dayfirst=not is_iso, errors="coerce"
            )
        df = df.dropna(subset=["date"]).set_index("date")

    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["close"]).sort_index()
    return df if not df.empty else None


# ---------------------------------------------------------------------------
# Guarded offline self-test (mock payloads through the parse/rename path).
# Run: python -m modules.advisor.core.analyzers.midas_funds
# Does NOT hit tefas.gov.tr -- only validates the column mapping + signal math.
# ---------------------------------------------------------------------------

def _self_test() -> int:
    try:
        import pandas as pd
    except ImportError:
        print("SKIP: pandas not installed")
        return 0

    import datetime as _dt

    dates = [
        (_dt.date(2026, 1, 1) + _dt.timedelta(days=i)).isoformat()
        for i in range(40)
    ]
    prices = [10.0 + 0.05 * i for i in range(40)]  # gently rising NAV
    epoch_ms = [
        int(_dt.datetime(2026, 1, 1).timestamp() * 1000) + i * 86400000
        for i in range(40)
    ]

    cases = {
        "tefas-crawler": pd.DataFrame({"date": dates, "price": prices}),
        "tefasfon": pd.DataFrame(
            {"tarih": dates, "fiyat": prices, "borsaBultenFiyat": prices}
        ),
        "raw-scrape-epoch": pd.DataFrame(
            {"TARIH": epoch_ms, "FIYAT": prices, "FONKODU": ["TPP"] * 40}
        ),
        "fonoloji-value": pd.DataFrame({"date": dates, "value": prices}),
        "fonoloji-nav": pd.DataFrame({"tarih": dates, "nav": prices}),
    }

    failures = 0
    for name, raw in cases.items():
        norm = _normalize_nav_df(raw)
        if norm is None or "close" not in norm.columns or len(norm) < 10:
            print(f"FAIL[{name}]: normalize produced no usable close series")
            failures += 1
            continue
        sig = _compute_fund_signals(norm, 180)
        ok = (
            sig is not None
            and abs(sig["close"] - prices[-1]) < 1e-6
            and sig["sma_signal"] == 0
            and "df" in sig
        )
        print(
            f"{'OK' if ok else 'FAIL'}[{name}]: rows={len(norm)} "
            f"close={sig['close'] if sig else None} "
            f"sma={sig['sma_signal'] if sig else None} "
            f"rsi={round(sig['rsi'], 1) if sig else None}"
        )
        failures += 0 if ok else 1

    # Empty / garbage inputs must fail-soft to None.
    for bad in (None, pd.DataFrame(), pd.DataFrame({"foo": [1, 2]})):
        if _normalize_nav_df(bad) is not None:
            print(f"FAIL: bad input {type(bad)} did not return None")
            failures += 1

    # Fonoloji payload shapes: bare list + dict wrappers + nested wrapper.
    list_payload = [{"date": d, "value": p} for d, p in zip(dates, prices)]
    # Verified Fonoloji shape: {code, period, points:[{date, price, ...}]}.
    points_payload = {
        "code": "TPP", "period": "1y",
        "points": [{"date": d, "price": p, "total_value": None,
                    "investor_count": 100} for d, p in zip(dates, prices)],
    }
    fono_cases = {
        "fono-list": list_payload,
        "fono-data": {"data": list_payload},
        "fono-history": {"result": {"history": list_payload}},
        "fono-points": points_payload,
    }
    for name, payload in fono_cases.items():
        df = _fonoloji_payload_to_df(payload)
        ok = df is not None and "close" in df.columns and len(df) >= 10
        print(f"{'OK' if ok else 'FAIL'}[{name}]: rows={0 if df is None else len(df)}")
        failures += 0 if ok else 1
    # Garbage payloads must fail-soft to None.
    for bad in (None, {}, {"data": []}, [], [1, 2, 3], {"x": {"y": 1}}):
        if _fonoloji_payload_to_df(bad) is not None:
            print(f"FAIL: bad fonoloji payload {bad!r} did not return None")
            failures += 1

    print("SELF-TEST", "PASS" if failures == 0 else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    import sys
    sys.exit(_self_test())
