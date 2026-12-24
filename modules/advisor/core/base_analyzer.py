"""
BaseAnalyzer — abstract contract every market analyzer must implement.

Rules
-----
- No auto-trade logic anywhere in subclasses.
- Each analyzer is responsible for fetching its own data; it must NOT call
  pool_engine, risk_manager, or any other trading-module engine.
- A "not configured" data source MUST return AdviceResult with
  data_source_status=NOT_CONFIGURED rather than raising. Fail-soft.
- analyze() is async; I/O (yfinance, ccxt, HTTP) goes here.
"""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional, Tuple

from modules.advisor.core.analyzers.levels import horizon_levels, signal_confidence
from modules.advisor.core.models import (
    AdviceResult,
    DataSourceStatus,
    Direction,
    Horizon,
    Market,
)
from modules.advisor.core.rationale_helper import build_rationale


PRICE_MAX_AGE_S = 900.0
BARS_TTL_S = 600.0
MAX_CACHED_SYMBOLS = 200
BARS_MAX_AGE = timedelta(days=12)  # longer than any exchange holiday


def _age(timestamp: Any) -> timedelta:
    moment = timestamp.to_pydatetime()
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - moment


class BaseAnalyzer(ABC):
    """
    Abstract market analyzer.

    Subclasses implement analyze() for a specific market segment.
    The advice_engine calls analyze() once per cycle per symbol per horizon.
    """

    #: Market segment this analyzer covers (set in subclass class body).
    market: Market

    def __init__(self, config: dict, db_pool=None):
        """
        Parameters
        ----------
        config  : dict of advisor_config keys relevant to this analyzer.
        db_pool : asyncpg pool for DB reads (e.g. reading config overrides).
                  May be None when running in unit-test mode.
        """
        self.config = config
        self.db_pool = db_pool
        self.logger = logging.getLogger(
            f"advisor.analyzer.{self.__class__.__name__}"
        )
        self._prices: Dict[str, Tuple[float, float]] = {}  # symbol -> (time, price)
        self._bars: Dict[str, Tuple[float, Any]] = {}      # symbol -> (time, DataFrame)

    @abstractmethod
    async def analyze(self, symbol: str, horizon: Horizon) -> AdviceResult:
        """
        Produce a single AdviceResult for (symbol, horizon).

        Must never raise — catch all exceptions and return an AdviceResult
        with data_source_status=ERROR and a descriptive data_source_note.

        Parameters
        ----------
        symbol  : Ticker string in the market's native format
                  (e.g. "AAPL", "BTC/USDT", "THYAO.IS", "XAUUSD",
                   "Tera Portfoy Para Piyasasi Fonu").
        horizon : SHORT / MID / LONG.

        Returns
        -------
        AdviceResult — always, never None.
        """

    @abstractmethod
    def data_source_status(self) -> DataSourceStatus:
        """
        Return the current availability of the underlying data source.
        Called at module startup and exposed on the health endpoint.
        Subclasses should check required API keys / connectivity.
        """

    # ------------------------------------------------------------------
    # Prices and bars
    # ------------------------------------------------------------------

    def remember_price(self, symbol: str, price: Any) -> None:
        if price is not None and math.isfinite(price) and price > 0:
            self._prices[symbol] = (time.monotonic(), float(price))

    async def current_price(self, symbol: str) -> Optional[float]:
        """Newest price of a symbol, or None. Never a stale one: marks and
        simulated closes are booked at this price. Never raises."""
        seen = self._prices.get(symbol)
        if seen and time.monotonic() - seen[0] < PRICE_MAX_AGE_S:
            return seen[1]
        try:
            price = await self._fetch_price(symbol)
        except Exception as exc:
            self.logger.warning("no current price for %s: %s", symbol, exc)
            return None
        self.remember_price(symbol, price)
        return price if price is not None and math.isfinite(price) and price > 0 else None

    async def _fetch_price(self, symbol: str) -> Optional[float]:
        """Default: a plain analysis, which remembers the price it saw."""
        started = time.monotonic()
        await self.analyze(symbol, Horizon.SHORT)
        seen = self._prices.get(symbol)
        return seen[1] if seen and seen[0] >= started else None

    def _cached_bars(self, symbol: str, load: Callable[[], Any],
                     ttl: float = BARS_TTL_S) -> Any:
        """Daily bars of a symbol, loaded once per `ttl`. All horizons
        read the same bars, so one download serves them all. Runs in a thread."""
        hit = self._bars.get(symbol)
        if hit and time.monotonic() - hit[0] < ttl:
            return hit[1]
        bars = load()
        if bars is not None and len(bars) and _age(bars.index[-1]) > BARS_MAX_AGE:
            # Delisted symbols keep returning their last bars forever.
            self.logger.debug("%s: newest bar is %s, ignored", symbol, bars.index[-1])
            bars = None
        if len(self._bars) >= MAX_CACHED_SYMBOLS:
            self._bars.clear()
        self._bars[symbol] = (time.monotonic(), bars)
        return bars

    # ------------------------------------------------------------------
    # Result factories
    # ------------------------------------------------------------------

    async def _technical_result(
        self,
        symbol: str,
        horizon: Horizon,
        signals: dict,
        direction: Direction,
        *,
        source: str,
        price_decimals: int,
        status: DataSourceStatus = DataSourceStatus.AVAILABLE,
        note: str = "",
        n_votes: int = 3,
        rationale: Optional[str] = None,
        model_id: str = "",
        extra: Optional[dict] = None,
    ) -> AdviceResult:
        """Levels, confidence and rationale for computed technicals."""
        self.remember_price(symbol, signals["close"])
        config = self.config
        confidence = signal_confidence(signals, horizon, config=config, n_votes=n_votes)
        entry_low, entry_high, target, stop = horizon_levels(
            signals, direction, horizon, config=config, price_decimals=price_decimals)
        extra = {"klines_df": signals.get("df"), "data_source": source, **(extra or {})}
        if rationale is None:
            # Do not spend the paid LLM budget on advice nobody will act on.
            if direction == Direction.NEUTRAL \
                    or confidence < float(config.get("min_confidence", 0.35)):
                config = {**config, "_advisor_force_rule_based": "true"}
            rationale = await build_rationale(
                symbol=symbol, market=self.market, horizon=horizon, signals=signals,
                direction=direction, config=config, caller_logger=self.logger, extra=extra)
            model_id = extra.pop("rationale_model")
        return AdviceResult(
            market=self.market, symbol=symbol, horizon=horizon, direction=direction,
            entry_low=entry_low, entry_high=entry_high, target_price=target, stop_price=stop,
            confidence=confidence, rationale=rationale, model_id=model_id,
            data_source_status=status, data_source_note=note,
            sim_enabled=str(self.config.get("sim_default_enabled", "false")).lower() == "true",
            sim_amount_usd=float(self.config.get("sim_default_amount_usd", 1000)),
            extra=extra,
        )

    def _not_configured(
        self,
        symbol: str,
        horizon: Horizon,
        note: str,
    ) -> AdviceResult:
        """
        Convenience factory for a NOT_CONFIGURED result stub.
        Use this in subclasses that lack data source credentials.
        """
        return AdviceResult(
            market=self.market,
            symbol=symbol,
            horizon=horizon,
            direction=Direction.NEUTRAL,
            confidence=0.0,
            rationale="Data source not configured. See data_source_note.",
            data_source_status=DataSourceStatus.NOT_CONFIGURED,
            data_source_note=note,
        )

    def _error_result(
        self,
        symbol: str,
        horizon: Horizon,
        exc: Exception,
    ) -> AdviceResult:
        """
        Convenience factory for a runtime ERROR result.
        """
        # These are fail-soft DATA-availability errors (e.g. a symbol with no
        # data on any source), not code bugs — log a one-line WARNING without
        # the useless 'NoneType: None' traceback that flooded advisor_errors.log.
        self.logger.warning(
            f"Analyzer data error for {symbol}/{horizon.value}: {exc}"
        )
        return AdviceResult(
            market=self.market,
            symbol=symbol,
            horizon=horizon,
            direction=Direction.NEUTRAL,
            confidence=0.0,
            rationale="Data fetch error. Retry next cycle.",
            data_source_status=DataSourceStatus.ERROR,
            data_source_note=str(exc)[:500],
        )

    async def health_check(self) -> dict:
        """
        Returns a health dict for the dashboard's /api/advisor/health endpoint.
        Override in subclasses that have richer connectivity checks.
        """
        return {
            "analyzer": self.__class__.__name__,
            "market": self.market.value,
            "data_source_status": self.data_source_status().value,
        }
