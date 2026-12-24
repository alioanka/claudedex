"""
USEquitiesAnalyzer — reference implementation using yfinance (free, no key).

Covers NASDAQ / NYSE equities. Data source: yfinance (Yahoo Finance).
This is the template analyzer — the others (BIST, FX, MIDAS_FUNDS) mirror
this structure but their data sources require operator setup.

Data source: FREE (yfinance). No API key required.
Installed via: pip install yfinance

LLM rationale: calls Anthropic API via the shared rationale_helper module.
Model id is loaded from advisor_config.advisor_anthropic_model (default
claude-opus-4-5). Loud WARNING on 404; never silent-fallback — rule-based
text is produced instead.

Prompt injection: strip non-printable chars + truncate before LLM call
(handled inside rationale_helper._sanitize).

ADVICE-ONLY: This analyzer produces no orders. The rationale field is
the only LLM output; it is stored in advisor_advice.rationale (read-only).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from modules.advisor.core.base_analyzer import BaseAnalyzer
from modules.advisor.core.models import (
    AdviceResult,
    DataSourceStatus,
    Horizon,
    Market,
)
from modules.advisor.core.analyzers.technicals import compute_technicals, vote_direction
from modules.advisor.core.data.yf_bars import last_close, yfinance_daily

logger = logging.getLogger("advisor.analyzer.us_equities")

_KEEP_BARS: dict = {Horizon.SHORT: 30, Horizon.MID: 180, Horizon.LONG: 730}


class USEquitiesAnalyzer(BaseAnalyzer):
    """
    US Equities analyzer (NASDAQ / NYSE).

    Data source : yfinance — free, no key required.
    LLM         : Anthropic API (advisor's own key — advisor_anthropic_api_key
                  in advisor_config or ADVISOR_ANTHROPIC_API_KEY env var).

    Technical signals computed (all on daily bars):
      - 20-day / 50-day SMA crossover (trend bias)
      - RSI-14 (momentum + overbought/oversold)
      - 20-day Bollinger Bands (volatility)
      - Average Volume vs 20-day average (volume confirmation)

    LLM rationale: the computed signal summary is sent to Claude for a
    natural-language explanation. The LLM does NOT make the directional
    decision — technicals drive direction; the LLM explains it.
    """

    market = Market.US_EQUITIES

    def __init__(self, config: dict, db_pool=None):
        super().__init__(config, db_pool)

    # ------------------------------------------------------------------
    # BaseAnalyzer contract
    # ------------------------------------------------------------------

    def data_source_status(self) -> DataSourceStatus:
        """yfinance is always available (no key); return AVAILABLE."""
        try:
            import yfinance  # noqa: F401
            return DataSourceStatus.AVAILABLE
        except ImportError:
            return DataSourceStatus.NOT_CONFIGURED

    async def analyze(self, symbol: str, horizon: Horizon) -> AdviceResult:
        """
        Produce an AdviceResult for a US equity symbol.
        """
        try:
            return await self._analyze_internal(symbol, horizon)
        except Exception as exc:
            return self._error_result(symbol, horizon, exc)

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    async def _analyze_internal(self, symbol: str, horizon: Horizon) -> AdviceResult:
        bars = await asyncio.to_thread(self._load_bars, symbol)
        signals = None if bars is None else compute_technicals(bars, _KEEP_BARS[horizon])
        if signals is None:
            raise RuntimeError(f"yfinance returned no usable history for {symbol}")
        direction = vote_direction(
            signals["sma_signal"], signals["rsi_signal"], signals["bb_signal"])
        return await self._technical_result(
            symbol, horizon, signals, direction, source="yfinance", price_decimals=4)

    async def _fetch_price(self, symbol: str) -> Optional[float]:
        return last_close(await asyncio.to_thread(self._load_bars, symbol))

    def _load_bars(self, symbol: str) -> Any:
        return self._cached_bars(symbol, lambda: yfinance_daily(symbol))
