"""
CryptoAnalyzer — crypto market analyzer using ccxt public REST (free, no key).

Data source: ccxt with public REST endpoints. No API key required for
read-only OHLCV. Supported exchanges: any ccxt exchange that exposes
fetch_ohlcv — default is Binance.

Operator config (advisor_config DB):
  advisor_crypto_exchange   : exchange id for ccxt (default "binance")
  watchlist_crypto          : comma-sep ccxt pairs, e.g. "BTC/USDT,ETH/USDT"

Data source status: AVAILABLE (ccxt public, no key).

Technical indicators (identical suite to us_equities reference impl):
  - SMA20 / SMA50 crossover
  - RSI-14
  - Bollinger Bands (20-day, 2-sigma)
  - Volume ratio vs 20-day average

LLM rationale: shared rationale_helper.build_rationale() — same Anthropic
key / model resolution as all other analyzers.

ADVICE-ONLY. No orders placed. analyze() never raises.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Optional

from modules.advisor.core.base_analyzer import BaseAnalyzer
from modules.advisor.core.models import (
    AdviceResult,
    DataSourceStatus,
    Horizon,
    Market,
)
from modules.advisor.core.analyzers.technicals import compute_technicals, vote_direction

logger = logging.getLogger("advisor.analyzer.crypto")

_KEEP_BARS: dict = {Horizon.SHORT: 30, Horizon.MID: 180, Horizon.LONG: 730}
_FETCH_BARS = 790            # longest horizon plus indicator warm-up
_EXCHANGE_TTL_S = 86400.0    # reload the market list daily


class CryptoAnalyzer(BaseAnalyzer):
    """
    Crypto market analyzer using ccxt public OHLCV.

    Data source : ccxt public REST — free, no API key required.
    LLM         : Anthropic API via shared rationale_helper.
    """

    market = Market.CRYPTO

    def __init__(self, config: dict, db_pool=None):
        super().__init__(config, db_pool)
        self._exchange: Any = None
        self._exchange_key: tuple = ("", 0.0)   # (id, created)
        self._exchange_lock = threading.Lock()  # a ccxt client is not thread-safe

    # ------------------------------------------------------------------
    # BaseAnalyzer contract
    # ------------------------------------------------------------------

    def data_source_status(self) -> DataSourceStatus:
        """
        ccxt is always available (no key required for public endpoints).
        Returns NOT_CONFIGURED only if ccxt is not installed.
        """
        try:
            import ccxt  # noqa: F401
            return DataSourceStatus.AVAILABLE
        except ImportError:
            return DataSourceStatus.NOT_CONFIGURED

    async def analyze(self, symbol: str, horizon: Horizon) -> AdviceResult:
        """
        Produce an AdviceResult for a crypto pair (e.g. "BTC/USDT").
        Never raises — _error_result is returned on any failure.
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
            raise RuntimeError(f"not enough daily history for {symbol}")
        direction = vote_direction(
            signals["sma_signal"], signals["rsi_signal"], signals["bb_signal"])
        return await self._technical_result(
            symbol, horizon, signals, direction,
            source=self._exchange_key[0], price_decimals=8)

    async def _fetch_price(self, symbol: str) -> Optional[float]:
        def ticker():
            with self._exchange_lock:
                return self._client().fetch_ticker(symbol)
        return (await asyncio.to_thread(ticker)).get("last")

    def _client(self) -> Any:
        """Shared public ccxt client. Call with the lock held."""
        import ccxt

        wanted = str(self.config.get("advisor_crypto_exchange", "binance")).strip().lower()
        if wanted not in ccxt.exchanges:
            self.logger.warning("[crypto] unknown ccxt exchange %r, using binance", wanted)
            wanted = "binance"
        current, created = self._exchange_key
        if self._exchange is None or current != wanted \
                or time.monotonic() - created > _EXCHANGE_TTL_S:
            self._exchange = getattr(ccxt, wanted)({
                "enableRateLimit": True, "timeout": 15000,
                "options": {"defaultType": "spot"},
            })
            self._exchange_key = (wanted, time.monotonic())
        return self._exchange

    def _load_bars(self, symbol: str) -> Any:
        import pandas as pd

        def load():
            with self._exchange_lock:
                rows = self._client().fetch_ohlcv(symbol, timeframe="1d", limit=_FETCH_BARS)
            df = pd.DataFrame(
                rows or [], columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            return df.set_index("timestamp")

        return self._cached_bars(symbol, load)
