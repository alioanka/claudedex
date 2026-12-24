"""Forward returns of KAP disclosures, filled once a day. Advice only.

Anchor: the OPEN of the first trading session after the disclosure's Istanbul
date, whatever the time of day, so no price from before the news was public is
used. return_Nd = close N sessions after the anchor session / anchor open - 1.

Sessions are the rows of the price history itself, so BIST holidays need no
calendar. Today's bar is ignored because it is not final. A window that has not
matured stays NULL and is retried on the next run.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from modules.advisor.core.data.yf_bars import borsapy_daily, yfinance_daily
from modules.advisor.core.kap.kap_store import (
    get_disclosures_needing_returns,
    upsert_return_row,
)

logger = logging.getLogger("advisor.kap.accumulator")

_ISTANBUL = timezone(timedelta(hours=3))
_WINDOWS = (1, 3, 5, 10, 30)  # the return_* columns of kap_returns
_RUN_HOUR_UTC = 3             # 06:00 Istanbul
_FETCH_TIMEOUT_S = 45


def _load_bars(ticker: str) -> Tuple[Any, str]:
    """(daily bars, source). Blocking: run in a thread."""
    bare = ticker.upper().replace(".IS", "")
    for source, load in (("borsapy", lambda: borsapy_daily(bare, "6mo")),
                         ("yfinance", lambda: yfinance_daily(f"{bare}.IS"))):
        try:
            df = load()
        except Exception as exc:
            logger.debug("[accumulator] %s has no bars for %s: %s", source, bare, exc)
            continue
        if df is not None and {"open", "close"} <= set(df.columns):
            return df.sort_index(), source
    return None, "none"


def forward_returns(df: Any, disclosed_at: datetime, windows: List[int],
                    today: date) -> Tuple[Optional[float], Optional[date], Dict[str, float]]:
    """(anchor price, anchor date, {'1d': return, ...}) from daily bars."""
    first = disclosed_at.astimezone(_ISTANBUL).date()
    bars = df.dropna(subset=["open", "close"])
    bars = bars[[first < ts.date() < today for ts in bars.index]]
    if bars.empty or not float(bars["open"].iloc[0]) > 0:
        return None, None, {}
    anchor = float(bars["open"].iloc[0])
    returns = {f"{w}d": round(float(bars["close"].iloc[w]) / anchor - 1, 6)
               for w in windows if w < len(bars)}
    return anchor, bars.index[0].date(), returns


class ReturnAccumulator:
    def __init__(self, config: dict, db_pool=None):
        self.config = config
        self.db_pool = db_pool

    def _windows(self) -> List[int]:
        raw = str(self.config.get("kap_return_windows") or "")
        chosen = [w for w in _WINDOWS if str(w) in {p.strip() for p in raw.split(",")}]
        return chosen or list(_WINDOWS)

    async def run_daily(self) -> None:
        while True:
            try:
                await self.run_once()
            except Exception as exc:
                logger.warning("[accumulator] run failed: %s", exc, exc_info=True)
            now = datetime.now(timezone.utc)
            target = now.replace(hour=_RUN_HOUR_UTC, minute=0, second=0, microsecond=0)
            if target <= now:
                target += timedelta(days=1)
            await asyncio.sleep((target - now).total_seconds())

    async def run_once(self) -> None:
        windows = self._windows()
        # Sessions to calendar days: 30 sessions span about 43 days, more
        # around the Bayram holidays.
        pending = await get_disclosures_needing_returns(
            self.db_pool, max_age_days=int(max(windows) * 1.5) + 20)
        by_ticker: Dict[str, List[dict]] = defaultdict(list)
        for row in pending:
            by_ticker[row["ticker"]].append(row)

        today = datetime.now(_ISTANBUL).date()
        priced = unpriced = 0
        for ticker, rows in by_ticker.items():
            try:
                df, source = await asyncio.wait_for(
                    asyncio.to_thread(_load_bars, ticker), _FETCH_TIMEOUT_S)
            except asyncio.TimeoutError:
                df, source = None, "none"
            for row in rows:
                anchor, anchor_date, returns = (None, None, {}) if df is None else \
                    forward_returns(df, row["disclosed_at"], windows, today)
                # Written even without a price: last_computed moves the row to
                # the back of the queue, so others get their turn.
                await upsert_return_row(
                    self.db_pool, disclosure_id=row["disclosure_id"], ticker=ticker,
                    anchor_price=anchor, anchor_date=anchor_date,
                    returns=returns, price_source=source)
                priced += anchor is not None
                unpriced += anchor is None
        logger.info("[accumulator] %d disclosures over %d tickers: %d priced, %d without a price",
                    len(pending), len(by_ticker), priced, unpriced)
