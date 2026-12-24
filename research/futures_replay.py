"""Replay the futures engine itself, hour by hour, on archived candles and funding.

    python -m research.futures_replay --dir research/data --start 2025-01-01 --end 2026-11-30

Stops fill at the stop price or worse, inside the hour that reaches them.
"""
import argparse
import asyncio
import datetime as dt
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

os.environ["DRY_RUN"] = "true"

import modules.futures_trading.core.futures_engine as fe  # noqa: E402
import modules.futures_trading.futures_risk_manager as rm  # noqa: E402
from modules.futures_trading.config.futures_config_manager import (  # noqa: E402
    FuturesConfigManager, FuturesConfigType, FuturesPositionConfig)

HOUR_MS, PRICES = 3_600_000, ("open", "high", "low", "close")


def load(directory: Path) -> dict:
    """{"BTC/USDT": hourly frame with prices and the funding rate paid that hour}"""
    frames = {}
    for path in sorted(directory.glob("*USDT_1h.csv")):
        pair = path.name[:-len("_1h.csv")]
        candles = pd.read_csv(path, usecols=["open_time", *PRICES])
        candles = candles.drop_duplicates("open_time").set_index("open_time").sort_index()
        candles.index = pd.to_datetime(candles.index, unit="ms")
        funding = pd.read_csv(directory / f"{pair}_fund.csv")
        rates = pd.Series(funding["last_funding_rate"].values,
                          index=pd.to_datetime(funding["calc_time"], unit="ms").dt.floor("h"))
        candles["fund"] = rates[~rates.index.duplicated()].reindex(candles.index).fillna(0.0)
        frames[pair[:-4] + "/USDT"] = candles
    if "BTC/USDT" not in frames:
        raise SystemExit(f"no candles in {directory}; run python -m research.data first")
    return frames


class ReplayClient:
    """Answers the engine's market questions as of `self.i`, never later."""
    connected, live, taker_fee = True, False, 0.0005

    def __init__(self, frames: dict):
        index = frames["BTC/USDT"].index
        self.index = index
        self.ms = ((index - pd.Timestamp(0)) // pd.Timedelta("1ms")).values
        self.i, self.scanning, self.engine = 0, False, None
        self.hourly, self.daily = {}, {}
        for pair, frame in frames.items():
            prices = frame[list(PRICES)].reindex(index).ffill()
            self.hourly[pair] = {k: prices[k].values for k in PRICES}
            self.hourly[pair]["fund"] = frame["fund"].reindex(index).fillna(0.0).values
            days = prices.resample("1D").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"})
            self.daily[pair] = [[int(t.value // 10**6), *map(float, row), 0.0]
                                for t, row in zip(days.index, days.values)]
        self.first_day = self.daily["BTC/USDT"][0][0]

    def now_ms(self) -> int:
        return int(self.ms[self.i]) + 1000

    def has_market(self, pair):
        return pair in self.hourly

    def round_quantity(self, pair, notional, price):
        return notional / price

    async def close(self):
        pass

    def _price(self, pair) -> float:
        bar = {k: self.hourly[pair][k][self.i] for k in PRICES}
        position = self.engine.active_positions.get(pair)
        if not (self.scanning and position and position.stop_loss):
            return float(bar["open"])
        stop = position.stop_loss
        if position.side.sign > 0 and bar["low"] <= stop:
            return float(min(bar["open"], stop))
        if position.side.sign < 0 and bar["high"] >= stop:
            return float(max(bar["open"], stop))
        return float(bar["close"])

    async def get_prices(self, pairs):
        return {p: self._price(p) for p in pairs if p in self.hourly}

    async def get_closed_daily(self, pair, count):
        day = (self.now_ms() // fe.DAY_MS * fe.DAY_MS - self.first_day) // fe.DAY_MS
        return self.daily[pair][max(0, day - count):day]

    async def get_funding_events(self, pair, since, until=None):
        until = until or self.now_ms()
        first = max(0, int((since - self.ms[0]) // HOUR_MS))
        rates = self.hourly[pair]["fund"]
        return [(int(self.ms[i]), float(rates[i]))
                for i in range(first, min(len(self.ms), first + 400))
                if rates[i] and since < self.ms[i] <= until]

    async def get_funding_rate(self, pair):
        known = np.flatnonzero(self.hourly[pair]["fund"][:self.i + 1])
        return float(self.hourly[pair]["fund"][known[-1]]) if len(known) else 0.0


async def replay(frames: dict, start: str, end: str, max_positions: int,
                 capital: float = 10_000.0) -> dict:
    client = ReplayClient(frames)
    # Simulated time for the engine and its risk manager only.
    fe.now_ms = client.now_ms
    fe.utcnow = lambda: dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=client.now_ms())
    fe.time = SimpleNamespace(monotonic=lambda: client.now_ms() / 1000,
                              time=lambda: client.now_ms() / 1000)
    rm._now = fe.utcnow
    config = FuturesConfigManager()
    config.configs[FuturesConfigType.POSITION] = FuturesPositionConfig(
        capital_allocation=capital, max_positions=max_positions, max_position_usd=1e9)
    engine = fe.FuturesTradingEngine(
        config, None, client, rm.FuturesRiskManager(config.risk_manager_config()))
    engine.risk_metrics.last_reset = dt.datetime(2020, 1, 1)
    client.engine = engine

    async def fixed_config():
        pass

    engine._maybe_reload_config = fixed_config
    first, last = client.index.searchsorted([pd.Timestamp(start), pd.Timestamp(end)])
    for client.i in range(first, last):
        engine.risk_metrics.reset_if_new_day()
        if client.index[client.i].hour == 0:
            client.scanning = False
            await engine._monitor_positions()
            await engine._daily_decision()
        client.scanning = True
        await engine._monitor_positions()
    net = sorted((float(t.net_pnl) for t in engine._unsaved), reverse=True)
    stats, total = engine._performance(), sum(net)
    return {"trades": len(net), "net_usd": round(total),
            "profit_factor": round(stats["profit_factor"], 2), "sharpe": round(stats["sharpe"], 2),
            "max_drawdown_pct": round(stats["max_drawdown_pct"], 1),
            "best_five_share_pct": round(100 * sum(net[:5]) / total) if total > 0 else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", type=Path, default=Path("research/data"))
    parser.add_argument("--start", default="2025-01-01")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--max-positions", type=int, default=5)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    print(asyncio.run(replay(load(args.dir), args.start, args.end, args.max_positions)))


if __name__ == "__main__":
    main()
