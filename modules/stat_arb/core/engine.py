"""Stat-arb engine: once per closed bar, exit open pairs, then look for entries.

Exits use the hedge fit stored at entry and never depend on the entry gates.
Pause and kill switch stop entries only. There is no code that adds to or resizes an open pair. A pair closed by the
hard stop is barred for pair_cooldown_hours, also across restarts.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from modules.stat_arb.core import pair_math
from modules.stat_arb.core.data import TIMEFRAMES, Bars, PriceFeed, last_closed_bar

logger = logging.getLogger("StatArbModule.Engine")

DEFAULT_UNIVERSE = ("BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT,"
                    "DOGE/USDT,ADA/USDT,AVAX/USDT,LINK/USDT,DOT/USDT")


def candidate_pairs(config: dict) -> List[Tuple[str, str]]:
    """Explicit `pairs` ('Y/USDT|X/USDT,...') or all universe combinations.
    Alphabetical within a pair, so each pair has one key forever."""
    explicit = str(config.get("pairs") or "")
    if explicit.strip():
        out = []
        for chunk in explicit.split(","):
            legs = [s.strip().upper() for s in chunk.split("|") if s.strip()]
            if len(legs) == 2 and legs[0] != legs[1]:
                out.append((min(legs), max(legs)))
    else:
        universe = str(config.get("universe") or DEFAULT_UNIVERSE).split(",")
        out = list(itertools.combinations(sorted({s.strip().upper() for s in universe if s.strip()}), 2))
    return list(dict.fromkeys(out))[:max(1, int(config.get("max_candidate_pairs", 45)))]


class StatArbEngine:
    def __init__(self, db_pool, config: dict, executor, module_dry_run: bool, load_config=None):
        self.db_pool = db_pool
        self.config = config or {}
        self.executor = executor
        self.module_dry_run = module_dry_run
        self._load_config = load_config
        self.running = False
        self.open_pairs: Dict[str, dict] = {}
        self.cooldown_until: Dict[str, float] = {}
        self._last_state_recorded: Dict[str, float] = {}
        self._decided_bar: Optional[int] = None
        self.stats = {"cycles": 0, "bars_decided": 0, "pairs_scanned": 0, "tradable_pairs": 0,
                      "open_pairs": 0, "entries": 0, "exits": 0, "hard_stops": 0,
                      "last_cycle_at": None, "last_error": None}

    def _num(self, key: str, default: float) -> float:
        return float(self.config.get(key, default))

    # ---- state --------------------------------------------------------------
    async def reconcile_open_positions(self) -> None:
        """Reload open pairs and running cooldowns. Raises if the DB is unavailable:
        starting flat would open a second row for a pair that is already open."""
        rows = await self.db_pool.fetch(
            "SELECT id, pair_key, long_symbol, short_symbol, notional_per_leg_usd, entry_long_price, "
            "entry_short_price, is_simulated, details, opened_at FROM stat_arb_trades WHERE status = 'open'")
        cooldown = timedelta(hours=self._num("pair_cooldown_hours", 48))
        stops = await self.db_pool.fetch(
            "SELECT pair_key, MAX(closed_at) AS at FROM stat_arb_trades "
            "WHERE exit_reason = 'hard_z_stop' AND closed_at > $1 GROUP BY pair_key",
            datetime.now(timezone.utc) - cooldown)
        self.cooldown_until = {r["pair_key"]: (r["at"] + cooldown).timestamp() for r in stops}
        self.open_pairs = {}
        for r in rows:
            if not r["is_simulated"]:
                logger.error("Pair %s (id %s) was opened with REAL money by an older version. This version "
                             "cannot trade: close it on the exchange and set its row to closed.",
                             r["pair_key"], r["id"])
                continue
            details = r["details"] or {}
            if isinstance(details, str):
                details = json.loads(details)
            self.open_pairs[r["pair_key"]] = {
                **{k: r[k] for k in ("pair_key", "long_symbol", "short_symbol", "notional_per_leg_usd",
                                     "entry_long_price", "entry_short_price", "opened_at")},
                "trade_id": r["id"], "position_side": details.get("position_side", "short_spread"),
                # Absent on rows written before the fit was stored: those time out.
                "fit": details.get("fit"), "missing_bars": 0}
        if self.open_pairs:
            logger.info("Reloaded %d open pair(s): %s", len(self.open_pairs), sorted(self.open_pairs))

    async def _record_spread_state(self, pair_key: str, y: str, x: str, ev: dict) -> None:
        now = time.monotonic()
        last = self._last_state_recorded.get(pair_key)
        if last is not None and now - last < self._num("spread_state_record_interval_s", 900):
            return
        self._last_state_recorded[pair_key] = now
        try:
            await self.db_pool.execute(
                """
                INSERT INTO stat_arb_spread_state
                    (pair_key, y_symbol, x_symbol, alpha, beta, spread, spread_mean, spread_std, zscore,
                     correlation, ar1_tstat, half_life_bars, tradable, reason)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                """,
                pair_key, y, x, ev["alpha"], ev["beta"], ev["spread"], ev["spread_mean"], ev["spread_std"],
                ev["zscore"], ev["correlation"], ev["ar1_tstat"], ev["half_life_bars"], ev["tradable"],
                ev["reason"][:64])
        except Exception as e:
            logger.error("stat_arb_spread_state insert failed: %s", e)

    # ---- exits --------------------------------------------------------------
    async def _close(self, pos: dict, bars: Dict[str, Bars], z: Optional[float], reason: str,
                     feed: PriceFeed) -> None:
        long_bars, short_bars = bars.get(pos["long_symbol"]), bars.get(pos["short_symbol"])
        if long_bars is None or short_bars is None:
            logger.warning("No price for %s: exit (%s) waits for the next bar", pos["pair_key"], reason)
            return
        window = (pos["opened_at"].timestamp(), time.time())
        rates = [await feed.funding_sum(pos[k], *window) for k in ("long_symbol", "short_symbol")]
        known = None not in rates
        pnl = pair_math.simulated_pair_pnl_usd(
            notional_per_leg_usd=pos["notional_per_leg_usd"],
            long_entry=pos["entry_long_price"], long_exit=long_bars.price,
            short_entry=pos["entry_short_price"], short_exit=short_bars.price,
            taker_fee_bps=self._num("taker_fee_bps", 5.5), slippage_bps=self._num("slippage_bps", 3.0),
            long_funding=rates[0] if known else 0.0, short_funding=rates[1] if known else 0.0)
        details = {"funding_usd": pos["notional_per_leg_usd"] * (rates[1] - rates[0]) if known else None}
        if not await self.executor.close_pair(
                trade_id=pos["trade_id"], long_price=long_bars.price, short_price=short_bars.price,
                z_at_exit=z, exit_reason=reason, pnl_usd=pnl, details=details):
            return
        del self.open_pairs[pos["pair_key"]]
        self.stats["exits"] += 1
        if reason == "hard_z_stop":
            self.stats["hard_stops"] += 1
            self.cooldown_until[pos["pair_key"]] = time.time() + self._num("pair_cooldown_hours", 48) * 3600
        else:
            # Never re-enter on the bar that closed the pair.
            self.cooldown_until[pos["pair_key"]] = time.time() + 1
        logger.info("[exit:%s] %s z=%s pnl=$%.2f (paper)%s", reason, pos["pair_key"],
                    None if z is None else round(z, 2), pnl, "" if known else " funding unknown")

    async def _manage_open(self, pos: dict, bars: Dict[str, Bars], feed: PriceFeed) -> None:
        y, x = pos["pair_key"].split("~")
        z = None
        if y in bars and x in bars:
            pos["missing_bars"] = 0
            if pos["fit"]:
                z = pair_math.frozen_z(bars[y].closes[-1], bars[x].closes[-1], **pos["fit"])
        else:
            pos["missing_bars"] += 1
            if pos["missing_bars"] % int(self._num("retest_fail_exits", 6)) == 0:
                logger.error("%s has had no price for %d bars; it stays open until one arrives",
                             pos["pair_key"], pos["missing_bars"])
            return
        age_h = (datetime.now(timezone.utc) - pos["opened_at"]).total_seconds() / 3600
        if age_h >= self._num("max_hold_hours", 96):
            await self._close(pos, bars, z, "time_stop", feed)
            return
        action = pair_math.decide(z, True, pos["position_side"], **self._bands())
        if action == "EXIT_HARD_STOP":
            await self._close(pos, bars, z, "hard_z_stop", feed)
        elif action == "EXIT_MEAN_REVERT":
            await self._close(pos, bars, z, "mean_revert", feed)

    def _bands(self) -> dict:
        return {"entry_z": self._num("entry_z", 2.0), "exit_z": self._num("exit_z", 0.5),
                "stop_z": self._num("stop_z", 4.0)}

    # ---- entries ------------------------------------------------------------
    async def _maybe_enter(self, pair_key: str, y: str, x: str, ev: dict, bars: Dict[str, Bars]) -> None:
        if (pair_key in self.open_pairs or not ev["tradable"]
                or len(self.open_pairs) >= int(self._num("max_concurrent_pairs", 3))
                or time.time() < self.cooldown_until.get(pair_key, 0.0)):
            return
        action = pair_math.decide(ev["zscore"], False, None, **self._bands())
        if action == "ENTER_SHORT_SPREAD":      # y is rich against x
            side, long_symbol, short_symbol = "short_spread", x, y
        elif action == "ENTER_LONG_SPREAD":
            side, long_symbol, short_symbol = "long_spread", y, x
        else:
            return
        notional = self._num("notional_per_leg_usd", 100.0)
        fit = {"alpha": ev["alpha"], "beta": ev["beta"], "std": ev["spread_std"]}
        pos = {"pair_key": pair_key, "long_symbol": long_symbol, "short_symbol": short_symbol,
               "notional_per_leg_usd": notional, "entry_long_price": bars[long_symbol].price,
               "entry_short_price": bars[short_symbol].price, "opened_at": datetime.now(timezone.utc),
               "position_side": side, "fit": fit, "missing_bars": 0}
        pos["trade_id"] = await self.executor.open_pair(
            pair_key=pair_key, long_symbol=long_symbol, short_symbol=short_symbol, beta=ev["beta"],
            z_at_entry=ev["zscore"], long_price=pos["entry_long_price"], short_price=pos["entry_short_price"],
            notional_per_leg_usd=notional, module_dry_run=self.module_dry_run,
            details={"position_side": side, "fit": fit, "half_life_bars": ev["half_life_bars"],
                     "ar1_tstat": ev["ar1_tstat"], "correlation": ev["correlation"]})
        if pos["trade_id"] is None:
            return
        self.open_pairs[pair_key] = pos
        self.stats["entries"] += 1
        logger.info("[enter:%s] %s z=%.2f long=%s short=%s $%.0f/leg (paper)", side, pair_key,
                    ev["zscore"], long_symbol, short_symbol, notional)

    # ---- loop ---------------------------------------------------------------
    async def _cycle(self) -> None:
        from core.dry_run import is_global_kill_switch, is_module_paused
        entries_allowed = not (is_module_paused("stat_arb") or is_global_kill_switch())
        if self._load_config is not None:
            self.config.update(await self._load_config(self.db_pool))
            self.executor.config = self.config
        timeframe = str(self.config.get("timeframe", "1h"))
        if timeframe not in TIMEFRAMES:
            raise ValueError(f"timeframe {timeframe!r} is not one of {', '.join(TIMEFRAMES)}")
        bar = last_closed_bar(timeframe, time.time())
        if bar == self._decided_bar:
            return

        pairs = candidate_pairs(self.config)
        lookback = max(30, min(int(self._num("lookback_bars", 240)), 999))
        symbols = sorted({s for p in pairs for s in p}
                         | {s for key in self.open_pairs for s in key.split("~")})
        feed = PriceFeed(self._num("request_spacing_s", 0.25))
        try:
            fetched = {s: await feed.get_bars(s, timeframe, lookback) for s in symbols}
            # Two legs are only comparable on the same bar.
            bars = {s: b for s, b in fetched.items() if b is not None and b.last_ts == bar}
            missing = sorted(set(symbols) - set(bars))
            if missing:
                logger.warning("No complete %s bars for %s", timeframe, ", ".join(missing))
            if not bars:
                raise RuntimeError("no market data from Bybit or Binance")

            evaluations = {}
            for y, x in pairs:
                if y in bars and x in bars:
                    ev = pair_math.evaluate_pair(
                        bars[y].closes, bars[x].closes,
                        min_correlation=self._num("min_correlation", 0.6),
                        adf_tstat_max=self._num("adf_tstat_max", -2.9),
                        min_half_life_bars=self._num("min_half_life_bars", 4),
                        max_half_life_bars=self._num("max_half_life_bars", 120))
                    evaluations[f"{y}~{x}"] = (y, x, ev)
                    await self._record_spread_state(f"{y}~{x}", y, x, ev)

            # Exits first: they free room for entries.
            for pos in list(self.open_pairs.values()):
                await self._manage_open(pos, bars, feed)
            for pair_key, (y, x, ev) in evaluations.items() if entries_allowed else ():
                await self._maybe_enter(pair_key, y, x, ev, bars)
        finally:
            await feed.close()
        self._decided_bar = bar
        self.stats["bars_decided"] += 1
        self.stats["pairs_scanned"] = len(evaluations)
        self.stats["tradable_pairs"] = sum(ev["tradable"] for _, _, ev in evaluations.values())
        self.stats["open_pairs"] = len(self.open_pairs)
        logger.info("Bar %s: %d pairs evaluated, %d tradable, %d open",
                    time.strftime("%Y-%m-%d %H:%M", time.gmtime(bar)), len(evaluations),
                    self.stats["tradable_pairs"], len(self.open_pairs))

    async def run(self) -> None:
        self.running = True
        reconciled = False
        try:
            while True:
                try:
                    if not reconciled:
                        await self.reconcile_open_positions()
                        reconciled = True
                    await self._cycle()
                    self.stats["cycles"] += 1
                    self.stats["last_cycle_at"] = datetime.now(timezone.utc).isoformat()
                    self.stats["last_error"] = None
                except Exception as e:
                    self.stats["last_error"] = f"{type(e).__name__}: {e}"
                    logger.error("Cycle failed, retrying: %s", self.stats["last_error"])
                await asyncio.sleep(max(5.0, self._num("poll_interval_s", 300)))
        finally:
            self.running = False
