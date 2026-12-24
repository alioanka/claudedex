"""Backtest of modules/stat_arb on hourly bars.

Entry and exit choices come from pair_math, the code the module runs. Only the
window statistics are recomputed in numpy, because the pure-Python version
needs hours for 45 pairs x 43,000 bars; tests/unit/test_g_quant_research.py
checks both give the same numbers.
"""
import itertools
from typing import Dict, List

import numpy as np
import pandas as pd

from modules.stat_arb.core import pair_math
from modules.trend_desk.core.book import Costs
from research.data import Panel

UNIVERSE = "ADA AVAX BNB BTC DOGE DOT ETH LINK SOL XRP".split()


def rolling_eval(y: np.ndarray, x: np.ndarray, window: int = 240, chunk: int = 4000) -> Dict[str, np.ndarray]:
    """evaluate_pair() statistics for every bar; row t uses closes t-window+1..t."""
    n = len(y)
    keys = ("corr", "alpha", "beta", "std", "z", "tstat", "b")
    out = {k: np.full(n, np.nan) for k in keys}
    view = np.lib.stride_tricks.sliding_window_view
    ly, lx = view(np.log(y), window), view(np.log(x), window)
    for a in range(0, len(ly), chunk):
        Y, X = ly[a:a + chunk], lx[a:a + chunk]
        rows = slice(a + window - 1, a + window - 1 + len(Y))
        with np.errstate(divide="ignore", invalid="ignore"):
            ry, rx = np.diff(Y, axis=1), np.diff(X, axis=1)
            ry, rx = ry - ry.mean(1, keepdims=True), rx - rx.mean(1, keepdims=True)
            out["corr"][rows] = (ry * rx).sum(1) / np.sqrt((ry ** 2).sum(1) * (rx ** 2).sum(1))
            mx, my = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
            beta = ((X - mx) * (Y - my)).sum(1) / ((X - mx) ** 2).sum(1)
            alpha = my[:, 0] - beta * mx[:, 0]
            s = Y - beta[:, None] * X - alpha[:, None]
            std = np.sqrt((s ** 2).sum(1) / (window - 1))
            lag, d = s[:, :-1], np.diff(s, axis=1)
            ml, md = lag.mean(1, keepdims=True), d.mean(1, keepdims=True)
            sxx = ((lag - ml) ** 2).sum(1)
            b = ((lag - ml) * (d - md)).sum(1) / sxx
            resid = d - md - b[:, None] * (lag - ml)
            se = np.sqrt((resid ** 2).sum(1) / (window - 3) / sxx)
            for k, v in (("alpha", alpha), ("beta", beta), ("std", std), ("z", s[:, -1] / std),
                         ("tstat", b / se), ("b", b)):
                out[k][rows] = v
    return out


def simulate(panel: Panel, *, frozen_fit: bool, costs: Costs = Costs(), notional: float = 100.0,
             entry_z: float = 2.0, exit_z: float = 0.5, stop_z: float = 4.0, max_pairs: int = 3,
             max_hold_h: int = 96, cooldown_h: int = 48, min_corr: float = 0.6, t_max: float = -2.9,
             hl_band=(4.0, 120.0), window: int = 240, symbols: List[str] = None) -> pd.DataFrame:
    """One row per closed pair. Signals on bar t's close, fills at bar t+1's open.

    frozen_fit=False is the module as shipped before this review: the spread is
    refitted every bar and a pair is closed as soon as its correlation gate fails.
    frozen_fit=True keeps the hedge fit from entry and uses the gates for entry only.
    """
    names = [s + "USDT" for s in sorted(symbols or UNIVERSE)]
    col = {s: panel.symbols.index(s) for s in names}
    pairs = list(itertools.combinations(names, 2))
    ev = {p: rolling_eval(panel.close[:, col[p[0]]], panel.close[:, col[p[1]]], window) for p in pairs}
    fund = np.vstack([np.zeros(panel.funding.shape[1]), np.cumsum(panel.funding, axis=0)])
    opened: Dict[tuple, dict] = {}
    cooldown: Dict[tuple, int] = {}
    trades = []
    z_all = np.stack([ev[p]["z"] for p in pairs])
    corr = np.stack([ev[p]["corr"] for p in pairs])
    beta = np.stack([ev[p]["beta"] for p in pairs])
    b, tstat = np.stack([ev[p]["b"] for p in pairs]), np.stack([ev[p]["tstat"] for p in pairs])
    with np.errstate(divide="ignore", invalid="ignore"):
        half = np.where((b > -1) & (b < 0), -np.log(2) / np.log1p(b), np.nan)
    evaluable = (corr >= min_corr) & (beta > 0) & np.isfinite(z_all)
    tradable = evaluable & (tstat <= t_max) & (half >= hl_band[0]) & (half <= hl_band[1])
    want = tradable & (np.abs(z_all) >= entry_z) & (np.abs(z_all) < stop_z)

    def close(k, t, reason):
        pos = opened.pop(k)
        a, c, d = pos["t"] + 1, t + 1, 1 if pos["side"] == "long_spread" else -1
        yi, xi = col[k[0]], col[k[1]]
        gross = d * notional * (panel.open[c, yi] / panel.open[a, yi] - panel.open[c, xi] / panel.open[a, xi])
        funding = -d * notional * ((fund[c + 1, yi] - fund[a + 1, yi]) - (fund[c + 1, xi] - fund[a + 1, xi]))
        cost = 4 * notional * (costs.taker_fee_bps + costs.slippage_bps) / 1e4
        trades.append((panel.index[a], panel.index[c], "~".join(k), pos["side"], reason, c - a,
                       gross, funding, -cost, gross + funding - cost))

    for t in range(window - 1, len(panel.index) - 1):
        for k in list(opened):
            i, pos = pairs.index(k), opened[k]
            if frozen_fit:
                z = pair_math.frozen_z(panel.close[t, col[k[0]]], panel.close[t, col[k[1]]],
                                       pos["alpha"], pos["beta"], pos["std"])
            elif not evaluable[i, t]:
                close(k, t, "pair_retest_fail")     # six 5-minute polls inside one bar
                continue
            else:
                z = z_all[i, t]
            if t - pos["t"] >= max_hold_h:
                close(k, t, "time_stop")
                if frozen_fit:
                    cooldown[k] = t + 1
                continue
            action = pair_math.decide(z, True, pos["side"], entry_z=entry_z, exit_z=exit_z, stop_z=stop_z)
            if action == "EXIT_HARD_STOP":
                cooldown[k] = t + cooldown_h
                close(k, t, "hard_z_stop")
            elif action == "EXIT_MEAN_REVERT":
                close(k, t, "mean_revert")
        for i in np.flatnonzero(want[:, t]):
            k = pairs[i]
            if k in opened or len(opened) >= max_pairs or t < cooldown.get(k, 0):
                continue
            action = pair_math.decide(float(z_all[i, t]), False, None, entry_z=entry_z, exit_z=exit_z, stop_z=stop_z)
            side = "short_spread" if action == "ENTER_SHORT_SPREAD" else "long_spread"
            opened[k] = dict(t=t, side=side, **{n: float(ev[k][n][t]) for n in ("alpha", "beta", "std")})
    return pd.DataFrame(trades, columns=["opened", "closed", "pair", "side", "reason", "hours",
                                         "gross", "funding", "cost", "net"])


def daily_returns(trades: pd.DataFrame, index: pd.DatetimeIndex, capital: float) -> pd.Series:
    """Realised daily PnL on fixed capital, booked at the close."""
    pnl = trades.groupby(trades.closed.dt.floor("D")).net.sum()
    days = pd.date_range(index[0].floor("D"), index[-1].floor("D"), freq="D")
    return pnl.reindex(days).fillna(0.0) / capital
