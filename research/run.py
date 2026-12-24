"""Run every experiment in RESULTS.md and print its tables as markdown.

    python -m research.run --dir research/data [--no-spot]

The candidate list was written down before the first run and is the whole list,
as was the rule "take the best in-sample Sharpe". That rule picked a strategy
that then failed out of sample; SHIPPED was chosen after seeing both columns.
RESULTS.md says so and why.
"""
import argparse
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from modules.trend_desk.core.book import Costs
from modules.trend_desk.core.strategy import Params
from research import backtest, metrics, pairs
from research.data import Panel, load_panel

START, SPLIT, OOS = "2022-04-01", "2024-12-31", "2025-01-01"
CANDIDATES: Dict[str, Params] = {
    "trend long/short": Params(sleeves=("trend",)),
    "trend long only": Params(sleeves=("trend",), long_only=True),
    "cross-sectional momentum": Params(sleeves=("xsmom",)),
    "funding carry, perps": Params(sleeves=("carry",)),
    "blend of the three": Params(),
}
SHIPPED = "blend of the three"
# Variants another part of this review ran on the same files (futures module work).
OTHER_TRIALS = 110


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def usd(x: float) -> str:
    return f"{'-' if round(x) < 0 else ''}${abs(round(x))}"


def table(header: List[str], rows: List[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in lines) + "\n"


def stats(r: pd.Series, dd: float = None) -> list:
    m = metrics.summary(r.to_numpy())
    return [f"{m['sharpe']:.2f}", pct(m["cagr"]), pct(m["vol"]), pct(m["maxdd"] if dd is None else dd)]


def stat_arb(panel: Panel) -> Dict[str, pd.Series]:
    rows, by_reason, series = [], [], {}
    capital = 600.0             # three pairs of two $100 legs, no leverage
    for name, kw in (("as shipped", dict(frozen_fit=False)), ("repaired exits", dict(frozen_fit=True))):
        trades = pairs.simulate(panel, **kw)
        ret = pairs.daily_returns(trades, panel.index, capital)[START:]
        series["stat_arb " + name] = ret
        for label, a, b in (("in", START, SPLIT), ("out", OOS, None)):
            t = trades[(trades.closed >= a) & (trades.closed <= (b or "2100") + (" 23:59" if b else ""))]
            legs = 200.0
            rows.append([name, label, len(t), pct((t.net > 0).mean()),
                         *(f"{t[c].mean() / legs * 1e4:.1f}" for c in ("gross", "funding", "cost", "net")),
                         usd(t.net.sum()), f"{metrics.sharpe(ret[a:b]):.2f}",
                         pct(metrics.max_drawdown(ret[a:b]))])
            for reason, g in t.groupby("reason"):
                by_reason.append([name, label, reason, len(g), f"{g.hours.mean():.0f}",
                                  usd(g.gross.sum()), usd(g.net.sum())])
    print("### stat_arb\n\nPer-trade columns are basis points of the pair's $200 notional.\n")
    print(table(["version", "sample", "trades", "win rate", "gross", "funding", "cost", "net",
                 "net PnL", "Sharpe", "max DD"], rows))
    print(table(["version", "sample", "exit", "trades", "avg hours", "gross PnL", "net PnL"], by_reason))
    return series


def portfolios(panel: Panel, spot: bool) -> Dict[str, backtest.Result]:
    results = {n: backtest.run_strategy(panel, p, start=START) for n, p in CANDIDATES.items()}
    if spot:
        results["cash and carry, spot vs perp"] = backtest.run_cash_carry(panel, start=START)
    rows, years = [], []
    for name, r in results.items():
        cells = [name]
        for a, b in ((START, SPLIT), (OOS, None)):
            part = r.period(a, b)
            cells += stats(part.returns, part.max_drawdown)
        rows.append(cells + [f"{r.turnover:.0f}x", pct(r.fees.mean() * 365), pct(r.funding.mean() * 365),
                             f"{r.gross:.2f}"])
        years.append([name] + [f"{pct((1 + g).prod() - 1)} ({metrics.sharpe(g):.2f})"
                               for _, g in r.returns.groupby(r.returns.index.year)])
    print("### Portfolio candidates, net of all costs\n")
    print(table(["candidate", "IS Sharpe", "IS CAGR", "IS vol", "IS max DD", "OOS Sharpe", "OOS CAGR", "OOS vol",
                 "OOS max DD", "turnover/yr", "costs/yr", "funding/yr", "avg gross"], rows))
    print("### Return by calendar year (Sharpe)\n")
    print(table(["candidate", *(str(y) for y in sorted(set(r.returns.index.year)))], years))
    return results


def deflate(series: Dict[str, pd.Series]) -> None:
    full = {n: metrics.sharpe(r.to_numpy()) for n, r in series.items()}
    few, many = len(full), len(full) + OTHER_TRIALS
    days = len(next(iter(series.values())))
    observed = float(np.std(list(full.values()), ddof=1))
    noise = (365 / days) ** 0.5     # sampling error of a Sharpe ratio when skill is zero
    settings = [(d, n) for d in (noise, observed) for n in (few, many)]
    rows = []
    for name, r in series.items():
        x = r.to_numpy()
        rows.append([name, f"{full[name]:.2f}", f"{metrics.probabilistic_sharpe(x):.3f}",
                     *(f"{metrics.deflated_sharpe(x, d, n):.3f}" for d, n in settings),
                     f"{metrics.probabilistic_sharpe(r[OOS:].to_numpy()):.3f}"])
    rows.append(["*Sharpe that luck alone would reach*", "", "0.00",
                 *(f"{metrics.expected_max_sharpe(d, n):.2f}" for d, n in settings), "0.00"])
    print(f"### Deflated Sharpe\n\nTrials here: {few}. Trials including the futures work on the same files: {many}.\n"
          f"Dispersion across trials: pure sampling noise {noise:.2f}, observed {observed:.2f} "
          "(inflated by the two pairs-trading losers).\n")
    print(table(["strategy", "Sharpe, full period", "P(SR>0)", f"DSR noise, N={few}", f"DSR noise, N={many}",
                 f"DSR observed, N={few}", f"DSR observed, N={many}", "P(SR>0), out of sample"], rows))


def robustness(panel: Panel, name: str) -> None:
    """Stress the selected candidate. None of this feeds back into its parameters."""
    base = CANDIDATES[name]
    n, rng = len(panel.symbols), np.random.default_rng(0)
    cases = [("base", panel, base, {}),
             ("double costs (14 bps)", panel, base, dict(costs=Costs(10, 4))),
             ("slippage 10 bps", panel, base, dict(costs=Costs(5, 10))),
             ("fills one hour late", panel, base, dict(delay=1)),
             ("fills twelve hours late", panel, base, dict(delay=12)),
             ("no rebalance band", panel, base, dict(band=0.0)),
             ("without the most helpful symbol", None, base, {}),
             ("target vol 10%", panel, replace(base, target_vol=0.10), {}),
             ("target vol 25%", panel, replace(base, target_vol=0.25, max_gross=3.0), {})]
    rows = []
    for label, p, params, kw in cases:
        if p is None:
            alone = []
            for i in range(n):
                keep = [j for j in range(n) if j != i]
                alone.append(backtest.run_strategy(panel.slice(keep), params, start=START))
            r = min(alone, key=lambda q: metrics.sharpe(q.returns[OOS:].to_numpy()))
        else:
            r = backtest.run_strategy(p, params, start=START, **kw)
        cells = [label]
        for a, b in ((START, SPLIT), (OOS, None)):
            part = r.period(a, b)
            cells += [f"{metrics.sharpe(part.returns.to_numpy()):.2f}", pct(part.max_drawdown)]
        rows.append(cells)
    print(f"### Stress tests of `{name}`\n")
    print(table(["case", "IS Sharpe", "IS max DD", "OOS Sharpe", "OOS max DD"], rows))
    halves = [backtest.run_strategy(panel.slice(sorted(rng.permutation(n)[:n // 2])), base, start=START).returns
              for _ in range(12)]
    a = [metrics.sharpe(h[:SPLIT].to_numpy()) for h in halves]
    b = [metrics.sharpe(h[OOS:].to_numpy()) for h in halves]
    print(f"Twelve random halves of the universe: in-sample Sharpe median {np.median(a):.2f} "
          f"({min(a):.2f} to {max(a):.2f}), out-of-sample median {np.median(b):.2f} "
          f"({min(b):.2f} to {max(b):.2f}).\n")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--dir", type=Path, default=Path("research/data"))
    a.add_argument("--no-spot", action="store_true")
    o = a.parse_args()
    panel = load_panel(o.dir, spot=not o.no_spot)
    print(f"Data: {len(panel.symbols)} symbols, {panel.index[0]:%Y-%m-%d} to {panel.index[-1]:%Y-%m-%d}\n")
    series = stat_arb(panel)
    results = portfolios(panel, not o.no_spot)
    series.update({n: r.returns for n, r in results.items()})
    deflate(series)
    best = max(CANDIDATES, key=lambda n: metrics.sharpe(results[n].returns[:SPLIT].to_numpy()))
    print(f"The rule (best in-sample Sharpe) selects `{best}`: out-of-sample Sharpe "
          f"{metrics.sharpe(results[best].returns[OOS:].to_numpy()):.2f}.\n")
    robustness(panel, SHIPPED)
    shipped, btc = results[SHIPPED].returns, pd.Series(
        panel.close[:, panel.symbols.index("BTCUSDT")], panel.index).resample("1D").last().pct_change()
    print(f"Daily correlation of `{SHIPPED}` with BTC: {shipped.corr(btc):.2f}. "
          f"Worst day {pct(shipped.min())}, best day {pct(shipped.max())}, "
          f"positive months {pct((shipped.resample('MS').apply(lambda g: (1 + g).prod() - 1) > 0).mean())}.")


if __name__ == "__main__":
    main()
