"""Backtester: no look-ahead, full costs, and the same maths as the modules it tests."""
import random

import numpy as np
import pandas as pd
import pytest

from modules.stat_arb.core import pair_math
from modules.trend_desk.core.book import Book, Costs
from modules.trend_desk.core.strategy import Params, target_weights
from research import backtest, metrics, pairs
from research.data import Panel

FREE = Costs(0, 0)


def make_panel(days=130, n=10, seed=0, funding=True):
    rng = np.random.default_rng(seed)
    hours = days * 24
    index = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    steps = rng.normal(0, 0.006, (hours, n)) + 0.004 * rng.normal(0, 1, (hours, 1))
    close = 100 * np.exp(np.cumsum(steps, axis=0))
    open_ = np.vstack([np.full(n, 100.0), close[:-1]])
    rates = np.zeros_like(close)
    if funding:
        rates[index.hour % 8 == 0] = rng.normal(1e-4, 1e-4, (days * 3, n))
    return Panel([f"S{i}USDT" for i in range(n)], index, open_, close, rates)


def test_decision_never_sees_the_present_or_the_future():
    panel = make_panel()
    start = panel.index[100 * 24]
    base = backtest.run_strategy(panel, Params(), start=str(start.date()))
    cut = 115 * 24
    # Rewrite everything from day 115 on: results up to that moment must not move.
    changed = make_panel(seed=99)
    for name in ("open", "close", "funding"):
        a = getattr(panel, name).copy()
        a[cut:] = getattr(changed, name)[cut:]
        setattr(panel, name, a)
    other = backtest.run_strategy(panel, Params(), start=str(start.date()))
    before = base.equity.index < panel.index[cut]
    assert np.allclose(base.equity[before], other.equity[before])
    assert not np.allclose(base.equity[~before], other.equity[~before])


def test_decide_gets_history_that_ends_before_the_bar_it_trades():
    panel, seen = make_panel(days=40), []

    def decide(closes, funding, book):
        seen.append((closes[-1].copy(), funding[-1].copy()))
        return np.zeros(len(panel.symbols))

    backtest.simulate(panel, decide, start="2024-01-31")
    row = 30 * 24
    assert np.array_equal(seen[0][0], panel.close[row - 1])
    assert np.allclose(seen[0][1], panel.funding[row - 24:row].sum(0))


def test_known_position_earns_price_minus_funding_minus_costs():
    panel = make_panel(days=40, n=1)
    result = backtest.simulate(panel, lambda c, f, b: np.array([1.0]) if not b.units.any() else b.weights(),
                               costs=Costs(5, 2), start="2024-02-05", equity=1000.0)
    a = 35 * 24
    units = 1000.0 / panel.open[a, 0]
    expected = (1000.0 - 1000.0 * 7e-4 + units * (panel.open[-1, 0] - panel.open[a, 0])
                - units * (panel.open[a + 1:, 0] * panel.funding[a + 1:, 0]).sum())
    assert result.equity.iloc[-1] == pytest.approx(expected)
    assert result.fills == 1


def test_funding_on_the_trade_hour_is_charged_to_the_old_position_only():
    panel = make_panel(days=40, n=1)
    panel.funding[:] = 0
    panel.funding[35 * 24] = 0.01
    held = backtest.simulate(panel, lambda c, f, b: np.array([1.0]), costs=FREE, band=10, start="2024-02-05")
    assert held.funding.sum() == 0          # opened at that very hour, so it owes nothing


def test_band_never_blocks_an_exit():
    book = Book(2, 1000.0)
    book.mark(np.array([10.0, 10.0]))
    book.rebalance(np.array([0.5, 0.01]), FREE)
    assert not book.rebalance(np.array([0.501, 0.011]), FREE, band=0.5)
    fills = book.rebalance(np.array([0.5, 0.0]), FREE, band=0.5)
    assert [f.index for f in fills] == [1] and book.units[1] == 0


def test_rank_sleeves_are_neutral_and_carry_buys_the_lowest_funding():
    panel = make_panel()
    _, closes, funding = backtest.daily_history(panel)
    funding[-7:] = np.linspace(-0.002, 0.002, len(panel.symbols))
    w = target_weights(closes, funding, Params(sleeves=("carry",), max_symbol_weight=10, max_gross=10))
    assert w.sum() == pytest.approx(0, abs=1e-9)
    assert w[0] > 0 > w[-1]
    recent = closes[-61:][1:] / closes[-61:][:-1] - 1
    assert np.std(recent @ w, ddof=1) * 365 ** 0.5 == pytest.approx(0.15)


def test_limits_and_missing_data():
    panel = make_panel()
    _, closes, funding = backtest.daily_history(panel)
    w = target_weights(closes, funding, Params(target_vol=5.0, max_gross=1.0, max_symbol_weight=0.2))
    assert np.abs(w).max() <= 0.2 + 1e-12 and np.abs(w).sum() <= 1.0 + 1e-12
    closes[-3, 0] = np.nan
    assert target_weights(closes, funding)[0] == 0
    assert not target_weights(closes[:, :5], funding[:, :5]).any()      # below min_universe
    assert not target_weights(closes[-50:], funding[-50:]).any()        # not enough history


def test_vectorised_pair_statistics_equal_the_module():
    panel = make_panel(days=40, n=2, seed=3)
    y, x = panel.close[:, 0], panel.close[:, 1]
    fast = pairs.rolling_eval(y, x, 240, chunk=100)
    assert np.isnan(fast["z"][:239]).all()
    for t in random.Random(0).sample(range(239, len(y)), 25):
        ev = pair_math.evaluate_pair(list(y[t - 239:t + 1]), list(x[t - 239:t + 1]), min_correlation=-1,
                                     adf_tstat_max=99, min_half_life_bars=0, max_half_life_bars=1e9)
        for ours, theirs in (("corr", "correlation"), ("beta", "beta"), ("alpha", "alpha"), ("z", "zscore"),
                             ("std", "spread_std"), ("tstat", "ar1_tstat")):
            if ev[theirs] is not None:
                assert fast[ours][t] == pytest.approx(ev[theirs], rel=1e-6, abs=1e-9)


def test_deflated_sharpe_punishes_more_trials():
    r = np.random.default_rng(1).normal(0.001, 0.01, 1000)
    assert metrics.probabilistic_sharpe(r) > metrics.deflated_sharpe(r, 0.5, 5) > metrics.deflated_sharpe(r, 0.5, 200)
    assert metrics.expected_max_sharpe(1.0, 10) == pytest.approx(1.5746, abs=1e-3)
    assert metrics.max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
