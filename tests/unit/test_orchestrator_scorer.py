"""When may a module be recommended for real money? One test per gate."""
import pytest

from modules.orchestrator_ai.core.performance_scorer import (
    ModuleScoreInputs,
    score_module,
    t_statistic,
)

STEADY_DAYS = [3.0, 4.0, 2.0, 5.0] * 4
GOOD = dict(module="sniper", closed_trades=200, winning_trades=120, total_pnl_usd=50.0,
            live_trades=0, daily_paper_pnls=STEADY_DAYS)


def score(**overrides):
    return score_module(ModuleScoreInputs(**{**GOOD, **overrides}))


def test_all_gates_passed_recommends_live():
    result = score()
    assert result.recommended == "to_live"
    assert result.confidence == 1.0
    assert "Paper" in result.reason


@pytest.mark.parametrize("short_of", [
    dict(closed_trades=99, winning_trades=80),
    dict(winning_trades=108),                       # 54%
    dict(total_pnl_usd=9.0),
    dict(daily_paper_pnls=STEADY_DAYS[:13]),
    dict(daily_paper_pnls=[60.0] + [-1.0, 1.0] * 8),  # one lucky day
    dict(closed_trades=0, winning_trades=0, total_pnl_usd=0.0, daily_paper_pnls=[]),
])
def test_any_missing_evidence_holds(short_of):
    assert score(**short_of).recommended == "hold"


def test_small_loss_holds_large_loss_disables():
    assert score(total_pnl_usd=-30.0).recommended == "hold"
    assert score(total_pnl_usd=-75.0).recommended == "disable"


def test_live_module_is_judged_by_its_live_result():
    assert score(live_trades=20, live_pnl_usd=-5.0).recommended == "to_dry"
    assert score(live_trades=20, live_pnl_usd=5.0).recommended == "hold"


def test_confidence_grows_with_trades():
    few, many = score(closed_trades=20, winning_trades=12), score(closed_trades=80, winning_trades=50)
    assert few.confidence < many.confidence < 1.0


def test_t_statistic():
    assert t_statistic([1.0, 2.0]) is None
    assert t_statistic([1.0, 1.0, 1.0]) is None
    assert t_statistic([1.0, 2.0, 3.0]) == pytest.approx(3.4641, abs=1e-3)
