"""capital_guard rules, edge statistics, live gate decisions and stop flags."""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from core import dry_run, live_gate
from modules.capital_guard.core import evidence
from modules.capital_guard.core.breaker import Anchors, Limits, measure, trips
from modules.capital_guard.core.guard_engine import DEFAULTS, parse_config
from modules.capital_guard.core.sources import LiveBook, Trade

NOW = datetime(2026, 7, 10, 12, 0, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dry_run, "_REPO_LOGS", tmp_path / "repo_logs")
    dry_run.set_global_kill_switch(False)
    live_gate._cache = None
    yield
    dry_run.set_global_kill_switch(False)
    live_gate._cache = None


def book(*pnls, open_loss=0.0, step=HOUR, start=NOW - 10 * HOUR, **kw):
    return LiveBook([Trade("dex", p, start + i * step, **kw) for i, p in enumerate(pnls)],
                    open_loss=open_loss)


# ---- breaker -------------------------------------------------------------

def test_open_and_realised_losses_add_up():
    r = measure(book(-5, 2, -4, open_loss=6), Anchors(day="2026-07-10"), NOW)
    assert (r.daily_loss_usd, r.drawdown_7d_usd, r.consecutive_losses) == (13, 13, 1)


def test_closing_an_old_loser_is_not_a_new_loss_today():
    anchors = Anchors(day="2026-07-10", day_open_loss=8)
    assert measure(book(open_loss=8), anchors, NOW).daily_loss_usd == 0
    assert measure(book(-8), anchors, NOW).daily_loss_usd == 0
    assert measure(book(-10), anchors, NOW).daily_loss_usd == 2


def test_drawdown_counts_from_the_weekly_peak_and_forgets_older_trades():
    week = book(-50, 30, -10, -10, start=NOW - timedelta(days=8), step=timedelta(days=2))
    r = measure(week, Anchors(), NOW)
    assert r.drawdown_7d_usd == 20 and r.daily_loss_usd == 0


def test_failed_attempts_cost_money_but_are_not_a_losing_streak():
    r = measure(book(*[-0.5] * 9, result=False), Anchors(), NOW)
    assert r.daily_loss_usd == 4.5 and r.consecutive_losses == 0


def test_streak_restarts_after_a_freeze_and_a_clear_resets_everything():
    losing = book(*[-1] * 9, open_loss=3)
    assert measure(losing, Anchors(), NOW).consecutive_losses == 9
    assert measure(losing, Anchors(streak_from=NOW), NOW).consecutive_losses == 0
    anchors = Anchors()
    anchors.clear(NOW, 3)
    r = measure(losing, anchors, NOW)
    assert (r.daily_loss_usd, r.drawdown_7d_usd, r.consecutive_losses) == (0, 0, 0)
    losing.open_loss = 5
    assert measure(losing, anchors, NOW).daily_loss_usd == 2


def test_the_tighter_limit_wins_and_zero_switches_off():
    cfg = {**DEFAULTS, "daily_loss_limit_usd": 12}
    limits = Limits.from_config(cfg)
    assert limits == Limits(12, 40, 8)
    assert Limits.from_config({**DEFAULTS, "daily_loss_limit_pct": 0, "drawdown_7d_limit_pct": 0,
                               "max_consecutive_losses": 0}) == Limits(None, None, None)
    hit = trips(measure(book(-12), Anchors(day="2026-07-10"), NOW), limits)
    assert len(hit) == 1 and "daily loss" in hit[0]


def test_anchors_survive_a_restart():
    a = Anchors("2026-07-10", 3.5, NOW, 2.0, None)
    assert Anchors.from_json(json.loads(json.dumps(a.to_json()))) == a


def test_nonsense_settings_keep_the_defaults():
    cfg = parse_config({"daily_loss_limit_pct": "nan", "max_consecutive_losses": "-3",
                        "tick_interval_seconds": "0", "capital_base_usd": "1000",
                        "breaker_enabled": "maybe"})
    assert cfg["daily_loss_limit_pct"] == 5 and cfg["max_consecutive_losses"] == 8
    assert cfg["tick_interval_seconds"] == 30 and cfg["capital_base_usd"] == 1000
    assert cfg["breaker_enabled"] is True


# ---- evidence ------------------------------------------------------------

def series(mean, n, sd=1.0, live=False, days=60, seed=1):
    pnl = np.random.default_rng(seed).normal(mean, sd, n)
    return [Trade("dex", float(p), NOW - timedelta(days=days) * (1 - i / n), live)
            for i, p in enumerate(pnl)]


def test_verdicts():
    assert evidence.assess(series(0.6, 200), DEFAULTS).verdict == "PROVEN"
    assert evidence.assess(series(-0.6, 200), DEFAULTS).verdict == "NEGATIVE"
    assert evidence.assess(series(0.02, 200), DEFAULTS).verdict == "INCONCLUSIVE"
    assert evidence.assess([], DEFAULTS).verdict == "INCONCLUSIVE"


def test_short_or_too_perfect_records_prove_nothing():
    assert evidence.assess(series(2, 49), DEFAULTS).verdict == "INCONCLUSIVE"
    assert evidence.assess(series(2, 200, days=3), DEFAULTS).verdict == "INCONCLUSIVE"
    perfect = [Trade("arbitrage", 1 + i % 3, NOW - timedelta(days=60 - i / 4)) for i in range(200)]
    ev = evidence.assess(perfect, DEFAULTS)
    assert ev.verdict == "INCONCLUSIVE" and "accounting" in ev.reasons[0]


def test_real_losses_outweigh_paper_gains():
    mixed = series(1.0, 300) + series(-0.8, 40, live=True, days=10)
    ev = evidence.assess(mixed, DEFAULTS)
    assert ev.verdict == "NEGATIVE" and ev.basis == "live" and ev.n == 40


def test_clustered_trades_widen_the_interval():
    independent = np.random.default_rng(3).normal(0.2, 1, 600)
    clustered = np.repeat(independent[:75], 8)
    narrow = evidence.block_bootstrap_ci(independent, 2000)
    wide = evidence.block_bootstrap_ci(clustered, 2000)
    assert wide[1] - wide[0] > 1.8 * (narrow[1] - narrow[0])


def test_probabilistic_sharpe_matches_the_normal_case():
    pnl = np.array([1.0, -1.0] * 50) + 0.1
    # Sharpe 0.0995, no skew, kurtosis 1: z = SR * sqrt(99).
    assert evidence.probabilistic_sharpe(pnl) == pytest.approx(0.8389, abs=1e-3)
    assert evidence.probabilistic_sharpe(np.ones(20)) is None


# ---- live gate -----------------------------------------------------------

def snap(verdict=None, age=HOUR, guard_age=timedelta(minutes=1), **config):
    verdicts = {"dex": (verdict, NOW - age)} if verdict else {}
    return live_gate.Snapshot(config, verdicts, NOW - guard_age if guard_age is not None else None)


@pytest.mark.parametrize("snapshot, allowed", [
    (snap("PROVEN"), True),
    (snap("INCONCLUSIVE"), False),
    (snap(), False),
    (snap("NEGATIVE", allow_unproven_dex="true"), False),
    (snap("INCONCLUSIVE", allow_unproven_dex="true"), True),
    (snap(allow_unproven_dex="true"), True),
    (snap("INCONCLUSIVE", allow_unproven_dex="yep"), False),
    (snap("PROVEN", age=timedelta(days=3)), False),
    (snap("PROVEN", guard_age=timedelta(minutes=16)), False),
    (snap("PROVEN", guard_age=None), False),
    (snap("NEGATIVE", require_edge_evidence="false"), True),
    (snap("NEGATIVE", require_edge_evidence="flase"), False),
    (snap("PROVEN", guard_age=timedelta(minutes=16), max_guard_age_minutes="nan"), False),
])
def test_live_gate_rules(snapshot, allowed):
    assert live_gate.decide("dex", snapshot, NOW)[0] is allowed


async def test_paper_is_never_blocked_and_a_freeze_blocks_live(monkeypatch):
    async def proven():
        now = datetime.now(timezone.utc)
        return live_gate.Snapshot({}, {"dex": ("PROVEN", now)}, now)
    monkeypatch.setattr(live_gate, "_read_snapshot", proven)
    assert (await live_gate.entries_allowed("dex", live=True))[0]
    live_gate.write_freeze({"reason": "daily loss"})
    assert (await live_gate.entries_allowed("dex", live=False))[0]
    ok, reason = await live_gate.entries_allowed("dex", live=True)
    assert not ok and "daily loss" in reason
    live_gate.clear_freeze()
    assert (await live_gate.entries_allowed("dex", live=True))[0]


async def test_live_gate_fails_closed(monkeypatch, tmp_path):
    async def down():
        raise OSError("db")
    monkeypatch.setattr(live_gate, "_read_snapshot", down)
    assert not (await live_gate.entries_allowed("dex", live=True))[0]
    assert not live_gate.decide("", snap("PROVEN", allow_unproven_="false"), NOW)[0]
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / ".entries_frozen").touch()  # the operator's own freeze
    assert live_gate.read_freeze() == {"reason": "set by hand"}


def test_module_name_comes_from_the_running_script(monkeypatch):
    monkeypatch.setattr("sys.argv", ["modules/dex_trading/main_dex.py"])
    assert live_gate.module_key("unknown") == "dex"
    assert live_gate.module_key("ai_analysis") == "ai"


# ---- kill switch and pause flags -------------------------------------------

async def test_killswitch_present_at_start_blocks_the_first_order(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / ".killswitch").write_text("{}")
    # Without a poller, and with one before its first poll.
    assert dry_run.should_skip_live(False, module="dex")
    dry_run.set_global_kill_switch(False)
    dry_run.start_killswitch_poller(interval=60)
    assert dry_run._GLOBAL_KILL_SWITCH is True
    dry_run.stop_killswitch_poller()
    await asyncio.sleep(0)


def test_stop_flags_in_the_repo_count_from_any_directory(tmp_path):
    assert not dry_run.should_skip_live(False, module="dex")
    (tmp_path / "repo_logs").mkdir()
    pause = tmp_path / "repo_logs" / ".pause_dex"
    pause.touch()
    assert dry_run.should_skip_live(False, module="dex")
    assert not dry_run.should_skip_live(False, module="ai")
    assert dry_run.set_module_pause("dex", False) and not pause.exists()
    (tmp_path / "repo_logs" / ".killswitch").touch()
    assert dry_run.should_skip_live(False, module="ai")


def test_an_unreadable_flag_counts_as_set(monkeypatch):
    def broken(_self):
        raise PermissionError
    monkeypatch.setattr("pathlib.Path.exists", broken)
    assert dry_run.is_module_paused("dex")


def test_pause_key_cannot_escape_the_flag_directory(tmp_path):
    assert dry_run.set_module_pause("../../x", True) is False
    assert dry_run.set_module_pause("copy_trading", True) is True
