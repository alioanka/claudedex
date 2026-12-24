"""Advisor: signals, simulated-position accounting, notifications, config, KAP."""
import asyncio
import json
import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from modules.advisor.config.advisor_config import AdvisorConfigManager
from modules.advisor.core.advice_engine import AdviceEngine, json_safe
from modules.advisor.core.advisor_ml import AdvisorMLModel
from modules.advisor.core.analyzers.technicals import compute_technicals, sma_vote
from modules.advisor.core.analyzers.universes import expand_bist_universe
from modules.advisor.core.base_analyzer import BaseAnalyzer
from modules.advisor.core.data import fonoloji_client
from modules.advisor.core.discovery.bist_discovery import _is_public_https
from modules.advisor.core.kap import classifier_worker, kap_listener
from modules.advisor.core.kap.forward_return_accumulator import forward_returns
from modules.advisor.core.models import (
    AdviceResult, DataSourceStatus, Direction, Horizon, Market,
)
from modules.advisor.core.portfolio_engine import AdvisorPortfolioEngine
from modules.advisor.core.risk_engine import AdvisorRiskEngine
from modules.advisor.core.signal_engine import compute_composite_signal
from modules.advisor.core.telegram_notifier import _MAX_MESSAGE_LEN, AdvisorTelegramBot


def advice(symbol="BTC/USDT", market=Market.CRYPTO, direction=Direction.LONG,
           horizon=Horizon.SHORT, price=100.0, **kw):
    defaults = dict(
        market=market, symbol=symbol, horizon=horizon, direction=direction,
        entry_low=price, entry_high=price, target_price=None, stop_price=None,
        confidence=0.8, data_source_status=DataSourceStatus.AVAILABLE, sim_enabled=True)
    return AdviceResult(**{**defaults, **kw})


def prices(value):
    async def fetch(symbol, market):
        return value
    return fetch


def rate(*values):
    queue = list(values)

    async def usdtry():
        return queue.pop(0) if len(queue) > 1 else queue[0]
    return usdtry


# --- simulated positions ---------------------------------------------------

def only_sim(engine):
    return next(iter(engine._memory.values()))


async def test_same_idea_is_opened_once():
    engine = AdvisorPortfolioEngine()
    assert await engine.open_sim_position(advice()) is not None
    assert await engine.open_sim_position(advice()) is None
    assert await engine.open_sim_position(advice(horizon=Horizon.MID)) is not None


async def test_neutral_and_fund_shorts_are_not_positions():
    engine = AdvisorPortfolioEngine(usdtry=rate(40.0))
    assert await engine.open_sim_position(advice(direction=Direction.NEUTRAL)) is None
    assert await engine.open_sim_position(
        advice("ABC", Market.MIDAS_FUNDS, Direction.SHORT)) is None


async def test_round_trip_cost_is_charged():
    engine = AdvisorPortfolioEngine()
    await engine.open_sim_position(advice(target_price=110.0))
    await engine.update_open_sims(prices(111.0))
    sim = only_sim(engine)
    assert sim.exit_price == 110.0
    assert sim.pnl_pct == pytest.approx(9.8)


async def test_lira_gain_is_converted_to_dollars():
    engine = AdvisorPortfolioEngine(usdtry=rate(40.0, 44.0))
    await engine.open_sim_position(advice("THYAO.IS", Market.BIST, target_price=110.0))
    await engine.update_open_sims(prices(110.0))
    assert only_sim(engine).pnl_pct == pytest.approx(-0.4)  # +10% TRY, lira -10%


async def test_no_lira_position_without_a_rate():
    engine = AdvisorPortfolioEngine(usdtry=rate(None))
    assert await engine.open_sim_position(advice("THYAO.IS", Market.BIST)) is None


@pytest.mark.parametrize("price", [None, math.nan, 0.0])
async def test_expiry_without_a_price_has_no_pnl(price):
    engine = AdvisorPortfolioEngine()
    await engine.open_sim_position(advice())
    sim = only_sim(engine)
    sim.horizon_end_date = datetime.now(timezone.utc) - timedelta(days=1)
    await engine.update_open_sims(prices(price))
    assert (sim.status, sim.pnl_pct) == ("closed", None)


async def test_stop_fills_at_the_observed_price():
    engine = AdvisorPortfolioEngine()
    await engine.open_sim_position(advice(direction=Direction.SHORT, stop_price=105.0))
    await engine.update_open_sims(prices(108.0))
    assert only_sim(engine).pnl_pct == pytest.approx(-8.2)


# --- signals and prices ----------------------------------------------------

def test_flat_average_is_no_vote():
    assert (sma_vote(10.0, 10.0), sma_vote(11.0, 10.0), sma_vote(9.0, 10.0)) == (0, 1, -1)


class FakeAnalyzer(BaseAnalyzer):
    market = Market.CRYPTO

    def __init__(self, bars=None, results=None):
        super().__init__({})
        self.bars, self.results = bars, results or []

    def data_source_status(self):
        return DataSourceStatus.AVAILABLE

    async def analyze(self, symbol, horizon):
        return self.results.pop(0)


def bars(last: datetime, n=60):
    index = pd.date_range(end=last, periods=n, freq="D")
    close = np.linspace(100, 120, n)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1,
                         "close": close, "volume": 1.0}, index=index)


def test_stale_bars_are_not_a_price():
    analyzer = FakeAnalyzer()
    now = datetime.now(timezone.utc)
    fresh = analyzer._cached_bars("A", lambda: bars(now))
    stale = analyzer._cached_bars("B", lambda: bars(now - timedelta(days=60)))
    assert fresh is not None and stale is None


def test_bist_universe_has_no_duplicates():
    config = {"advisor_bist_universe": "watchlist"}
    assert expand_bist_universe(config, ["THYAO", "THYAO.IS", "garan"]) == ["THYAO", "GARAN"]


# --- engine ----------------------------------------------------------------

def test_json_safe_drops_nan():
    out = json_safe({"a": math.nan, "b": np.float64(1.5), "c": [np.inf], "d": np.int64(3)})
    assert json.loads(json.dumps(out, allow_nan=False)) == {
        "a": None, "b": 1.5, "c": [None], "d": 3}


class FakeTelegram:
    def __init__(self):
        self.news = []

    async def send_cycle(self, news, published):
        self.news.append([r.symbol for r in news])


def engine_with(analyzer, config=None, telegram=None):
    config = {"enabled_markets": "crypto,typo", "enabled_horizons": "short",
              "watchlist_crypto": "BTC/USDT", "max_sim_positions": "5",
              "min_confidence": "0.35", **(config or {})}
    return AdviceEngine(config, {Market.CRYPTO: analyzer}, AdvisorPortfolioEngine(config=config),
                        AdvisorRiskEngine(config), telegram=telegram)


async def test_only_a_changed_direction_is_news():
    telegram = FakeTelegram()
    results = [advice(), advice(), advice(direction=Direction.SHORT)]
    engine = engine_with(FakeAnalyzer(results=results), telegram=telegram)
    for _ in range(3):
        assert len(await engine.run_once()) == 1
    assert telegram.news == [["BTC/USDT"], [], ["BTC/USDT"]]


async def test_analyzer_crash_does_not_end_the_cycle():
    engine = engine_with(FakeAnalyzer(results=[]))  # pop from empty list
    assert await engine.run_once() == []


# --- telegram --------------------------------------------------------------

async def test_digest_is_split_and_token_is_redacted():
    from modules.advisor.core import telegram_notifier as tn
    many = [advice(f"COIN{i}/USDT") for i in range(400)]
    parts = tn._format_digests("Digest", many)
    assert len(parts) > 1 and all(len(p) <= _MAX_MESSAGE_LEN for p in parts)
    assert all(f"COIN{i}/USDT" in "".join(parts) for i in (0, 399))
    bot = AdvisorTelegramBot({})
    bot._token = "123:not-a-real-token"
    assert "not-a-real-token" not in bot._redact(
        Exception("https://api.telegram.org/bot123:not-a-real-token/sendMessage"))


# --- config ----------------------------------------------------------------

class Pool:
    def __init__(self, rows=None):
        self.rows, self.calls = rows, []

    async def fetch(self, sql, *args):
        if self.rows is None:
            raise OSError("down")
        return self.rows

    async def fetchrow(self, sql, *args):
        return None

    async def execute(self, sql, *args):
        self.calls.append(args)

    def acquire(self):
        pool = self

        class Ctx:
            async def __aenter__(self):
                return pool

            async def __aexit__(self, *exc):
                return False
        return Ctx()


async def test_config_types_and_failures():
    rows = [
        {"key": "advisor_kap_enabled", "value": "false", "value_type": "bool"},
        {"key": "advisor_kap_poll_interval_s", "value": "90", "value_type": "int"},
        {"key": "min_confidence", "value": "abc", "value_type": "float"},
    ]
    config = await AdvisorConfigManager(Pool(rows)).load()
    assert config["advisor_kap_enabled"] is False
    assert config["advisor_kap_poll_interval_s"] == 90
    assert config["min_confidence"] == "0.35"
    assert await AdvisorConfigManager(Pool()).load() is None


async def test_reload_keeps_the_object_and_survives_an_outage(monkeypatch):
    from modules.advisor.main_advisor import AdvisorApplication
    app = AdvisorApplication()
    shared = app.config

    async def no_secret(name):
        return "from-secrets" if name == "ADVISOR_FONOLOJI_API_KEY" else None
    monkeypatch.setattr(app, "_secret", no_secret)
    app.config_mgr = AdvisorConfigManager(
        Pool([{"key": "min_confidence", "value": "0.5", "value_type": "float"}]))
    assert await app._load_config()
    assert shared is app.config and shared["min_confidence"] == 0.5
    app.config_mgr = AdvisorConfigManager(Pool())
    assert not await app._load_config()
    assert shared["min_confidence"] == 0.5
    assert shared["advisor_fonoloji_api_key"] == "from-secrets"


# --- external input --------------------------------------------------------

@pytest.mark.parametrize("url", [
    "http://8.8.8.8/x", "https://127.0.0.1/x", "https://169.254.169.254/latest",
    "https://10.0.0.5/x", "https://[::1]/x", "file:///etc/passwd", "https://",
])
async def test_movers_url_cannot_reach_internal_services(url):
    assert not await _is_public_https(url)


async def test_movers_url_public_address_allowed():
    assert await _is_public_https("https://8.8.8.8/movers.json")


def test_fonoloji_key_is_not_in_the_query_string():
    seen = {}

    class Response:
        status_code, headers = 200, {}

        def json(self):
            return {"ok": True}

    def transport(url, headers, params, timeout):
        seen.update(url=url, params=params)
        return Response()
    fonoloji_client.clear_cache()
    client = fonoloji_client.FonolojiClient(
        {"advisor_fonoloji_api_key": "test-key"}, transport=transport)
    assert client.stock_list() == {"ok": True}
    assert "test-key" not in str(seen)
    fonoloji_client.clear_cache()


# --- KAP -------------------------------------------------------------------

def test_forward_returns_use_real_sessions():
    # Friday evening news; Monday is a holiday, so Tuesday is the anchor.
    index = pd.to_datetime(["2026-03-06", "2026-03-10", "2026-03-11", "2026-03-12", "2026-03-13"])
    df = pd.DataFrame({"open": [90, 100, 0, 0, 0], "close": [95, 105, 110, 120, 130]},
                      index=index, dtype=float)
    disclosed = datetime(2026, 3, 6, 17, tzinfo=timezone.utc)
    anchor, day, returns = forward_returns(df, disclosed, [1, 3, 5], today=date(2026, 3, 13))
    assert (anchor, day) == (100.0, date(2026, 3, 10))
    assert returns == {"1d": pytest.approx(0.10)}  # 13 March is not final yet


def test_kap_rate_limit_does_not_sleep(monkeypatch):
    import requests

    class Response:
        status_code = 429
    calls = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: calls.append(1) or Response())
    monkeypatch.setattr(kap_listener.time, "sleep", lambda s: pytest.fail("slept"))
    state = {"last_request_ts": -100.0}
    since = datetime.now(timezone.utc)
    for _ in range(3):
        assert kap_listener._fetch_via_kap_api_sync(since, None, state) == []
    assert len(calls) == 1


async def test_kap_classification_leaves_the_loop_free_and_old_news_quiet(monkeypatch):
    import time as time_module
    from modules.advisor.core.kap.classifier import ClassificationResult
    from modules.advisor.core.kap.taxonomy import BasePolarity, KapEventType

    def slow(disclosure, **kw):
        time_module.sleep(0.2)
        return ClassificationResult(
            event_type=KapEventType.DIVIDEND, base_polarity=BasePolarity.STRONG_POSITIVE,
            params={}, classifier_stage="rule", confidence=0.9, raw_subject="",
            disclosure_id=disclosure["id"])
    now = datetime.now(timezone.utc)
    rows = [{"id": 1, "ticker": "THYAO", "disclosed_at": now},
            {"id": 2, "ticker": "GARAN", "disclosed_at": now - timedelta(days=2)}]

    async def pending(*a, **k):
        return rows

    async def stored(*a, **k):
        return True
    monkeypatch.setattr(classifier_worker, "classify", slow)
    monkeypatch.setattr(classifier_worker, "get_unclassified", pending)
    monkeypatch.setattr(classifier_worker, "store_classification", stored)
    alerts = []

    class Bot:
        async def send_kap_alert(self, ticker, **kw):
            alerts.append(ticker)
            return True
    worker = classifier_worker.KapClassifierWorker({}, db_pool=object(), telegram=Bot())
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1
    task = asyncio.create_task(ticker())
    await worker._classify_cycle()
    task.cancel()
    assert ticks > 5
    assert alerts == ["THYAO"]


# --- ML --------------------------------------------------------------------

def ml_rows(n, informative):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        win = bool(rng.integers(0, 2))
        rows.append({
            "market": "crypto", "horizon": "short", "direction": "long",
            "confidence": (0.8 if win else 0.2) if informative else 0.5,
            "kronos_signal": 0.0, "entry_low": 1.0, "entry_high": 1.0,
            "target_price": 1.1, "stop_price": 0.9, "pnl_pct": 1.0 if win else -1.0,
            "opened_at": i})
    return rows


async def test_ml_without_an_edge_is_rejected(tmp_path):
    pool = Pool(ml_rows(200, informative=False))
    model = AdvisorMLModel({}, model_dir=tmp_path)
    assert not await model.retrain(pool)
    assert model.predict({"confidence": 0.5}) is None
    assert json.loads(pool.calls[-1][0])["accepted"] is False


async def test_ml_survives_a_restart(tmp_path):
    pool = Pool(ml_rows(200, informative=True))
    assert await AdvisorMLModel({}, model_dir=tmp_path).retrain(pool)
    fresh = AdvisorMLModel({}, model_dir=tmp_path)
    assert fresh.load()
    good = {"market": "crypto", "horizon": "short", "direction": "long", "confidence": 0.8,
            "entry_low": 1.0, "entry_high": 1.0, "target_price": 1.1, "stop_price": 0.9}
    assert fresh.predict(good).win_prob > 0.5


async def test_ml_luck_on_a_few_trades_is_not_an_edge(tmp_path, monkeypatch):
    # 10 test trades, 5 won; six right beats the 50% baseline, but only by luck.
    rows = [{**r, "pnl_pct": 1.0 if i % 2 else -1.0} for i, r in enumerate(ml_rows(50, False))]
    import lightgbm
    monkeypatch.setattr(lightgbm.LGBMClassifier, "fit", lambda self, *a, **k: self)
    monkeypatch.setattr(lightgbm.LGBMClassifier, "predict",
                        lambda self, x: np.array([0, 1, 0, 1, 0, 1, 1, 0, 1, 0]))
    assert not await AdvisorMLModel({}, model_dir=tmp_path).retrain(Pool(rows))


# --- signal bias -----------------------------------------------------------

def ohlcv(close, volume):
    close = pd.Series(close, index=pd.date_range("2026-01-01", periods=len(close)), dtype=float)
    return pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                         "volume": np.broadcast_to(np.asarray(volume, float), len(close))})


@pytest.mark.parametrize("level", [1.0372, 0.1, 7.3e-6, 41234.7])
def test_a_price_that_stands_still_has_no_direction(level):
    wobble = level * (1 + 0.02 * np.sin(np.arange(40)))
    technicals = compute_technicals(ohlcv([*wobble, *[level] * 60], 0.0), 30)
    assert [technicals[k] for k in ("sma_signal", "rsi_signal", "bb_signal")] == [0, 0, 0]
    assert compute_composite_signal(ohlcv([level] * 60, 0.0))["_layer_details"]["mom_dir"] == 0


def test_heavy_volume_confirms_a_fall_instead_of_voting_up():
    fall = np.linspace(100, 60, 60)
    heavy = [100.0] * 57 + [300.0] * 3
    layers = [compute_composite_signal(ohlcv(p, heavy))["_layer_details"]["vol_layer_dir"]
              for p in (fall, fall[::-1])]
    assert layers == [-1, 1]


def test_missing_volume_is_not_a_buy_signal():
    x = np.arange(80)
    up, down = 100 + np.sin(x) + 0.001 * x, 100 - np.sin(x) - 0.001 * x
    a, b = (compute_composite_signal(ohlcv(p, 0.0)) for p in (up, down))
    assert a["_layer_details"]["composite_raw"] == pytest.approx(
        -b["_layer_details"]["composite_raw"], abs=2.0)
