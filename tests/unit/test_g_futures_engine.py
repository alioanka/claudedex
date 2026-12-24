"""Futures engine: accounting, sizing, live order safety, reconcile."""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

import modules.futures_trading.core.futures_engine as fe
from modules.futures_trading.config.futures_config_manager import (
    FuturesConfigManager, FuturesConfigType, FuturesPositionConfig)
from modules.futures_trading.core.futures_engine import FuturesTradingEngine, Position, TradeSide
from modules.futures_trading.core.trend_carry import Signal, atr_pct, score_universe
from modules.futures_trading.exchanges.perp_client import (
    OrderRejected, PerpClient, canonical_symbol, ccxt_symbol)
from modules.futures_trading.futures_risk_manager import FuturesRiskManager

SYM = 'ETH/USDT'


class FakeExchange:
    """Holds one simulated account; every method the engine calls is here."""
    taker_fee = 0.0005

    def __init__(self, price=100.0):
        self.price = price
        self.connected = self.live = True
        self.account = {}
        self.stops = {}
        self.margin_type = 'ISOLATED'
        self.order_error = None
        self.fill_on_error = False
        self.stop_error = None
        self.close_fraction = 1.0
        self.closes = []
        self.funding = []
        self.db_seen_at_order = None
        self.engine = None

    def has_market(self, symbol):
        return True

    def round_quantity(self, symbol, notional, price):
        return notional / price

    async def close(self):
        pass

    async def get_prices(self, symbols):
        return {s: self.price for s in symbols}

    async def get_funding_rate(self, symbol):
        return 0.0001

    async def get_funding_events(self, symbol, since, until=None):
        return [(t, r) for t, r in self.funding if t > since]

    async def _open(self, symbol, side, qty):
        self.db_seen_at_order = list(self.engine.saved)
        if self.order_error is None or self.fill_on_error:
            self.account[symbol] = {
                'symbol': symbol, 'side': side, 'size': qty, 'entry_price': self.price,
                'mark_price': self.price, 'leverage': 1, 'liquidation_price': None,
                'margin_type': self.margin_type}
        if self.order_error:
            raise self.order_error
        return {'id': '1', 'average': self.price, 'filled': qty}

    async def open_long(self, symbol, qty, leverage):
        return await self._open(symbol, 'LONG', qty)

    async def open_short(self, symbol, qty, leverage):
        return await self._open(symbol, 'SHORT', qty)

    async def close_market(self, symbol, is_long, qty):
        done = qty * self.close_fraction
        self.closes.append((symbol, is_long, done))
        self.account[symbol]['size'] -= done
        if self.account[symbol]['size'] <= 1e-12:
            del self.account[symbol]
        return {'average': self.price, 'filled': done}

    async def place_stop(self, symbol, is_long, price):
        if self.stop_error:
            raise self.stop_error
        self.stops[symbol] = price
        return 'stop-1'

    async def has_stop(self, symbol):
        return symbol in self.stops

    async def cancel_stop(self, symbol, stop_id):
        self.stops.pop(symbol, None)

    async def positions(self):
        return dict(self.account)

    async def get_position(self, symbol):
        return self.account.get(symbol)

    async def closing_fill(self, symbol, is_long, since):
        return None


@pytest.fixture(autouse=True)
def _no_flags(monkeypatch, tmp_path):
    monkeypatch.setenv('DRY_RUN', 'true')
    monkeypatch.chdir(tmp_path)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(fe.asyncio, 'sleep', lambda s: real_sleep(0))


def make_engine(monkeypatch, live=False, exchange=None, capital=1000.0):
    cm = FuturesConfigManager()
    cm.configs[FuturesConfigType.POSITION] = FuturesPositionConfig(
        capital_allocation=capital, max_position_usd=1e6, max_position_pct=100)
    if live:
        monkeypatch.setenv('DRY_RUN', 'false')
        cm.db_dry_run = False
        cm.live_entries_suppressed = False
    exchange = exchange or FakeExchange()
    engine = FuturesTradingEngine(cm, exchange_client=exchange,
                                  risk_manager=FuturesRiskManager(cm.risk_manager_config()))
    exchange.engine = engine
    engine.saved = []

    async def save(pos):
        engine.saved.append((pos.symbol, pos.metadata['state']))
        return True
    engine._save_position = save

    async def allow(*a):
        return True, 'ok'
    engine.allocation_guard = SimpleNamespace(check=allow)
    return engine, exchange


def signal(score=1.0, atr=0.03, symbol=SYM):
    return Signal(symbol, score, score, 0, 0.0, atr, 100.0)


# ------------------------------------------------------------- accounting

def test_paper_round_trip_books_fees_slippage_and_funding_once(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch)
        assert await engine._open_position(SYM, TradeSide.LONG, signal())
        pos = engine.active_positions[SYM]
        ex.funding = [(int(time.time() * 1000) + 5000, 0.001)]
        entry, size = pos.entry_price, pos.size
        ex.price = 110.0
        assert await engine._close_position(SYM, 'Signal')
        t = engine._unsaved[0]
        assert entry == pytest.approx(100.0 * 1.0002)
        assert t.exit_price == pytest.approx(110.0 * 0.9998)
        assert t.gross_pnl == pytest.approx((t.exit_price - entry) * size)
        assert t.fees == pytest.approx(0.0005 * size * (entry + t.exit_price))
        assert t.funding < 0  # a long pays positive funding
        assert t.net_pnl == pytest.approx(t.gross_pnl - t.fees + t.funding)
        assert engine.risk_metrics.daily_pnl == pytest.approx(t.net_pnl)
    asyncio.run(run())


@pytest.mark.parametrize('side,move', [(TradeSide.LONG, 0.9), (TradeSide.SHORT, 1.1)])
def test_stop_out_loses_the_configured_risk(monkeypatch, side, move):
    async def run():
        engine, ex = make_engine(monkeypatch)
        assert await engine._open_position(SYM, side, signal(side.sign))
        ex.price = 100.0 * move * (0.9999 if side is TradeSide.LONG else 1.0001)
        await engine._monitor_positions()
        t = engine._unsaved[0]
        assert t.close_reason == 'SL Hit'
        # 1% of $1000, plus the move past the 9% stop and costs.
        assert -12.5 < t.net_pnl < -10
    asyncio.run(run())


def test_size_does_not_grow_with_leverage(monkeypatch):
    engine, _ = make_engine(monkeypatch)
    sizes = []
    for leverage in (1, 5, 20):
        engine.leverage = leverage
        sizes.append(engine._calculate_position_size(signal()))
    assert sizes == [pytest.approx(1000 * 0.01 / 0.09)] * 3


def test_leverage_keeps_liquidation_beyond_the_stop(monkeypatch):
    engine, _ = make_engine(monkeypatch)
    engine.leverage = 20
    for stop in (0.02, 0.09, 0.25):
        lev = engine._leverage_for(SYM, stop)
        assert lev == 1 or stop <= 0.7 * (1 / lev - fe.MARGIN_BUFFER)
    assert engine._leverage_for(SYM, 0.02) > engine._leverage_for(SYM, 0.25)


# ------------------------------------------------------------- entry gates

def test_no_risk_manager_means_no_entries(monkeypatch):
    engine, _ = make_engine(monkeypatch)
    engine.risk_manager = None
    assert engine.entry_block_reason()


def test_live_needs_env_db_and_suppression_switches(monkeypatch):
    engine, _ = make_engine(monkeypatch, live=True)
    assert not engine.dry_run and engine.entry_block_reason() is None
    engine.config_manager.live_entries_suppressed = True
    assert 'live entries are off' in engine.entry_block_reason()

    for db_value in (None, True):
        cm = FuturesConfigManager()
        cm.db_dry_run = db_value
        assert FuturesTradingEngine(cm, exchange_client=FakeExchange()).dry_run is True


def test_blocked_entries_still_allow_signal_exits(monkeypatch):
    async def run():
        engine, _ = make_engine(monkeypatch)
        await engine._open_position(SYM, TradeSide.LONG, signal())
        engine.risk_metrics.daily_pnl = -1e9
        engine._signal_day = fe.utcnow().date()
        engine.signals = {SYM: signal(-1.0), 'SOL/USDT': signal(1.4, symbol='SOL/USDT')}
        await engine._daily_decision()
        assert engine.active_positions == {}
        assert engine._entries_day is None  # retried once the block clears
        engine.risk_metrics.daily_pnl = 0.0
        await engine._daily_decision()
        assert engine.active_positions['SOL/USDT'].side is TradeSide.LONG
        assert engine.active_positions[SYM].side is TradeSide.SHORT
    asyncio.run(run())


def test_no_reentry_on_the_day_of_a_stop(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch)
        engine._signal_day = fe.utcnow().date()
        engine.signals = {SYM: signal(1.4)}
        await engine._daily_decision()
        ex.price = 50.0
        await engine._monitor_positions()
        engine._entries_day = None
        await engine._daily_decision()
        assert engine.active_positions == {}
    asyncio.run(run())


# -------------------------------------------------------------- live orders

def test_live_entry_records_intent_before_order_and_places_stop(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        assert await engine._open_position(SYM, TradeSide.LONG, signal())
        assert ex.db_seen_at_order == [(SYM, 'opening')]
        assert ex.stops[SYM] == pytest.approx(91.0)
        assert engine.active_positions[SYM].metadata['stop_id'] == 'stop-1'
    asyncio.run(run())


def test_live_entry_without_a_stop_is_closed(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        ex.stop_error = RuntimeError('rejected')
        assert not await engine._open_position(SYM, TradeSide.LONG, signal())
        assert ex.account == {} and engine.active_positions == {}
        assert engine._unsaved[0].close_reason == 'stop_placement_failed'
    asyncio.run(run())


def test_cross_margin_fill_is_really_closed(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        ex.margin_type = 'CROSS'
        assert not await engine._open_position(SYM, TradeSide.SHORT, signal(-1.0))
        assert ex.account == {}
    asyncio.run(run())


@pytest.mark.parametrize('filled', [True, False])
def test_order_timeout_is_resolved_by_reading_the_account(monkeypatch, filled):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        ex.order_error, ex.fill_on_error = TimeoutError(), filled
        assert await engine._open_position(SYM, TradeSide.LONG, signal()) is filled
        assert (SYM in ex.stops) is filled
        # Not on the account yet: it may still fill, so the intent is kept until
        # two reconciles have not seen it.
        assert engine.active_positions[SYM].is_open is filled
        await engine._reconcile()
        await engine._reconcile()
        assert (SYM in engine.active_positions) is filled
    asyncio.run(run())


def test_partly_filled_close_keeps_the_rest_tracked(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        await engine._open_position(SYM, TradeSide.LONG, signal())
        full = engine.active_positions[SYM].size
        ex.close_fraction = 0.5
        assert not await engine._close_position(SYM, 'Signal')
        assert engine.active_positions[SYM].size == pytest.approx(full / 8)
        ex.close_fraction = 1.0
        assert await engine._close_position(SYM, 'Signal')
        assert engine._unsaved[0].size == pytest.approx(full)
    asyncio.run(run())


def test_kill_switch_blocks_live_entry_but_not_close(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        await engine._open_position(SYM, TradeSide.LONG, signal())
        monkeypatch.setattr(fe, 'should_skip_live', lambda *a, **k: True)
        assert not await engine._open_position('SOL/USDT', TradeSide.LONG, signal())
        assert 'SOL/USDT' not in ex.account and 'SOL/USDT' not in engine.active_positions
        assert await engine._close_position(SYM, 'manual_close')
        assert ex.account == {}
    asyncio.run(run())


def test_operator_closes_a_real_position_while_paused(monkeypatch, tmp_path):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        await engine._open_position(SYM, TradeSide.LONG, signal())
        monkeypatch.chdir(tmp_path)
        (tmp_path / 'logs').mkdir()
        (tmp_path / 'logs' / '.pause_futures').touch()
        assert not await engine._open_position('SOL/USDT', TradeSide.LONG, signal())
        engine.reduce_only_close_when_paused = False    # holds back the bot, not the operator
        assert not await engine._close_position(SYM, 'Signal')
        assert await engine._close_position(SYM, 'manual_close')
        assert ex.account == {}
    asyncio.run(run())


# --------------------------------------------------------------- reconcile

def test_reconcile_books_an_exchange_side_stop(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        await engine._open_position(SYM, TradeSide.LONG, signal())
        engine.active_positions[SYM].current_price = 91.2
        ex.account.clear()
        await engine._reconcile()
        assert SYM in engine.active_positions  # one empty read is not proof
        await engine._reconcile()
        assert engine._unsaved[0].close_reason == 'SL Hit'
    asyncio.run(run())


def test_reconcile_recovers_a_fill_from_before_a_crash(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        engine.active_positions[SYM] = Position(
            SYM, TradeSide.LONG, 100.0, 1.0, 5, False, stop_loss=91.0,
            metadata={'state': 'opening', 'stop_pct': 0.09, 'funding_usd': 0.0})
        await ex._open(SYM, 'LONG', 1.0)
        await engine._reconcile()
        assert engine.active_positions[SYM].is_open and ex.stops[SYM] == pytest.approx(91.0)
    asyncio.run(run())


def test_foreign_positions_are_left_alone_and_block_the_symbol(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        await ex._open(SYM, 'LONG', 5.0)
        await engine._reconcile()
        assert engine.active_positions == {} and ex.closes == []
        assert not await engine._open_position(SYM, TradeSide.LONG, signal())
        assert ex.account[SYM]['size'] == 5.0
    asyncio.run(run())


def test_missing_exchange_stop_is_replaced(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch, live=True)
        await engine._open_position(SYM, TradeSide.LONG, signal())
        ex.stops.clear()
        engine._last_stop_audit = float('-inf')
        await engine._reconcile()
        assert SYM in ex.stops
    asyncio.run(run())


# --------------------------------------------------------------- resilience

def test_engine_survives_an_unreachable_exchange_and_stops_promptly(monkeypatch):
    async def run():
        engine, ex = make_engine(monkeypatch)
        ex.connected = False

        async def connect(**_):
            raise ConnectionError('blocked')
        ex.connect = connect
        task = asyncio.create_task(engine.run())
        for _ in range(20):
            await asyncio.sleep(0)
        health = await engine.get_health()
        assert engine.is_running and health['status'] == 'degraded'
        assert 'blocked' in health['last_error']
        engine.request_stop()
        await asyncio.wait_for(task, 2)
    asyncio.run(run())


# ------------------------------------------------------------ signal math

def candles(closes):
    return [[i * fe.DAY_MS, c, c * 1.01, c * 0.99, c, 1.0] for i, c in enumerate(closes)]


def test_score_combines_trend_and_funding_rank():
    up = candles([100 * 1.01 ** i for i in range(100)])
    down = candles([100 * 0.99 ** i for i in range(100)])
    data = {f'S{i}': up if i < 4 else down for i in range(8)}
    funding = {f'S{i}': i * 0.001 for i in range(8)}
    out = score_universe(data, funding, [7, 14, 30, 90])
    assert out['S0'].score == 1.5 and out['S2'].score == 0.5
    assert out['S7'].score == -1.5 and out['S4'].score == -0.5
    assert 'S0' not in score_universe({'S0': up[:50]}, funding, [7, 14, 30, 90])


def test_atr_uses_gaps():
    rows = candles([100.0] * 20)
    flat = atr_pct(rows)
    rows[-1] = [0, 130.0, 131.0, 129.0, 130.0, 1.0]
    assert flat == pytest.approx(0.02) and atr_pct(rows) > flat


# ---------------------------------------------------------- exchange client

def test_symbols_never_resolve_to_spot():
    for raw in ('btcusdt', 'BTC/USDT', ' BTC/USDT:USDT '):
        assert canonical_symbol(raw) == 'BTC/USDT'
        assert ccxt_symbol(raw) == 'BTC/USDT:USDT'


class FakeCcxt:
    markets = {}

    def __init__(self):
        self.calls = []
        self.margin_error = None

    def market(self, sym):
        return {'id': 'BTCUSDT'}

    def price_to_precision(self, sym, p):
        return f'{p:.1f}'

    async def set_margin_mode(self, *a):
        if self.margin_error:
            raise self.margin_error

    async def set_leverage(self, *a):
        pass

    async def create_order(self, *a):
        self.calls.append(a)
        return {'id': '1', 'average': 100.0, 'filled': a[3]}

    async def request(self, path, api, method, params):
        self.calls.append((path, method, params))
        return {'algoId': 7}

    async def private_post_v5_position_trading_stop(self, params):
        self.calls.append(params)


def test_orders_need_isolated_margin_and_closes_are_reduce_only():
    async def run():
        client = PerpClient('binance')
        with pytest.raises(OrderRejected):
            await client.open_long('BTC/USDT', 1.0, 3)
        api = client._trade = FakeCcxt()
        api.margin_error = RuntimeError('-4046 No need to change margin type.')
        await client.open_long('BTC/USDT', 1.0, 3)
        api.margin_error = RuntimeError('margin is locked')
        with pytest.raises(OrderRejected):
            await client.open_long('BTC/USDT', 1.0, 3)
        assert len(api.calls) == 1
        await client.close_market('BTC/USDT', True, 1.0)
        assert api.calls[-1][2] == 'sell' and api.calls[-1][5]['reduceOnly'] is True
    asyncio.run(run())


def test_protective_stops_use_the_current_endpoints():
    async def run():
        client = PerpClient('binance')
        api = client._trade = FakeCcxt()
        assert await client.place_stop('BTC/USDT', True, 91.0) == '7'
        path, method, params = api.calls[0]
        assert (path, method) == ('algoOrder', 'POST')
        assert params['side'] == 'SELL' and params['closePosition'] == 'true'
        client = PerpClient('bybit')
        api = client._trade = FakeCcxt()
        await client.place_stop('BTC/USDT', False, 109.0)
        assert api.calls[0]['stopLoss'] == '109.0' and api.calls[0]['category'] == 'linear'
    asyncio.run(run())


def test_stale_tickers_are_not_prices(monkeypatch):
    async def run():
        client = PerpClient('binance')
        now = time.time() * 1000

        class Public:
            async def fetch_tickers(self, symbols):
                return {'BTC/USDT:USDT': {'last': 1.0, 'timestamp': now},
                        'ETH/USDT:USDT': {'last': 1.0, 'timestamp': now - 1e7}}
        client._public = Public()
        assert await client.get_prices(['BTC/USDT', 'ETH/USDT']) == {'BTC/USDT': 1.0}
    asyncio.run(run())


# ------------------------------------------------------- config and the API

class Rows:
    def __init__(self, rows):
        self.rows = rows

    def acquire(self):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def fetch(self, *a):
        return self.rows


def row(section, key, value, kind='string'):
    return {'config_type': section, 'key': key, 'value': value, 'value_type': kind}


def test_one_bad_row_does_not_discard_its_section():
    async def run():
        cm = FuturesConfigManager(Rows([
            row('futures_position', 'capital_allocation', 'lots', 'float'),
            row('futures_position', 'max_positions', '3', 'int'),
            row('futures_risk', 'symbol_size_weights', '{broken', 'json'),
            row('futures_risk', 'max_consecutive_losses', '7', 'int'),
            row('futures_config', 'dry_run', 'false', 'bool'),
        ]))
        await cm.reload()
        assert cm.get_position().capital_allocation == 300.0
        assert cm.get_position().max_positions == 3
        assert cm.get_risk().max_consecutive_losses == 7
        assert cm.db_dry_run is False and cm.live_entries_suppressed is True
    asyncio.run(run())


def test_control_api(monkeypatch):
    from aiohttp.test_utils import TestClient, TestServer
    from modules.futures_trading.main_futures import FuturesTradingApplication

    async def run():
        monkeypatch.delenv('FUTURES_HEALTH_HOST', raising=False)
        app = FuturesTradingApplication()
        assert app.server.host == '127.0.0.1'
        async with TestClient(TestServer(app.server.web_app)) as http:
            assert (await http.get('/health')).status == 200
            assert (await http.get('/stats')).status == 503
            app.engine, ex = make_engine(monkeypatch, live=True)
            assert (await http.get('/trades?limit=1;drop')).status == 400
            assert (await http.post('/position/close', data='nope')).status == 400
            assert (await http.post('/position/close', json={'symbol': SYM})).status == 404
            await app.engine._open_position(SYM, TradeSide.LONG, signal())
            body = await (await http.get('/positions')).json()
            assert body['positions'][0]['exchange_stop'] is True
            ex.close_fraction = 0.0
            r = await http.post('/position/close', json={'symbol': 'ETHUSDT'})
            assert r.status == 502 and (await r.json())['success'] is False
            ex.close_fraction = 1.0
            assert (await http.post('/positions/close-all')).status == 200
            assert json.dumps((await (await http.get('/stats')).json())['stats'])
    asyncio.run(run())
