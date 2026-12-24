"""DEX engine: discovery -> paper entry -> monitoring -> exit -> net PnL.

Only the network is faked, with the answer shapes of GeckoTerminal,
DexScreener and GoPlus. Set DEX_TEST_DSN to run against a real schema.
"""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest

from analysis.token_safety import TokenSafetyChecker
from core import engine as engine_module
from core.engine import ClosedPositionRecord, TradingBotEngine, position_key
from data.collectors.dexscreener import DEXSCREENER_URL, DexScreenerCollector
from trading.executors.base_executor import CHAINS, ExecutionResult

WETH = '0x4200000000000000000000000000000000000006'
TOKEN = '0x' + 'ab' * 20
PAIR = '0x' + 'cd' * 20


def raw_pair(price=0.01, liquidity=60_000, volume=120_000, age_h=5, token=TOKEN, pair=PAIR,
             chain='base', symbol='GOOD', m5=2.0):
    created = int((time.time() - age_h * 3600) * 1000)
    return {
        'chainId': chain, 'dexId': 'uniswap', 'labels': ['v2'], 'pairAddress': pair,
        'baseToken': {'address': token, 'name': symbol, 'symbol': symbol},
        'quoteToken': {'address': WETH, 'name': 'Wrapped Ether', 'symbol': 'WETH'},
        'priceNative': str(price / 3000), 'priceUsd': str(price),
        'txns': {'h24': {'buys': 400, 'sells': 300}},
        'volume': {'h24': volume, 'h1': volume / 24},
        'priceChange': {'m5': m5, 'h1': 4, 'h24': 20},
        'liquidity': {'usd': liquidity, 'base': 1, 'quote': 1},
        'fdv': 1_000_000, 'marketCap': 1_000_000, 'pairCreatedAt': created,
        'info': {'socials': [{'type': 'twitter', 'url': 'https://x.com/x'}]}}


class Market(DexScreenerCollector):
    """Collector with the HTTP layer replaced."""

    def __init__(self):
        super().__init__({'max_age_hours': 24})
        self.PRICE_TTL_S = 0
        self.pairs = {PAIR: raw_pair()}
        self.up, self.pairs_down = True, False
        self.discovery_ttl = 0

    async def _make_request(self, endpoint, params=None, base=None):
        if not self.up or (self.pairs_down and endpoint.startswith('token-pairs/')):
            return None
        self._last_ok[DEXSCREENER_URL] = time.monotonic()
        if endpoint.startswith('networks/'):
            network = endpoint.split('/')[1]
            rows = [p for p in self.pairs.values()
                    if self.GECKO_NETWORKS[p['chainId']] == network]
            return {'data': [{'relationships': {'base_token': {'data': {
                'id': f"{network}_{p['baseToken']['address']}"}}}} for p in rows]}
        if endpoint.startswith('token-'):
            if endpoint.startswith('token-pairs/'):
                _, _, chain, token = endpoint.split('/')
                if token.lower() == WETH:
                    return [raw_pair(3000, 1e7, 1e7, 9999, WETH, '0x' + '11' * 20, chain, 'WETH')]
                return [p for p in self.pairs.values()
                        if p['baseToken']['address'].lower() == token.lower()]
            return []
        if endpoint.startswith('tokens/v1/'):
            chain, tokens = endpoint.split('/')[2], endpoint.split('/')[3].split(',')
            return [p for p in self.pairs.values()
                    if p['chainId'] == chain and p['baseToken']['address'] in tokens]
        if endpoint.startswith('latest/dex/pairs/'):
            wanted = endpoint.split('/')[-1].split(',')
            found = [self.pairs[a] for a in wanted if a in self.pairs]
            return {'pairs': found or None}
        return {'pairs': []}

    def price_feed_up(self, within_s=60.0):
        return self.up


def goplus(**overrides):
    return {'is_honeypot': '0', 'buy_tax': '0', 'sell_tax': '0', 'is_open_source': '1',
            'is_proxy': '0', 'is_mintable': '0', 'transfer_pausable': '0', 'is_blacklisted': '0',
            'owner_address': '0x0000000000000000000000000000000000000000',
            'holder_count': '1500', 'creator_percent': '0.001',
            'holders': [{'address': '0x' + '22' * 20, 'percent': '0.02', 'is_contract': 0,
                         'is_locked': 0}],
            'lp_holders': [{'address': '0x000000000000000000000000000000000000dead',
                            'percent': '0.99', 'is_locked': 1}], **overrides}


class Safety(TokenSafetyChecker):
    def __init__(self, row=None):
        super().__init__(cache_ttl=0)
        self.row = goplus() if row is None else row

    async def _get(self, url, params):
        if 'token_security' in url and self.row:
            return {'code': 1, 'result': {params['contract_addresses'].lower(): self.row}}
        return None


class FakeDB:
    """`trades` as a dict; SELECTs answer from it where the engine needs it."""

    def __init__(self):
        self.rows, self.fail = {}, False
        self.pool = None

    @asynccontextmanager
    async def acquire(self):
        yield self

    async def fetch(self, query, *args):
        if "status = 'open'" in query and 'entry_price' in query:
            return [dict(r, id=i, metadata=json.dumps(r['metadata']))
                    for i, r in enumerate(self.rows.values(), 1) if r['status'] == 'open']
        if 'WHERE id = $1' in query:
            row = list(self.rows.values())[args[0] - 1]
            return [{'trade_id': row['trade_id']}] if row['status'] == 'open' else []
        if 'SELECT token_address, chain, profit_loss' in query:
            return [r for r in self.rows.values() if r['status'] in ('closed', 'failed')]
        if 'COUNT(*)' in query:
            return [{'n': len(self.rows)}]
        return []

    async def fetchval(self, query, *args):
        # allocation guard: nothing committed, no advised budget
        return 0.0 if 'SUM(' in query else None

    async def save_trade(self, trade):
        if self.fail:
            raise ConnectionError('db away')
        self.rows[trade['trade_id']] = dict(trade)
        return trade['trade_id']

    async def update_trade(self, trade_id, updates):
        if self.fail:
            raise ConnectionError('db away')
        json.dumps(updates['metadata'])
        self.rows[trade_id].update(updates)
        return True


class Alerts:
    def __init__(self):
        self.sent = []

    def __getattr__(self, name):
        async def send(message):
            self.sent.append((name, message))
        return send


def config(**overrides):
    base = {
        'dry_run': True,
        'chain': {'enabled_chains': 'base', 'base_enabled': True, 'base_min_liquidity': 2000,
                  'max_pairs_per_chain': 50},
        'trading': {'chain_weights': {'base': 1.0, 'solana': 0.0}, 'min_opportunity_score': 0.25,
                    'dex_fee_bps': 30, 'max_trades_per_day': 100},
        'portfolio': {'initial_balance': 400.0, 'max_position_size_usd': 10.0,
                      'max_position_size_pct': 0.10, 'min_position_size_usd': 5.0,
                      'max_concurrent_positions': 4, 'max_positions': 40},
        'risk_management': {'stop_loss_pct': 0.12, 'take_profit_pct': 0.24,
                            'risk_per_trade_pct': 0.02, 'position_cooldown_minutes': 30,
                            'daily_loss_limit_usd': 40, 'sl_trigger_buffer_pct': 0.02,
                            'sl_fast_poll_band_pct': 0.04},
        'position_management': {'max_hold_time_minutes': 60, 'trailing_stop_enabled': True,
                                'trailing_stop_percent': 6, 'trailing_stop_activation': 10},
    }
    base.update(overrides)
    return base


def gate(ok, reason=''):
    async def allowed(module, *, live):
        assert module == 'dex' and live
        return ok, reason
    return allowed


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', False)
    monkeypatch.setattr(engine_module, 'entries_allowed', gate(True))
    (tmp_path / 'logs').mkdir()


def make(db=None, market=None, safety=None, executor=None, **overrides):
    engine = TradingBotEngine(config(**overrides), db=db or FakeDB(), collector=market or Market(),
                              safety=safety or Safety(), alerts=Alerts(),
                              executor_factory=(lambda cfg: executor) if executor else None)

    async def gas(chain):
        return 10_000_000  # 0.01 gwei

    engine.gas._gas_price_wei = gas
    return engine


async def settle_tasks(engine):
    while engine._tasks:
        await asyncio.gather(*list(engine._tasks), return_exceptions=True)


async def open_one(engine):
    await engine._discover_once()
    assert len(engine.active_positions) == 1, engine.stats
    return next(iter(engine.active_positions.values()))


async def set_price(engine, price, liquidity=60_000, passes=1):
    engine.dex_collector.pairs[PAIR] = raw_pair(price, liquidity)
    for _ in range(passes):
        await engine._monitor_once()
        await settle_tasks(engine)


# ---- the whole path -----------------------------------------------------

@pytest.mark.asyncio
async def test_candidate_travels_from_discovery_to_net_pnl():
    engine = make()
    position = await open_one(engine)
    row = engine.db.rows[position['trade_id']]
    assert row['status'] == 'open' and row['metadata']['is_dry_run'] is True
    assert row['entry_price'] > 0.01, 'the fill must be worse than the quote'

    await set_price(engine, 0.0125)   # +25% -> take profit
    assert not engine.active_positions
    row = engine.db.rows[position['trade_id']]
    assert row['status'] == 'closed' and row['metadata']['close_reason'] == 'take_profit'

    # Same numbers by hand: constant-product impact, 0.3% each way, gas.
    size, pool = position['entry_value'], 30_000
    tokens = size / 0.01 * 0.997 * (1 - size / (pool + size))
    gross = tokens * 0.0125
    proceeds = gross * 0.997 * (1 - gross / (pool + gross))
    assert row['gas_fee'] > 0
    assert row['profit_loss'] == pytest.approx(proceeds - size - row['gas_fee'], rel=1e-9)
    assert row['profit_loss'] < tokens * 0.0025
    assert engine.portfolio_manager.balance == pytest.approx(400 + row['profit_loss'])


@pytest.mark.asyncio
async def test_unchanged_price_is_a_loss():
    engine = make()
    position = await open_one(engine)
    position['entry_time'] -= timedelta(minutes=61)
    await set_price(engine, 0.01)
    row = engine.db.rows[position['trade_id']]
    assert row['metadata']['close_reason'] == 'time_limit'
    assert row['profit_loss'] < 0


@pytest.mark.asyncio
@pytest.mark.parametrize('path,reason', [
    ([0.0089], 'stop_loss'), ([0.0115, 0.0108], 'trailing_stop'), ([0.0105, 0.0098], None)])
async def test_exit_rules(path, reason):
    engine = make()
    position = await open_one(engine)
    for price in path:
        await set_price(engine, price)
    closed = engine.db.rows[position['trade_id']]['metadata'].get('close_reason')
    assert closed == reason


# ---- entry gates --------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize('raw', [
    dict(liquidity=1_500), dict(volume=2_100, liquidity=60_000), dict(age_h=0.1), dict(m5=80)])
async def test_bad_markets_are_rejected(raw):
    market = Market()
    market.pairs = {PAIR: raw_pair(**raw)}
    engine = make(market=market)
    await engine._discover_once()
    assert not engine.active_positions


@pytest.mark.asyncio
@pytest.mark.parametrize('row', [
    goplus(is_honeypot='1'), goplus(sell_tax='0.4'), goplus(cannot_sell_all='1'),
    goplus(hidden_owner='1'), {}])
async def test_unsafe_or_unknown_tokens_are_rejected_even_on_paper(row):
    engine = make(safety=Safety(row))
    await engine._discover_once()
    assert not engine.active_positions


@pytest.mark.asyncio
async def test_paper_records_what_live_would_refuse():
    engine = make(safety=Safety(goplus(lp_holders=[], is_open_source='0')))
    position = await open_one(engine)
    assert position['metadata']['would_block_live']


@pytest.mark.asyncio
async def test_cost_gate_blocks_expensive_chain():
    engine = make()

    async def gas(chain):
        return 30 * 10 ** 9   # 30 gwei: about $37 a round trip on a $10 position

    engine.gas._gas_price_wei = gas
    await engine._discover_once()
    assert not engine.active_positions
    assert engine.stats['last_rejections'] == {'round-trip cost': 1}


@pytest.mark.asyncio
async def test_pause_and_breaker_stop_entries_but_not_exits(tmp_path):
    engine = make()
    position = await open_one(engine)
    (tmp_path / 'logs' / '.pause_dex').write_text('')
    for _ in range(5):
        engine.risk_manager.update_trade_metrics({'success': True, 'profit': -1})
    engine.dex_collector.pairs['0x' + 'ee' * 20] = raw_pair(
        token='0x' + 'ef' * 20, pair='0x' + 'ee' * 20)
    await engine._discover_once()
    assert len(engine.active_positions) == 1
    await set_price(engine, 0.008)
    assert engine.db.rows[position['trade_id']]['status'] == 'closed'


@pytest.mark.asyncio
async def test_loss_blocks_reentry_longer_than_a_win():
    engine = make()
    key = position_key('base', TOKEN)
    hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)
    engine.recently_closed[key] = ClosedPositionRecord(hour_ago, -1.0)
    await engine._discover_once()
    assert not engine.active_positions
    engine.recently_closed[key] = ClosedPositionRecord(hour_ago, 1.0)
    await engine._discover_once()
    assert engine.active_positions


@pytest.mark.asyncio
async def test_zero_weight_chain_is_not_scanned():
    engine = make(chain={'enabled_chains': 'solana,base', 'solana_enabled': True})
    assert engine._enabled_chains() == ['base']


# ---- monitoring edge cases ----------------------------------------------

@pytest.mark.asyncio
async def test_single_absurd_quote_does_not_close():
    engine = make()
    await open_one(engine)
    await set_price(engine, 0.5)      # 50x for one tick
    await set_price(engine, 0.0101)
    assert engine.active_positions
    await set_price(engine, 0.0012, passes=2)   # a real crash repeats
    assert not engine.active_positions


@pytest.mark.asyncio
async def test_vanished_pool_is_a_total_loss_and_feed_outage_is_not():
    engine = make()
    position = await open_one(engine)
    engine.dex_collector.up = False
    position['last_price_at'] -= 3600
    await engine._monitor_once()
    await settle_tasks(engine)
    assert engine.active_positions, 'paper position waits while the feed is down'
    engine.dex_collector.up = True
    engine.dex_collector.pairs.clear()
    await engine._monitor_once()
    await settle_tasks(engine)
    row = engine.db.rows[position['trade_id']]
    assert row['metadata']['close_reason'] == 'pool_vanished'
    assert row['profit_loss'] == pytest.approx(-position['entry_value'] - row['gas_fee'])


@pytest.mark.asyncio
async def test_unanswered_pool_lookup_is_not_a_total_loss():
    engine = make()
    position = await open_one(engine)
    engine.dex_collector.pairs.clear()
    engine.dex_collector.pairs_down = True
    position['last_price_at'] -= 3600
    await engine._monitor_once()
    await settle_tasks(engine)
    assert engine.active_positions


@pytest.mark.asyncio
async def test_token_too_cheap_for_the_amount_column_is_not_bought():
    market = Market()
    market.pairs = {PAIR: raw_pair(price=1e-13)}
    engine = make(market=market)
    await engine._discover_once()
    assert not engine.active_positions and not engine.db.rows


@pytest.mark.asyncio
async def test_concurrent_closes_book_once():
    engine = make()
    position = await open_one(engine)
    results = await asyncio.gather(*(engine._close_position(position, 'x') for _ in range(5)))
    assert results.count(True) == 1
    assert engine.stats['closed_trades'] == 1


@pytest.mark.asyncio
async def test_database_outage_keeps_the_position_and_retries():
    engine = make()
    position = await open_one(engine)
    engine.db.fail = True
    assert await engine._close_position(position, 'x') is False
    assert engine.active_positions and engine.portfolio_manager.realised == 0
    engine.db.fail = False
    assert await engine._close_position(position, 'x') is True


@pytest.mark.asyncio
async def test_no_entry_without_a_row():
    engine = make()
    engine.db.fail = True
    await engine._discover_once()
    assert not engine.active_positions


@pytest.mark.asyncio
async def test_restart_restores_position_and_ledger():
    first = make()
    position = await open_one(first)
    second = make(db=first.db)
    await second._load_state()
    restored = next(iter(second.active_positions.values()))
    assert restored['is_dry_run'] is True
    assert restored['pair_address'] == PAIR
    assert restored['entry_value'] == pytest.approx(position['entry_value'])
    await set_price(second, 0.0125)
    assert not second.active_positions
    third = make(db=first.db)
    await third._load_state()
    assert third.portfolio_manager.realised == pytest.approx(second.portfolio_manager.realised)


@pytest.mark.asyncio
async def test_dashboard_close_flag(tmp_path):
    engine = make()
    position = await open_one(engine)
    flag = tmp_path / 'logs' / '.close_dex_1'
    flag.write_text('1')
    await engine._process_close_flag(flag)
    await settle_tasks(engine)
    assert not flag.exists()
    assert engine.db.rows[position['trade_id']]['metadata']['close_reason'] == 'manual_dashboard'


def test_same_address_on_two_chains_is_two_tokens():
    assert position_key('ethereum', TOKEN.upper().replace('0X', '0x')) == f'ethereum:{TOKEN}'
    assert position_key('ethereum', TOKEN) != position_key('pulsechain', TOKEN)
    assert position_key('solana', 'AbC') == 'solana:AbC'


# ---- live path, with a fake wallet --------------------------------------

class Wallet:
    """Stands in for TradeExecutor."""

    def __init__(self):
        self.orders, self.balance, self.answers = [], 1.0, []
        self.settled = None

    async def initialize(self):
        pass

    async def cleanup(self):
        pass

    async def native_balance(self):
        return self.balance

    async def token_balance(self, token):
        return 1e9

    async def execute(self, order, on_broadcast=None):
        self.orders.append(order)
        if on_broadcast:
            await on_broadcast('0xhash', int(time.time()) + 300, {'kind': 'swap'})
        if self.answers:
            return self.answers.pop(0)
        if order.side == 'buy':
            return ExecutionResult(True, tx_hash='0xhash', token_amount=order.token_amount * 0.99,
                                   native_amount=order.native_amount, gas_native=1e-5)
        return ExecutionResult(True, tx_hash='0xhash', token_amount=order.token_amount,
                               native_amount=order.token_amount * 0.0125 / 3000, gas_native=2e-5)

    async def settle(self, side, token, tx_hash, deadline_ts, record=None, hook=None):
        return self.settled


def live(wallet, **kw):
    return make(executor=wallet, dry_run=False, **kw)


@pytest.mark.asyncio
async def test_live_round_trip_uses_native_units_and_receipt_fills():
    wallet = Wallet()
    engine = live(wallet)
    position = await open_one(engine)
    size = position['entry_value']
    assert wallet.orders[0].native_amount == pytest.approx(size / 3000)
    assert position['is_dry_run'] is False
    amount = position['amount']
    await set_price(engine, 0.0125)
    row = engine.db.rows[position['trade_id']]
    assert row['status'] == 'closed' and wallet.orders[1].token_amount == amount
    gas = 3e-5 * 3000
    assert row['profit_loss'] == pytest.approx(amount * 0.0125 - size - gas)


@pytest.mark.asyncio
@pytest.mark.parametrize('row', [
    goplus(lp_holders=[]), goplus(is_open_source='0'), goplus(is_mintable='1', owner_address=TOKEN)])
async def test_live_fails_closed_on_missing_protection(row):
    wallet = Wallet()
    engine = live(wallet, safety=Safety(row))
    await engine._discover_once()
    assert not wallet.orders and not engine.active_positions


@pytest.mark.asyncio
async def test_live_kill_switch_blocks_and_never_paper_closes(monkeypatch):
    wallet = Wallet()
    engine = live(wallet)
    position = await open_one(engine)
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', True)
    await set_price(engine, 0.005)
    assert engine.db.rows[position['trade_id']]['status'] == 'open'
    assert len(wallet.orders) == 1 and engine.active_positions
    assert any(kind == 'send_critical' for kind, _ in engine.alert_manager.sent)


@pytest.mark.asyncio
async def test_live_pending_buy_survives_restart_and_settles():
    wallet = Wallet()
    wallet.answers = [ExecutionResult(pending=True, tx_hash='0xhash', deadline_ts=1)]
    engine = live(wallet)
    await engine._discover_once()
    (row,) = engine.db.rows.values()
    assert row['status'] == 'open' and row['metadata']['entry_tx']['pending']

    again = live(wallet, db=engine.db)
    await again._load_state()
    wallet.settled = ExecutionResult(True, tx_hash='0xhash', token_amount=900,
                                     native_amount=0.003, gas_native=1e-5)
    await again._monitor_once()
    await settle_tasks(again)
    (position,) = again.active_positions.values()
    assert position['amount'] == 900 and position['entry_value'] == pytest.approx(9)
    assert len(wallet.orders) == 1, 'must not buy twice'


@pytest.mark.asyncio
async def test_live_reverted_buy_books_only_gas():
    wallet = Wallet()
    wallet.answers = [ExecutionResult(tx_hash='0xhash', gas_native=1e-4,
                                      error='transaction reverted')]
    engine = live(wallet)
    await engine._discover_once()
    (row,) = engine.db.rows.values()
    assert row['status'] == 'failed' and row['profit_loss'] == pytest.approx(-0.3)
    assert not engine.active_positions


@pytest.mark.asyncio
async def test_live_failed_sale_is_retried_with_more_slippage():
    wallet = Wallet()
    engine = live(wallet)
    position = await open_one(engine)
    wallet.answers = [ExecutionResult(error='execution reverted')]
    await set_price(engine, 0.0125)
    assert engine.active_positions and 'exit_tx' not in position['metadata']
    position['retry_exit_at'] = 0
    await set_price(engine, 0.0125)
    assert not engine.active_positions
    assert wallet.orders[2].slippage > wallet.orders[1].slippage


@pytest.mark.asyncio
async def test_live_unmined_sale_is_not_sent_twice():
    wallet = Wallet()
    engine = live(wallet)
    await open_one(engine)
    wallet.answers = [ExecutionResult(pending=True, tx_hash='0xhash', deadline_ts=9e9)]
    wallet.settled = ExecutionResult(pending=True, tx_hash='0xhash', deadline_ts=9e9)
    await set_price(engine, 0.0125, passes=4)
    assert len(wallet.orders) == 2
    wallet.settled = ExecutionResult(True, tx_hash='0xhash', token_amount=1, native_amount=0.004)
    await set_price(engine, 0.0125)
    assert not engine.active_positions and len(wallet.orders) == 2


@pytest.mark.asyncio
async def test_live_manual_close_waits_for_the_sale_in_flight():
    wallet = Wallet()
    engine = live(wallet)
    position = await open_one(engine)
    wallet.answers = [ExecutionResult(pending=True, tx_hash='0xhash', deadline_ts=9e9)]
    await set_price(engine, 0.0125)
    assert position['metadata']['exit_tx']['record'] == {'kind': 'swap'}
    assert not await engine.close_position(TOKEN)
    assert len(wallet.orders) == 2


@pytest.mark.asyncio
async def test_live_sale_goes_on_once_its_stuck_approval_is_mined():
    wallet = Wallet()

    async def execute(order, hook):
        await hook('0xapprove', 9e9, {'kind': 'approval'})
        return ExecutionResult(error='approval not mined yet', approval_pending=True)
    engine = live(wallet)
    position = await open_one(engine)
    real, wallet.execute, gas = wallet.execute, execute, [None, 1e-5]

    async def settle_approval(record, hook):
        return gas.pop(0)
    wallet.settle_approval = settle_approval
    await set_price(engine, 0.0125)
    assert position['metadata']['approval_tx']['tx_hash'] == '0xapprove'
    wallet.execute = real
    await set_price(engine, 0.01)     # still unmined
    assert engine.active_positions and len(wallet.orders) == 1
    await set_price(engine, 0.01)     # mined: the decision to sell stands
    row = engine.db.rows[position['trade_id']]
    assert row['status'] == 'closed' and row['gas_fee'] == pytest.approx(4e-5 * 3000)


@pytest.mark.asyncio
async def test_live_needs_a_v2_native_pool():
    pair = engine_module.TradingBotEngine._live_unsupported
    good = {'chain': 'base', 'quote_address': CHAINS['base'].wrapped_native, 'labels': ['v2']}
    assert pair(good) is None
    assert pair({**good, 'labels': ['v3']}) and pair({**good, 'quote_address': TOKEN})
    assert pair({**good, 'chain': 'solana'})


@pytest.mark.asyncio
async def test_live_operator_closes_while_paused(tmp_path):
    wallet = Wallet()
    engine = live(wallet)
    position = await open_one(engine)
    (tmp_path / 'logs' / '.pause_dex').write_text('')
    row = engine.db.rows[position['trade_id']]
    flag = tmp_path / 'logs' / '.close_dex_1'
    flag.write_text('')
    await engine._process_close_flag(flag)
    await settle_tasks(engine)
    assert row['status'] == 'closed' and len(wallet.orders) == 2 and not flag.exists()


@pytest.mark.asyncio
async def test_live_gate_refuses_entries_but_never_exits(monkeypatch):
    wallet = Wallet()
    monkeypatch.setattr(engine_module, 'entries_allowed', gate(False, 'edge verdict NEGATIVE'))
    engine = live(wallet)
    await engine._discover_once()
    assert not wallet.orders and not engine.active_positions

    monkeypatch.setattr(engine_module, 'entries_allowed', gate(True))
    engine = live(wallet)
    await open_one(engine)
    monkeypatch.setattr(engine_module, 'entries_allowed', gate(False))
    await set_price(engine, 0.0125)
    assert not engine.active_positions and len(wallet.orders) == 2


@pytest.mark.asyncio
async def test_live_sale_of_a_taxed_token_allows_for_the_tax():
    wallet = Wallet()
    engine = live(wallet)
    position = await open_one(engine)
    position['sell_tax'] = 0.04
    await set_price(engine, 0.0125)
    assert wallet.orders[1].slippage >= 0.05 + 0.04


# ---- process behaviour --------------------------------------------------

@pytest.mark.asyncio
async def test_run_ends_on_stop_and_raises_when_a_loop_dies():
    engine = make()
    task = asyncio.create_task(engine.run())
    await asyncio.sleep(0.1)
    await engine.stop()
    await asyncio.wait_for(task, 2)

    broken = make()

    async def boom():
        raise KeyError('bug')

    broken._monitor_loop = boom
    with pytest.raises(KeyError):
        await asyncio.wait_for(broken.run(), 2)


@pytest.mark.asyncio
@pytest.mark.skipif('DEX_TEST_DSN' not in os.environ, reason='needs a migrated database')
async def test_against_the_real_schema(monkeypatch):
    import asyncpg

    from data.storage.database import DatabaseManager
    db = DatabaseManager({})
    db.pool = await asyncpg.create_pool(os.environ['DEX_TEST_DSN'], min_size=1, max_size=3)
    db.is_connected = True
    engine = make(db=db)
    await engine.initialize()
    position = await open_one(engine)
    await engine._persist_mark(position)
    second = make(db=db)
    await second.initialize()
    assert position['key'] in second.active_positions
    await set_price(second, 0.0125)
    async with db.pool.acquire() as conn:
        row = await conn.fetchrow('SELECT * FROM trades WHERE trade_id = $1', position['trade_id'])
    assert row['status'] == 'closed' and float(row['profit_loss']) > 0
    assert json.loads(row['metadata'])['close_reason'] == 'take_profit'
    third = make(db=db)
    await third.initialize()
    assert third.portfolio_manager.realised == pytest.approx(float(row['profit_loss']), abs=1e-6)
    assert 'max_round_trip_cost_pct' in third.knobs
    await db.pool.close()
