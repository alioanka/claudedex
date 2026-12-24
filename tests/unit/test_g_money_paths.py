"""Ways real money could get lost: exits stuck behind the database, orders whose
answer was lost, wrong prices behind an order size. Fakes only, no network."""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest
import requests
from eth_account import Account

import modules.ai_analysis.core.sentiment_engine as se
from core import allocation_guard
from core.allocation_guard import AllocationGuard
from modules.copy_trading import executor as copy_executor
from modules.copy_trading.executor import CopyTradeExecutor, Fill
from modules.futures_trading.exchanges.perp_client import OrderRejected, surely_not_sent
from modules.polymarket.executor import PolymarketExecutor
from trading.executors.base_executor import TradeOrder
from tests.unit import test_dex_tx_replacement as chain_tests
from tests.unit import test_g_advisor_polymarket as poly
from tests.unit import test_g_arbcopy_copy as copying
from tests.unit import test_g_dex_pipeline as dex
from tests.unit import test_g_futures_ai as ai
from tests.unit import test_g_futures_engine as futures
from tests.unit import test_g_solana_engine as solana
from tests.unit import test_g_solana_sniper as sniper

SOL = 10 ** 9


class Crash(BaseException):
    """The process dies here."""


pool, copy_engine = copying.pool, copying.engine
clob = poly.live
solana_engine, sniper_engine = solana.engine, sniper.engine


# ---- DEX --------------------------------------------------------------------

@pytest.fixture
def dex_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', False)
    monkeypatch.setattr('core.dry_run._REPO_LOGS', tmp_path / 'logs')
    monkeypatch.setattr(dex.engine_module, 'entries_allowed', dex.gate(True))
    (tmp_path / 'logs').mkdir()


@pytest.mark.parametrize('blind', [False, True])
async def test_dex_sells_a_real_position_while_the_database_is_down(dex_env, blind):
    wallet = dex.Wallet()
    engine = dex.live(wallet)
    position = await dex.open_one(engine)
    engine.db.fail = True
    position['persisted_at'] = -1e9
    if blind:
        position['last_price_at'] = time.monotonic() - 86_400
        engine._accept_quote = lambda *_: False
        engine.dex_collector.price_feed_up = lambda: False
    else:
        engine.dex_collector.pairs[dex.PAIR] = dex.raw_pair(0.004)
        await engine._monitor_once()
    await engine._monitor_once()
    for _ in range(20):
        await asyncio.sleep(0)
    assert [o.side for o in wallet.orders] == ['buy', 'sell']
    engine.db.fail = False   # the sale is booked once the database is back
    await dex.settle_tasks(engine)
    assert engine.db.rows[position['trade_id']]['status'] == 'closed'


async def test_dex_buy_with_a_wrong_native_price_is_not_sent(dex_env, monkeypatch):
    chain_tests.Clock(monkeypatch)
    chain = chain_tests.Chain()   # quotes 5 tokens for whatever goes in
    result = await chain_tests.wallet(chain).execute(
        TradeOrder(**chain_tests.BUY, token_amount=2.0), chain_tests.Saved())
    assert not result.success and 'implausibly' in result.error and not chain.sent


# ---- Solana and sniper --------------------------------------------------------

async def test_a_late_buy_waits_for_the_sol_price_instead_of_losing_its_stop(
        solana_engine):
    position = solana.held(solana_engine, simulated=False)
    position.amount_raw = 0
    position.metadata['pending'] = {'side': 'buy', 'signature': 'SIG', 'raw': SOL, 'at': time.time(),
                                    'reason': '', 'fraction': 1.0}
    solana_engine.rpc.status = 'confirmed'
    solana_engine.rpc.outcome = SimpleNamespace(
        fee_lamports=5000, sol_delta_lamports=-SOL, token_deltas={solana.MINT: 10 ** 10})
    solana_engine.sol_price_usd = 0.0
    await solana_engine._resolve_pending(solana.MINT)
    assert position.metadata['pending']
    solana_engine.sol_price_usd = 100.0
    await solana_engine._resolve_pending(solana.MINT)
    assert 'pending' not in position.metadata and position.entry_price > 0


async def test_a_late_snipe_waits_for_the_sol_price(sniper_engine):
    sniper_live = sniper_engine
    sniper_live.dry_run, sniper_live.wallet = False, 'wallet'

    async def saved(_snipe):
        return True
    sniper_live._save = saved
    sniper_live.cfg['sniper_live_enabled'] = True
    sniper_live.set_risk_manager(sniper.Risk())
    sniper_live.jupiter.next_swap = sniper.SwapResult('unknown', 'sig')
    snipe = await sniper.buy(sniper_live)
    sniper_live.rpc.status = 'confirmed'
    sniper_live.rpc.outcome = SimpleNamespace(
        fee_lamports=5000, sol_delta_lamports=-52_000_000, token_deltas={sniper.MINT: 49_000_000})
    price, sniper_live.sol_price = sniper_live.sol_price, 0.0
    await sniper_live._resolve_pending(sniper.MINT)
    assert snipe.meta['pending']
    sniper_live.sol_price = price
    await sniper_live._resolve_pending(sniper.MINT)
    assert 'pending' not in snipe.meta and snipe.entry_price > 0


# ---- copy trading: the answer to a broadcast is lost ------------------------------

class CopyChain(chain_tests.Chain):
    def __init__(self, answer=None):
        super().__init__()
        self.answer = answer

    account = Account

    @staticmethod
    def to_checksum_address(address):
        from web3 import Web3
        return Web3.to_checksum_address(address)

    def _functions(self, address):
        functions = super()._functions(address)

        def swap(*_):
            call = chain_tests.Call(self, address)
            call.build_transaction = lambda fields: {
                **{k: v for k, v in fields.items() if k != 'from'},
                'to': address, 'data': '0x01', 'gasPrice': 10 ** 10, 'chainId': 1}
            return call
        functions.swapExactETHForTokensSupportingFeeOnTransferTokens = swap
        functions.swapExactTokensForETHSupportingFeeOnTransferTokens = swap
        return functions

    def send_raw_transaction(self, raw):
        super().send_raw_transaction(raw)
        if self.answer:
            raise self.answer

    def wait_for_transaction_receipt(self, tx_hash, timeout):
        raise TimeoutError


def evm_executor(chain, monkeypatch):
    executor = CopyTradeExecutor(False)
    executor.evm_wallet, executor._evm_private_key = chain_tests.WALLET, chain_tests.KEY
    executor.price_fetcher = copying._Prices()
    monkeypatch.setattr(executor, 'is_simulated', lambda c: False)
    monkeypatch.setattr(copy_executor, 'is_global_kill_switch', lambda: False)

    async def evm(name, work, priority=None):
        return await asyncio.to_thread(work, chain)

    async def fine(*_a, **_k):
        return None
    executor._evm, executor._thin_pool, executor._refuse_live_buy = evm, fine, fine
    return executor


def http_error(status):
    return requests.HTTPError(response=SimpleNamespace(status_code=status))


@pytest.mark.parametrize('answer,may_be_out', [
    (requests.Timeout(), True), (requests.ConnectionError(), True), (http_error(502), True),
    (http_error(429), False), (ValueError({'code': -32000, 'message': 'insufficient funds'}), False)])
@pytest.mark.parametrize('side', ['buy', 'sell'])
async def test_a_copy_order_whose_answer_was_lost_stays_known(monkeypatch, answer, may_be_out, side):
    chain, hashes = CopyChain(answer), []
    chain.allowance = 10 ** 30
    executor = evm_executor(chain, monkeypatch)

    async def on_send(tx_hash):
        assert not chain.sent, 'stored before it leaves'
        hashes.append(tx_hash)
    if side == 'buy':
        fill = await executor.buy('ethereum', chain_tests.TOKEN, 10.0, 18, 500, simulated=False, on_send=on_send)
    else:
        fill = await executor.sell('ethereum', chain_tests.TOKEN, 5.0, 18, 500, False, on_send)
    assert hashes == [chain.sent[0]['hash']]
    assert fill.pending is may_be_out
    assert fill.tx_hash == (hashes[0] if may_be_out else None)


@pytest.mark.parametrize('chain_name', ['ethereum', 'solana'])
async def test_a_copy_buy_needs_its_hash_stored_but_a_sale_does_not(monkeypatch, chain_name):
    chain = CopyChain(requests.Timeout())
    chain.allowance = 10 ** 30
    executor, sent = evm_executor(chain, monkeypatch), chain.sent
    if chain_name == 'solana':
        sent = []

        class Answer:
            status = 200

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return False

            async def json(self, content_type=None):
                return {'swapTransaction': 'x'}

        async def quote(*_a, **_k):
            return {'outAmount': str(10 ** 12)}

        async def free(**_k):
            return None

        async def broadcast(wire, signature):
            sent.append(signature)
            return 'unknown'

        async def balance(*_a):
            return 5 * 10 ** 18
        executor.session = SimpleNamespace(post=lambda *a, **k: Answer())
        executor._jupiter = SimpleNamespace(acquire=free)
        executor._jupiter_quote, executor._broadcast_solana = quote, broadcast
        executor.sign_solana, executor.token_balance = lambda _: ('wire', 'sig'), balance

    async def database_down(_):
        raise ConnectionError
    token = copying.TOKEN if chain_name == 'solana' else chain_tests.TOKEN
    fill = await executor.buy(chain_name, token, 10.0, 18, 500, simulated=False, on_send=database_down)
    assert not fill.success and not fill.pending and not sent
    fill = await executor.sell(chain_name, token, 5.0, 18, 500, False, database_down)
    assert fill.pending and len(sent) == 1


async def test_a_crash_after_the_broadcast_leaves_the_hash_in_the_row(copy_engine, pool):
    """Neither the buy nor the sale may be sent again or forgotten."""
    fake = copy_engine.executor
    fake.simulated = False

    async def crash(*_a, on_send=None, **_k):
        await (on_send or _a[-1])('0xout')
        raise Crash
    fake.buy = crash
    with pytest.raises(Crash):
        await copy_engine._mirror(copying._trade('buy', 'b1'), True)
    row, = await copying._rows(pool)
    assert row['status'] == 'pending' and json.loads(row['metadata'])['entry_tx'] == '0xout'
    fake.state = 'confirmed'
    await copy_engine._settle_pending_entries()
    assert (await copying._rows(pool))[0]['status'] == 'open'

    position, = await copy_engine.store.open_positions()
    await copy_engine.store.request_exit(position, 'manual')
    sell, fake.sell = fake.sell, crash
    with pytest.raises(Crash):
        await copy_engine._process_exits()
    fake.sell = sell
    await copy_engine._process_exits()
    assert not fake.sells and (await copying._rows(pool))[0]['status'] == 'closed'


async def test_a_refused_sale_is_retried_and_not_looked_up(copy_engine, pool):
    fake = copy_engine.executor
    fake.simulated = False
    await copy_engine._mirror(copying._trade('buy', 'b1'), True)
    position, = await copy_engine.store.open_positions()
    await copy_engine.store.request_exit(position, 'manual')

    async def refused(*args, **_k):
        await args[-1]('0xrefused')
        return Fill(False, False, error='insufficient funds')
    fake.sell = refused
    await copy_engine._process_exits()
    position, = await copy_engine.store.open_positions()
    assert 'tx' not in position.exit and position.exit['attempts'] == 1


# ---- perpetuals: futures and AI ------------------------------------------------------

@pytest.fixture
def no_flags(monkeypatch, tmp_path):
    monkeypatch.setenv('DRY_RUN', 'true')
    monkeypatch.chdir(tmp_path)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, 'sleep', lambda s: real_sleep(0))
    monkeypatch.setattr(se, 'is_global_kill_switch', lambda: False)
    monkeypatch.setattr(se, 'is_module_paused', lambda m: False)


def test_only_an_answer_from_the_exchange_proves_an_order_was_not_taken():
    import ccxt
    assert surely_not_sent(OrderRejected('x')) and surely_not_sent(ccxt.InsufficientFunds('x'))
    for lost in (TimeoutError(), ccxt.RequestTimeout('x'), ccxt.ExchangeNotAvailable('x')):
        assert not surely_not_sent(lost)


def fills_late(exchange, pair):
    """The order times out, is not on the account yet, and fills afterwards."""
    exchange.order_error = TimeoutError()

    def fill():
        exchange.account[pair] = {
            'symbol': pair, 'side': 'LONG', 'size': 1.0, 'entry_price': 100.0, 'mark_price': 100.0,
            'leverage': 1, 'liquidation_price': None, 'margin_type': 'ISOLATED'}
    return fill


async def test_a_futures_order_that_fills_after_its_timeout_gets_a_stop(no_flags, monkeypatch):
    engine, exchange = futures.make_engine(monkeypatch, live=True)
    late = fills_late(exchange, futures.SYM)
    assert not await engine._open_position(futures.SYM, futures.TradeSide.LONG, futures.signal())
    late()
    await engine._reconcile()
    assert engine.active_positions[futures.SYM].is_open and exchange.stops[futures.SYM]


async def test_an_ai_order_that_fills_after_its_timeout_gets_a_stop(no_flags, monkeypatch):
    e = ai.make(live=True, monkeypatch=monkeypatch, ai_symbols=('BTC',))
    late = fills_late(e.exchange, 'BTC/USDT')
    assert await e._act_on(ai.verdict()) == 0
    late()
    await e._reconcile()
    assert next(iter(e.active_positions.values())).is_open and e.exchange.stops['BTC/USDT']


async def test_live_futures_entries_ask_the_allocation_guard(no_flags, monkeypatch):
    engine, exchange = futures.make_engine(monkeypatch, live=True)
    asked = []

    async def refuse(module, usd):
        asked.append((module, usd))
        return False, 'global_total_cap_usd exceeded'
    engine.allocation_guard = SimpleNamespace(check=refuse)
    assert not await engine._open_position(futures.SYM, futures.TradeSide.LONG, futures.signal())
    assert asked[0][0] == 'futures' and asked[0][1] > 0 and not exchange.account
    # Without a database the real guard cannot count, and refuses.
    engine.allocation_guard = AllocationGuard(None, dry_run=False)
    assert not await engine._open_position(futures.SYM, futures.TradeSide.LONG, futures.signal())


async def test_a_position_on_the_previous_exchange_is_not_booked_as_closed(no_flags, monkeypatch):
    engine, exchange = futures.make_engine(monkeypatch, live=True)
    now = futures.fe.utcnow()
    row = {'id': 'x', 'symbol': futures.SYM, 'side': 'long', 'entry_price': 100.0, 'current_price': 100.0,
           'size': 1.0, 'leverage': 1, 'stop_loss': 90.0, 'is_simulated': False, 'exchange': 'bybit',
           'network': 'mainnet', 'opened_at': now, 'metadata': {'state': 'open'}}

    class Db(futures.Rows):
        async def execute(self, *_):
            return None
    engine.db_pool = Db([row])
    await engine._load_positions()
    for _ in range(3):
        await engine._reconcile()
    assert not engine.active_positions and not engine._unsaved
    assert not await engine._open_position(futures.SYM, futures.TradeSide.LONG, futures.signal())
    row['exchange'] = engine.exchange
    engine._stranded.clear()
    await engine._load_positions()
    assert futures.SYM in engine.active_positions


async def test_an_ai_close_that_could_not_be_booked_is_booked_later(no_flags, monkeypatch):
    e = ai.make(live=True, monkeypatch=monkeypatch, ai_symbols=('BTC', 'ETH'), ai_max_positions_per_signal=0,
                take_profit_pct=5.0)
    assert await e._act_on(ai.verdict()) == 2
    e.exchange.price, e.db_pool.fail_on = 110.0, "status = 'closed'"
    await e._monitor_once()
    # Both were sold although the first could not be written.
    assert not e.exchange.account and len(e.active_positions) == 2
    e.db_pool.fail_on = None
    await e._reconcile()
    await e._reconcile()
    assert not e.active_positions and not e.db_pool.matching("status = 'cancelled'")
    assert len(e.db_pool.matching("SET status = 'closed'")) == 2


# ---- polymarket ------------------------------------------------------------------------

def test_a_live_pair_is_on_record_before_its_first_order(clob):
    e = clob({('1y', 'BUY'): 'matched', ('1n', 'BUY'): 'matched'})
    post, seen = e._clob_client.post_order, []

    def watched(order, order_type):
        seen.append([r['status'] for r in e.rows])
        return post(order, order_type)
    e._clob_client.post_order = watched
    assert poly.run(e)['status'] == 'live_filled'
    assert seen == [['live_pending'], ['live_pending']]
    assert [r['status'] for r in e.rows] == ['live_filled']


def test_a_live_pair_is_refused_without_record_or_budget(clob):
    e = clob({})

    async def lost(**_):
        return None
    e._record_trade = lost
    assert poly.run(e)['skip_reason'] == 'intent_not_recorded'
    e = clob({})
    e.allocation_guard = PolymarketExecutor(None, {}).allocation_guard   # the real one, no database
    assert poly.run(e)['skip_reason'] == 'allocation_guard'
    assert not e._clob_client.posted


# ---- allocation guard ---------------------------------------------------------------------

async def test_a_copy_buy_in_flight_counts_but_the_one_being_checked_does_not(copy_engine, pool, monkeypatch):
    monkeypatch.setattr(allocation_guard, '_DIRECTIONAL',
                        {'copy_trading': allocation_guard._DIRECTIONAL['copy_trading']})
    trade_id = await copy_engine.store.create_pending(copying._trade('buy', 'b1'), 8.0, False, {})
    async with pool.acquire() as conn:
        assert await allocation_guard.get_all_committed(conn) == {'copy_trading': 0}
        await copy_engine.store.save_entry_tx(trade_id, '0xout')
        assert await allocation_guard.get_all_committed(conn) == {'copy_trading': 8}


# ---- the live gate where a module has no check of its own --------------------------------

@pytest.mark.parametrize('answer', [(False, 'edge unproven'), RuntimeError('unreadable')])
async def test_risk_manager_refuses_when_the_live_gate_does(monkeypatch, answer):
    """Copy trading, arbitrage and AI reach the live gate only through here."""
    from core import risk_manager
    from tests.unit.test_risk_manager import manager

    async def closed(module, live):
        if isinstance(answer, Exception):
            raise answer
        return answer
    rm = manager()
    assert (await rm.validate_trade('BTC/USDT', 5.0))[0]
    monkeypatch.setattr(risk_manager, 'entries_allowed', closed)
    assert not (await rm.validate_trade('BTC/USDT', 5.0))[0]


async def test_futures_refuses_when_the_live_gate_does(no_flags, monkeypatch):
    engine, exchange = futures.make_engine(monkeypatch, live=True)

    async def closed(module, live):
        return False, 'edge unproven'
    monkeypatch.setattr(futures.fe, 'entries_allowed', closed)
    assert not await engine._open_position(futures.SYM, futures.TradeSide.LONG, futures.signal())
    assert not exchange.account
