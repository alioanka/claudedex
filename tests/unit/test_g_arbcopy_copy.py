"""Copy trading: reading leader trades, mirroring, exits, scoring, discovery."""
import asyncio
import base64
import json
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import asyncpg
import pytest
from solders.hash import Hash
from solders.keypair import Keypair
from solders.message import MessageV0
from solders.transaction import VersionedTransaction

from modules.copy_trading import copy_engine as ce
from modules.copy_trading import executor as ex
from modules.copy_trading.chains import WSOL_MINT
from modules.copy_trading.copy_settings import parse_settings
from modules.copy_trading.discovery_v3 import parse_helius_swaps
from modules.copy_trading.executor import CopyTradeExecutor, Fill, NoRoute
from modules.copy_trading.leader_scorer import score_leader
from modules.copy_trading.leader_tx import LeaderTrade, parse_evm_trades, parse_solana_trades

MIGRATIONS = Path(__file__).parents[2] / 'migrations'
SCHEMA = ('002_add_config_tables', '009_add_arbitrage_copytrading_tables', '024_copy_leader_scores',
          '026_copy_slippage_and_probation', '092_copy_leader_lifecycle',
          '135_copy_v3_discovery_shadow_sim', '141_copy_discovery_helius_quota',
          '159_copy_trading_exits_and_sources', '159_copy_trading_exits_and_sources')
LEADER = 'Leader1111111111111111111111111111111111111'
POOL = 'Poo11111111111111111111111111111111111111111'
TOKEN = 'Token11111111111111111111111111111111111111'
USDC = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v'


# ---- reading leader trades ------------------------------------------------

def _row(owner, mint, amount, decimals=6):
    return {'owner': owner, 'mint': mint,
            'uiTokenAmount': {'amount': str(int(amount * 10 ** decimals)), 'decimals': decimals}}


def _solana_tx(pre_tokens, post_tokens, sol_before, sol_after, *, payer=LEADER, fee=5000):
    keys = [payer, LEADER, POOL] if payer != LEADER else [LEADER, POOL]
    index = keys.index(LEADER)
    pre, post = [10 ** 9] * len(keys), [10 ** 9] * len(keys)
    pre[index], post[index] = int(sol_before * 1e9), int(sol_after * 1e9)
    return {'blockTime': int(time.time()),
            'transaction': {'signatures': ['sig1'],
                            'message': {'accountKeys': [{'pubkey': k} for k in keys]}},
            'meta': {'err': None, 'fee': fee, 'preBalances': pre, 'postBalances': post,
                     'preTokenBalances': pre_tokens, 'postTokenBalances': post_tokens}}


def test_solana_buy_ignores_the_pools_opposite_delta():
    tx = _solana_tx([_row(POOL, TOKEN, 1000)], [_row(POOL, TOKEN, 900), _row(LEADER, TOKEN, 100)],
                    5.0, 4.0 - 5000 / 1e9)
    trade, = parse_solana_trades(tx, LEADER)
    assert (trade.side, trade.token, trade.amount) == ('buy', TOKEN, 100)
    assert trade.native_amount == pytest.approx(1.0)
    assert trade.price_usd(200.0) == pytest.approx(2.0)


def test_solana_reads_the_leaders_own_sol_balance_when_someone_else_pays_the_fee():
    tx = _solana_tx([_row(LEADER, TOKEN, 100)], [_row(LEADER, TOKEN, 75)], 1.0, 1.5, payer=TOKEN)
    trade, = parse_solana_trades(tx, LEADER)
    assert trade.side == 'sell' and trade.sold_fraction == pytest.approx(0.25)
    assert trade.native_amount == pytest.approx(0.5)


def test_solana_transfer_and_liquidity_moves_are_not_trades():
    received = _solana_tx([], [_row(LEADER, TOKEN, 100)], 5.0, 5.0)
    assert parse_solana_trades(received, LEADER) == []
    liquidity = _solana_tx([_row(LEADER, TOKEN, 10), _row(LEADER, POOL, 10)], [], 5.0, 5.0)
    assert parse_solana_trades(liquidity, LEADER) == []


def test_evm_sell_names_the_token_and_not_weth():
    me, token = '0x' + 'a' * 40, '0x' + 'b' * 40
    tx = {'hash': '0x1', 'from': me, 'isError': '0', 'value': '0', 'timeStamp': '1700000000',
          'input': '0x18cbafe5' + '0' * 64}
    rows = [{'contractAddress': token, 'tokenDecimal': '18', 'value': str(5 * 10 ** 18),
             'from': me, 'to': '0x' + 'c' * 40}]
    assert parse_evm_trades('ethereum', me, tx, rows) == []
    trade, = parse_evm_trades('ethereum', me, tx, rows, [{'to': me, 'value': str(10 ** 18)}])
    assert (trade.side, trade.token, trade.native_amount) == ('sell', token, 1.0)
    assert parse_evm_trades('ethereum', me, {**tx, 'isError': '1'}, rows) == []


# ---- executor -------------------------------------------------------------

def test_signed_v0_transaction_verifies():
    executor, keypair = CopyTradeExecutor(True), Keypair()
    executor._solana_keypair = keypair
    message = MessageV0.try_compile(keypair.pubkey(), [], [], Hash.default())
    unsigned = VersionedTransaction.populate(message, [Keypair().sign_message(b'x')])
    wire, signature = executor.sign_solana(base64.b64encode(bytes(unsigned)).decode())
    signed = VersionedTransaction.from_bytes(base64.b64decode(wire))
    assert signed.verify_with_results() == [True]
    assert signature == str(signed.signatures[0])


class _Prices:
    def __init__(self, native=100.0, tokens=None, complete=True):
        self.native, self.tokens, self.complete = native, tokens or {}, complete

    async def native_usd(self, chain):
        return self.native

    async def token_prices(self, chain, tokens):
        return {t: self.tokens[t] for t in tokens if t in self.tokens}

    async def token_markets(self, chain, tokens):
        return await self.token_prices(chain, tokens), self.complete


async def test_paper_fill_uses_the_quote_and_charges_fees():
    executor = CopyTradeExecutor(True)
    executor.price_fetcher = _Prices()

    async def quote(*_a, **_k):
        return {'outAmount': str(50 * 10 ** 6), 'priceImpactPct': '0.001'}
    executor._jupiter_quote = quote
    fill = await executor.buy('solana', TOKEN, 10.0, 6, 100)
    assert fill.success and fill.simulated and fill.tokens == 50
    assert fill.value_usd == pytest.approx(10.02)
    late = await executor.buy('solana', TOKEN, 10.0, 6, 100, max_price=0.15)
    assert not late.success and 'ran away' in late.error


async def test_paper_fill_never_invents_a_price():
    executor = CopyTradeExecutor(True)

    async def no_route(*_a, **_k):
        raise NoRoute('none')

    async def offline(*_a, **_k):
        raise OSError
    executor._jupiter_quote = offline
    executor.price_fetcher = _Prices(native=None)
    assert not (await executor.buy('solana', TOKEN, 10.0, 6, 100)).success
    executor.price_fetcher = _Prices(complete=False)
    fill = await executor.sell('solana', TOKEN, 50, 6, 300, simulated=True)
    assert not fill.success and not fill.no_market   # an outage is not a dead token
    executor._jupiter_quote = no_route
    executor.price_fetcher = _Prices()
    assert (await executor.sell('solana', TOKEN, 50, 6, 300, simulated=True)).no_market


async def test_paper_engine_cannot_close_a_real_position():
    executor = CopyTradeExecutor(True)
    fill = await executor.sell('solana', TOKEN, 50, 6, 300, simulated=False)
    assert not fill.success and 'blocked' in fill.error


async def test_a_pause_stops_buys_but_not_the_sale_of_a_real_position(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path('logs').mkdir()
    Path('logs/.pause_copy_trading').touch()
    executor = CopyTradeExecutor(False)
    executor.price_fetcher = _Prices()
    asked, held = [], [500 * 10 ** 6]

    async def balance(*_a):
        return held[0]

    async def send(_token, _out, raw, *_a, **_k):
        asked.append(raw)
        return Fill(True, False, 'px')
    executor.token_balance, executor._live_solana = balance, send
    assert (await executor.sell('solana', TOKEN, 50, 6, 300, simulated=False)).success
    held[0] = int(50.2 * 10 ** 6)
    await executor.sell('solana', TOKEN, 50, 6, 300, simulated=False)
    # Not the owner's other 450 tokens, but our own dust goes along.
    assert asked == [50 * 10 ** 6, held[0]]
    assert executor.is_simulated('solana')
    with pytest.raises(RuntimeError, match='blocked'):
        executor._send_evm(None, 'ethereum', {}, True)


async def test_a_live_buy_that_gets_paused_is_never_filled_on_paper(monkeypatch):
    executor = CopyTradeExecutor(False)
    executor.price_fetcher = _Prices()
    monkeypatch.setattr(executor, 'is_simulated', lambda chain: True)
    fill = await executor.buy('solana', TOKEN, 10.0, 6, 100, simulated=False)
    assert not fill.success and not fill.simulated


async def test_live_evm_order_without_a_usable_quote_is_not_sent(monkeypatch):
    executor = CopyTradeExecutor(False)
    executor.price_fetcher, executor.evm_wallet = _Prices(), '0x' + 'a' * 40
    monkeypatch.setattr(executor, 'is_simulated', lambda chain: False)
    sent = []

    async def evm(chain, work, priority=None):
        sent.append(work)

    async def balance(*_a, **_k):
        return 10 ** 18
    executor._evm, executor.token_balance = evm, balance
    for quote in (0, 1):
        async def expected(*_a, _q=quote):
            return _q
        executor._evm_quote = expected
        fill = await executor.sell('ethereum', '0x' + 'b' * 40, 1.0, 18, 1000, simulated=False)
        assert not fill.success and fill.error == 'quote too small'
    assert not sent


def test_exit_slippage_widens_but_stays_bounded():
    solana = [ex.solana_slippage_ladder(300, n) for n in range(6)]
    assert solana == [300, 600, 1200, 2400, 4800, 5000]
    assert ex.evm_slippage_ladder(10, 0) == 10 and ex.evm_slippage_ladder(10, 9) < 50


async def test_live_buy_fails_closed_without_risk_manager(monkeypatch):
    executor = CopyTradeExecutor(False)
    executor.price_fetcher, executor._solana_keypair = _Prices(), Keypair()
    monkeypatch.setattr(executor, 'is_simulated', lambda chain: False)
    fill = await executor.buy('solana', TOKEN, 10.0, 6, 100)
    assert not fill.success and 'fail-closed' in fill.error


# ---- engine against Postgres ----------------------------------------------

@pytest.fixture
async def pool():
    creds = dict(host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "5432")),
                 user=os.getenv("DB_USER", "bot_user"), password=os.getenv("DB_PASSWORD", ""))
    name = f"t_{uuid.uuid4().hex[:12]}"
    try:
        admin = await asyncpg.connect(**creds, database="postgres", timeout=3)
        await admin.execute(f'CREATE DATABASE "{name}"')
    except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as e:
        pytest.skip(f"no usable Postgres: {e}")
    try:
        async with asyncpg.create_pool(**creds, database=name, min_size=1, max_size=4) as p:
            await p.execute("CREATE TABLE users (id serial PRIMARY KEY)")
            for migration in SCHEMA:
                await p.execute((MIGRATIONS / f'{migration}.sql').read_text())
            yield p
    finally:
        await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
        await admin.close()


class _Executor:
    """Fills at a price the test sets; records what it was asked."""
    risk_manager = None

    def __init__(self):
        self.price_fetcher = _Prices(native=100.0, tokens={TOKEN: 1.0})
        self.simulated, self.buys, self.sells, self.next_sell = True, [], [], []
        self.state = 'unknown'

    def is_simulated(self, chain):
        return self.simulated

    async def network_fee(self, chain):
        return 0.0002

    async def buy(self, chain, token, usd, decimals, slippage_bps, max_price=None, simulated=None,
                  on_send=None):
        self.buys.append((token, usd))
        return Fill(True, self.simulated, f'tx{len(self.buys)}', usd, usd / 100, 0.0, 100.0)

    async def sell(self, chain, token, tokens, decimals, slippage_bps, simulated, on_send=None):
        self.sells.append((tokens, slippage_bps))
        if self.next_sell:
            return self.next_sell.pop(0)
        return Fill(True, simulated, f'sx{len(self.sells)}', tokens, 1.5 * tokens / 100, 0.0, 100.0)

    async def transaction_state(self, chain, tx_hash):
        return self.state

    async def measure(self, chain, tx_hash, token, is_buy, native_price=None):
        return Fill(True, False, tx_hash, 5.0, 0.05, 0.0, 100.0)


@pytest.fixture
async def engine(pool, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'logs').mkdir()
    e = ce.CopyTradingEngine({}, pool)
    e.executor = _Executor()
    e.settings.max_copy_amount = 8.0
    e.settings.copy_wallet_cooldown_s = 300
    return e


def _trade(side, tx, *, fraction=None, token=TOKEN, wallet=LEADER, ago=0.0):
    return LeaderTrade('solana', wallet, tx, side, token, 100.0, 6, 1.0, 0.0, fraction,
                       time.time() - ago)


async def _rows(pool):
    return await pool.fetch("SELECT * FROM copytrading_trades ORDER BY entry_timestamp, created_at")


async def test_round_trip_books_money_actually_exchanged(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    await engine._mirror(_trade('sell', 's1', fraction=1.0), True)   # cooldown must not matter
    row, = await _rows(pool)
    assert row['status'] == 'closed' and row['is_simulated']
    assert float(row['entry_usd']) == pytest.approx(8.0)
    assert float(row['exit_usd']) == pytest.approx(12.0)
    assert float(row['profit_loss']) == pytest.approx(4.0)
    assert float(row['profit_loss_pct']) == pytest.approx(50.0)
    observed = await pool.fetch("SELECT side, leader_fill_price_usd FROM copy_slippage_observations")
    assert {o['side'] for o in observed} == {'buy', 'sell'}


async def test_the_same_signal_is_copied_once_even_after_a_restart(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    engine._last_copy.clear()
    await engine._mirror(_trade('buy', 'b1'), True)
    assert len(engine.executor.buys) == 1
    assert engine.get_replay_decisions()[-1]['reason'] == 'already_copied'


async def test_cooldown_and_position_caps_hold_under_parallel_signals(engine, pool):
    engine.max_active_positions = 1
    await asyncio.gather(*(engine._mirror(
        _trade('buy', f'b{i}', wallet=f'{LEADER[:-1]}{i}'), True) for i in range(2, 6)))
    assert len(await _rows(pool)) == 1


async def test_sell_only_touches_the_same_leaders_position(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    await engine._mirror(_trade('sell', 's1', wallet=LEADER[:-1] + '9'), True)
    row, = await _rows(pool)
    assert row['status'] == 'open'
    assert engine.get_replay_decisions()[-1]['reason'] == 'leader_sold_we_dont_hold'


async def test_partial_sell_sells_the_same_share_and_conserves_cost(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    await engine._mirror(_trade('sell', 's1', fraction=0.5), True)
    rows = {r['status']: r for r in await _rows(pool)}
    assert float(rows['open']['entry_usd']) == pytest.approx(4.0)
    assert float(rows['closed']['entry_usd']) == pytest.approx(4.0)
    assert float(rows['closed']['profit_loss']) == pytest.approx(2.0)
    assert engine.executor.sells == [(4.0, 300)]
    await engine._mirror(_trade('sell', 's1', fraction=0.5), True)
    assert len(engine.executor.sells) == 1


async def test_failed_exit_stays_open_and_is_retried_with_more_slippage(engine, pool):
    engine.executor.simulated = False
    await engine._mirror(_trade('buy', 'b1'), True)
    engine.executor.next_sell = [
        Fill(False, False, 'r1', error='reverted', fee_native=0.01, native_price=100.0),
        Fill(False, False, error='timeout')]
    await engine._mirror(_trade('sell', 's1'), True)
    row, = await _rows(pool)
    assert row['status'] == 'open'
    for _ in range(2):
        await pool.execute("UPDATE copytrading_trades SET metadata = "
                           "jsonb_set(metadata, '{exit,next_try}', '0')")
        await engine._process_exits()
    assert [s for _, s in engine.executor.sells] == [300, 600, 1200]
    row, = await _rows(pool)
    assert row['status'] == 'closed'
    assert float(row['profit_loss']) == pytest.approx(4.0 - 1.0)   # reverted gas is a cost


async def test_unconfirmed_exit_is_settled_and_never_sent_twice(engine, pool):
    engine.executor.simulated = False
    await engine._mirror(_trade('buy', 'b1'), True)
    engine.executor.next_sell = [Fill(False, False, 'px', pending=True)]
    await engine._mirror(_trade('sell', 's1'), True)
    await engine._process_exits()
    assert len(engine.executor.sells) == 1
    engine.executor.state = 'confirmed'
    await engine._process_exits()
    row, = await _rows(pool)
    assert row['status'] == 'closed' and len(engine.executor.sells) == 1
    assert float(row['exit_usd']) == pytest.approx(5.0)


async def test_unconfirmed_buy_becomes_a_position_once_it_lands(engine, pool):
    engine.executor.simulated = False

    async def buy(*_a, **_k):
        return Fill(False, False, 'px', pending=True)
    engine.executor.buy = buy
    await engine._mirror(_trade('buy', 'b1'), True)
    await engine._settle_pending_entries()
    assert (await _rows(pool))[0]['status'] == 'pending'
    engine.executor.state = 'confirmed'
    await engine._settle_pending_entries()
    row, = await _rows(pool)
    assert row['status'] == 'open' and float(row['amount']) == 5.0


async def test_leader_sale_during_an_unconfirmed_buy_closes_it_once_it_lands(engine, pool):
    engine.executor.simulated = False

    async def buy(*_a, **_k):
        return Fill(False, False, 'px', pending=True)
    engine.executor.buy = buy
    await engine._mirror(_trade('buy', 'b1'), True)
    await engine._mirror(_trade('sell', 's0', fraction=0.3), True)
    assert not (await engine.store.pending_entries())[0].exit
    await engine._mirror(_trade('sell', 's1'), True)
    engine.executor.state = 'confirmed'
    await engine._settle_pending_entries()
    await engine._process_exits()
    row, = await _rows(pool)
    assert row['status'] == 'closed' and len(engine.executor.sells) == 1


async def test_a_vanished_evm_exit_is_sent_again(engine, pool):
    engine.executor.simulated = False
    await engine._mirror(_trade('buy', 'b1'), True)
    await pool.execute("UPDATE copytrading_trades SET chain = 'ethereum'")
    position, = await engine.store.open_positions()
    await engine.store.request_exit(position, 'manual')
    engine.executor.next_sell = [Fill(False, False, '0xdead', pending=True)]
    await engine._process_exits()
    for age, sells in ((1000, 1), (1900, 2)):
        position, = await engine.store.open_positions()
        if position.exit.get('tx'):
            position.exit['sent_at'] = time.time() - age
        await engine.store.save_meta(position)
        await engine._process_exits()
        if age > 1800:      # declared dead; the retry follows after the backoff
            position, = await engine.store.open_positions()
            assert 'tx' not in position.exit
            position.exit['next_try'] = 0
            await engine.store.save_meta(position)
            await engine._process_exits()
        assert len(engine.executor.sells) == sells
    assert (await _rows(pool))[0]['status'] == 'closed'


async def test_dashboard_close_request_books_real_pnl(engine, pool, tmp_path):
    await engine._mirror(_trade('buy', 'b1'), True)
    row, = await _rows(pool)
    flag = tmp_path / 'logs' / f".close_copy_{row['trade_id']}"
    flag.touch()
    await engine._process_close_flag_files()
    await engine._process_exits()
    row, = await _rows(pool)
    assert not flag.exists() and row['status'] == 'closed' and float(row['profit_loss']) > 0
    assert json.loads(row['metadata'])['exit_reason'] == 'manual'


async def test_stop_loss_needs_two_readings_and_max_hold_closes(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    engine.executor.price_fetcher.tokens[TOKEN] = 0.3
    await engine._protective_exits()
    assert not (await engine.store.open_positions())[0].exit
    engine._last_run.clear()
    await engine._protective_exits()
    assert (await engine.store.open_positions())[0].exit['reason'] == 'stop_loss'

    engine._last_copy.clear()
    engine.executor.price_fetcher.tokens[TOKEN] = 1.0
    await engine._mirror(_trade('buy', 'b2'), True)
    await pool.execute("UPDATE copytrading_trades SET entry_timestamp = entry_timestamp "
                       "- INTERVAL '8 days' WHERE source_tx = 'b2'")
    engine._last_run.clear()
    await engine._protective_exits()
    reasons = {p.source_tx: p.exit['reason'] for p in await engine.store.open_positions() if p.exit}
    assert reasons['b2'] == 'max_hold'


async def test_open_real_positions_are_marked_for_the_loss_breaker(engine, pool):
    from modules.capital_guard.core.sources import OPEN
    await engine._mirror(_trade('buy', 'paper'), True)
    engine.executor.simulated = False
    engine._last_copy.clear()
    await engine._mirror(_trade('buy', 'real', wallet='Leader2'), True)
    real, = [p for p in await engine.store.open_positions() if not p.simulated]
    engine.settings.copy_stop_loss_pct = 0      # marks do not depend on the stop
    await engine.store.request_exit(real, 'manual')    # nor on a sale that hangs
    engine.executor.price_fetcher.tokens[TOKEN] = 0.75
    await engine._protective_exits()
    mark, = await pool.fetch(OPEN['copy_trading'])
    assert mark['pnl'] == pytest.approx(8.0 * 0.75 - 8.0)
    assert abs((datetime.now(timezone.utc) - mark['marked_at']).total_seconds()) < 5
    positions = {p.simulated: p for p in await engine.store.open_positions()}
    assert positions[False].exit['reason'] == 'manual' and 'marked_at' not in positions[True].meta


async def test_leader_without_the_token_closes_our_mirror_but_an_outage_does_not(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    await pool.execute("UPDATE copytrading_trades SET entry_timestamp = "
                       "entry_timestamp - INTERVAL '1 hour'")

    class Rpc:
        held = None

        async def held_mints(self, owner):
            if self.held is None:
                raise ce.RpcError('down')
            return self.held
    engine.executor.rpc = Rpc()
    await engine._follow_leader_exits()
    assert not (await engine.store.open_positions())[0].exit
    engine.executor.rpc.held = {'other'}
    engine._last_run.clear()
    await engine._follow_leader_exits()
    assert (await engine.store.open_positions())[0].exit['reason'] == 'leader_exited'


async def test_dead_paper_token_is_written_off_after_a_day(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    await engine.store.request_exit((await engine.store.open_positions())[0], 'max_hold')
    engine.executor.next_sell = [Fill(False, True, error='no route', no_market=True)] * 2
    await engine._process_exits()
    await pool.execute("UPDATE copytrading_trades SET metadata = jsonb_set(jsonb_set(metadata, "
                       "'{exit,next_try}', '0'), '{exit,no_market_since}', '0')")
    await engine._process_exits()
    row, = await _rows(pool)
    assert row['status'] == 'closed' and float(row['profit_loss_pct']) == pytest.approx(-100.0)


async def test_unread_transaction_is_looked_up_again(engine, pool):
    tx = _solana_tx([], [_row(LEADER, TOKEN, 100)], 5.0, 4.0)

    class Rpc:
        answers = [None, tx]

        async def call(self, method, params, priority=None):
            return [{'signature': 'sig1', 'err': None, 'blockTime': int(time.time())}]

        async def get_transaction(self, signature):
            return self.answers.pop(0)
    engine.executor.rpc = Rpc()
    await engine._poll_solana_wallet(LEADER, False)
    assert not engine.executor.buys and LEADER not in engine._cursors
    await engine._poll_solana_wallet(LEADER, False)
    assert len(engine.executor.buys) == 1 and engine._cursors[LEADER] == 'sig1'


async def test_loss_benches_the_leader_and_stops_new_buys(engine, pool):
    await engine._mirror(_trade('buy', 'b1'), True)
    engine.executor.next_sell = [Fill(True, True, 'x', 8.0, 0.04, 0.0, 100.0)]
    await engine._mirror(_trade('sell', 's1'), True)
    engine._last_copy.clear()
    await engine._mirror(_trade('buy', 'b2'), True)
    assert engine.get_replay_decisions()[-1]['reason'].startswith('probation')


async def test_a_failing_step_does_not_stop_the_exits(engine, pool):
    done = []

    async def boom():
        raise RuntimeError

    async def exits():
        done.append(1)
    engine._monitor_solana_wallets, engine._process_exits = boom, exits
    engine._maybe_run_discovery_v3 = engine._maybe_tick_shadow_sim = engine._load_settings
    await engine.run_cycle()
    await asyncio.gather(*engine._background.values())
    assert done


async def test_leader_refresh_scores_and_flags_dead_wallets(engine, pool):
    engine.targets = [LEADER]
    engine._record_activity(LEADER, time.time() - 30 * 86400)
    await engine._maybe_refresh_leaders()
    row = await pool.fetchrow("SELECT * FROM copy_leader_scores")
    assert row['is_dead'] and not row['on_probation']


async def test_shadow_tick_and_marks_write_an_equity_curve(pool, monkeypatch):
    from modules.copy_trading import shadow_simulator as sim
    await pool.execute(
        "INSERT INTO copy_discovered_wallets (chain, wallet_address, score) VALUES ('solana', $1, 70)",
        LEADER)
    now = datetime.now(timezone.utc)
    events = [{'token': TOKEN, 'side': 'buy', 'qty': 10, 'price_usd': 1.0,
               'ts': now - timedelta(hours=1), 'source_ref': 'e1'}]
    cfg = await sim.load_config(pool)
    assert await sim.record_events(pool, 'solana', LEADER, events, cfg) == 1
    assert await sim.record_events(pool, 'solana', LEADER, events, cfg) == 0

    async def prices(self, chain, tokens):
        return {TOKEN: 2.0}
    monkeypatch.setattr(sim.PriceFetcher, 'token_prices', prices)
    assert await sim.mark_to_market(pool, cfg) == 1
    equity = await pool.fetchval("SELECT equity_usd FROM copy_shadow_equity ORDER BY id DESC LIMIT 1")
    assert 95 < equity < 100


async def test_seeded_discovery_sources_include_external_ones(pool):
    value = await pool.fetchval("SELECT value FROM config_settings WHERE key = 'copy_v3_sources'")
    assert 'helius_tokens' in value and 'smart_money_scores' in value


# ---- pure ------------------------------------------------------------------

def test_bad_setting_values_fall_back_instead_of_breaking_the_module():
    s = parse_settings({'copy_stop_loss_pct': 'x', 'copy_poll_interval_s': '-5',
                        'copy_max_signal_age_s': '1'})
    assert s.copy_stop_loss_pct == 50.0 and s.copy_poll_interval_s > 0
    assert s.signal_age_limit_s >= s.copy_poll_interval_s


def _closed(pnl, days_ago):
    exit_ts = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return {'profit_loss': pnl, 'entry_usd': 100, 'exit_timestamp': exit_ts,
            'entry_timestamp': exit_ts - timedelta(hours=1)}


def test_leader_score_shrinks_small_samples_toward_unknown():
    unknown = score_leader('solana', 'w', [])
    lucky = score_leader('solana', 'w', [_closed(500, 1)])
    proven = score_leader('solana', 'w', [_closed(40 if i % 3 else -20, i % 28) for i in range(120)])
    bad = score_leader('solana', 'w', [_closed(-40 if i % 3 else 10, i % 28) for i in range(120)])
    assert unknown.score == 40 and abs(lucky.score - 40) < 5
    assert proven.score > 60 > 30 > bad.score
    assert unknown.kelly_fraction == lucky.kelly_fraction == bad.kelly_fraction == 0
    assert 0 < proven.kelly_fraction <= 0.25


def test_discovery_counts_swaps_quoted_in_usdc():
    def leg(mint, qty):
        return {'userAccount': LEADER, 'mint': mint,
                'rawTokenAmount': {'tokenAmount': str(qty * 10 ** 6), 'decimals': 6}}
    txs = [{'timestamp': 1, 'signature': 'a', 'events': {'swap': {
                'tokenInputs': [leg(USDC, 100)], 'tokenOutputs': [leg(TOKEN, 50)]}}},
           {'timestamp': 2, 'signature': 'b', 'events': {'swap': {
                'tokenInputs': [leg(TOKEN, 50)], 'tokenOutputs': [leg(USDC, 150)]}}},
           {'timestamp': 3, 'signature': 'c', 'events': {'swap': {
                'tokenInputs': [leg(USDC, 100)], 'tokenOutputs': [leg(WSOL_MINT, 1)]}}}]
    assert [(e['side'], e['price_usd']) for e in parse_helius_swaps(LEADER, txs, 150.0)] == [
        ('buy', 2.0), ('sell', 3.0)]
