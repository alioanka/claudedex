"""Arbitrage: pool maths, one-call scans, honest booking, live gates."""
import asyncio
import json
import os
import uuid
from pathlib import Path

import asyncpg
import pytest
from eth_abi import decode, encode
from eth_account import Account

from modules.arbitrage import arbitrage_engine as ae
from modules.arbitrage import evm_rpc, main_arbitrage
from modules.arbitrage.chain_config import CHAINS
from modules.arbitrage.evm_rpc import CallReverted, EvmRpc, RpcError
from modules.arbitrage.flash_loan import EXECUTE, EXECUTED_TOPIC, FlashLoanExecutor, Refused
from modules.arbitrage.settings import ArbSettings
from modules.arbitrage.solana_engine import SolanaArbitrageEngine
from modules.arbitrage.v2_quotes import (
    _AGGREGATE3, _FACTORY, _GET_PAIR, Pool, PoolBook, amount_out, best_route, quote_route)

MIGRATIONS = Path(__file__).parents[2] / 'migrations'
SCHEMA = ('002_add_config_tables', '009_add_arbitrage_copytrading_tables',
          '025_add_arb_realized_slippage', '028_add_arbitrage_runtime_stats')
KEY = '0x' + '11' * 32
RECEIVER = '0x' + '22' * 20
ETH = 10 ** 18
LIVE = {'dry_run': 'false', 'shadow_mode': 'false', 'live_execution_enabled': 'true',
        'flash_loan_amount': '10', 'receipt_confirm_timeout_s': '10', 'min_profit_spread': '0.3'}


# ---- maths ----------------------------------------------------------------

def test_round_trip_is_sized_at_the_profit_maximum():
    cheap, dear = Pool(100 * ETH, 400_000 * 10 ** 6), Pool(100 * ETH, 300_000 * 10 ** 6)
    route = quote_route('USDC', 'a', 'b', cheap, dear, 10 ** 24, 0.0005)

    def profit(amount):
        bought = amount_out(amount, cheap.weth, cheap.token)
        return amount_out(bought, dear.token, dear.weth) - amount * 1.0005

    assert route.weth_returned - route.amount * 1.0005 == pytest.approx(profit(route.amount))
    for other in (0.9, 0.99, 1.01, 1.1):
        assert profit(int(route.amount * other)) < profit(route.amount)
    assert quote_route('USDC', 'a', 'b', cheap, dear, ETH, 0.0005).amount == ETH


def test_equal_pools_show_both_lp_fees_and_offer_no_trade():
    pool = Pool(100 * ETH, 300_000 * 10 ** 6)
    route = best_route('USDC', {'a': pool, 'b': pool}, ETH, 0.0005)
    assert route.amount == 0
    assert route.edge_bps == pytest.approx(-59.91, abs=0.01)
    assert best_route('USDC', {'a': pool}, ETH, 0.0005) is None


# ---- a fake chain ---------------------------------------------------------

class Chain:
    """Answers multicalls for V2 pools and, if asked, plays the receiver contract."""

    def __init__(self, chain='ethereum', wrong_factory=()):
        self.cfg = CHAINS[chain]
        self.pools = {}            # pair address -> (token address, Pool)
        self.keys = {}
        self.methods = []
        self.wrong_factory = wrong_factory
        self.revert, self.receipt, self.sent, self.min_profit = False, None, [], None
        self.gas_price = 10 ** 9
        self.nonce = 7
        self.failures, self.last_failure_at, self.endpoint_host = 0, None, 'node'
        self.down = False

    def set_pool(self, symbol, venue, weth, token):
        key = (symbol, venue)
        pair = self.keys.setdefault(key, f"0x{len(self.keys) + 1:040x}")
        self.pools[pair] = (self.cfg.tokens[symbol], Pool(int(weth * ETH), int(token)))

    async def close(self):
        pass

    async def call(self, method, params, priority=None):
        self.methods.append(method)
        await asyncio.sleep(0)
        if self.down:
            raise RpcError(f"{method}: HTTP 401")
        if method == 'eth_call':
            return self._multicall(params[0]['data'])
        if method == 'eth_estimateGas':
            if self.revert:
                raise CallReverted("execution reverted: Arbitrage not profitable after fees")
            return hex(300_000)
        if method == 'eth_sendRawTransaction':
            self.sent.append(params[0])
            return '0x'
        return {
            'eth_gasPrice': hex(self.gas_price), 'eth_maxPriorityFeePerGas': hex(10 ** 8),
            'eth_getBlockByNumber': {'baseFeePerGas': hex(self.gas_price)},
            'eth_getTransactionCount': hex(self.nonce), 'eth_getBalance': hex(ETH),
            'eth_getTransactionReceipt': self.receipt, 'eth_getTransactionByHash': {'x': 1},
        }[method]

    async def send_private(self, relay, raw):
        self.methods.append('private')
        self.sent.append(raw)

    def _multicall(self, data):
        raw = bytes.fromhex(data[2:])
        assert raw[:4] == _AGGREGATE3
        calls, = decode(['(address,bool,bytes)[]'], raw[4:])
        return '0x' + encode(['(bool,bytes)[]'], [[self._one(to, d) for to, _, d in calls]]).hex()

    def _one(self, to, data):
        cfg = self.cfg
        if data == _FACTORY:
            venue = next(v for v, a in cfg.routers.items() if a.lower() == to)
            factory = '0x' + '99' * 20 if venue in self.wrong_factory else cfg.factories[venue]
            return True, encode(['address'], [factory])
        if data[:4] == _GET_PAIR:
            token, weth = decode(['address', 'address'], data[4:])
            assert weth == cfg.tokens['WETH'].lower()
            for (symbol, venue), pair in self.keys.items():
                if cfg.factories[venue].lower() == to and cfg.tokens[symbol].lower() == token:
                    return True, encode(['address'], [pair])
            return True, encode(['address'], ['0x' + '0' * 40])
        token, pool = self.pools[to]
        weth_first = int(cfg.tokens['WETH'], 16) < int(token, 16)
        pair = (pool.weth, pool.token) if weth_first else (pool.token, pool.weth)
        return True, encode(['uint112', 'uint112', 'uint32'], [*pair, 0])


def _flat_chain(**kwargs):
    chain = Chain(**kwargs)
    chain.set_pool('USDC', 'uniswap_v2', 1000, 3_000_000 * 10 ** 6)
    chain.set_pool('USDC', 'sushiswap', 1000, 3_000_000 * 10 ** 6)
    return chain


def _gap(chain, open_=True):
    """USDT: 1 WETH buys 4% more on Uniswap than it costs on Sushi."""
    chain.set_pool('USDT', 'uniswap_v2', 1000, 3_000_000 * 10 ** 6)
    chain.set_pool('USDT', 'sushiswap', 1000, (2_880_000 if open_ else 3_000_000) * 10 ** 6)


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'logs').mkdir()
    monkeypatch.delenv('ARBITRAGE_DRY_RUN', raising=False)
    monkeypatch.setenv('DRY_RUN', 'false')     # every test here depends on the settings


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


def _engine(chain, db=None, config=None):
    cls = {'ethereum': ae.ETHArbitrageEngine, 'arbitrum': ae.ARBArbitrageEngine,
           'base': ae.BaseArbitrageEngine}[chain.cfg.name]
    engine = cls(config or {'flash_loan_amount': '10', 'min_profit_spread': '0.3'}, db)
    engine.rpc = chain
    return engine


class _Risk:
    def __init__(self, allow=True):
        self.allow, self.asked, self.results = allow, [], []

    async def validate_trade(self, token, usd, chain=None):
        self.asked.append(usd)
        return self.allow, 'test'

    def update_trade_metrics(self, result):
        self.results.append(result)


def _live_engine(chain, db, monkeypatch, config=None):
    engine = _engine(chain, db, config or LIVE)
    engine.executor = FlashLoanExecutor(chain, chain.cfg, KEY, RECEIVER)
    engine.set_risk_manager(_Risk())
    alerts = []

    async def alert(*lines):
        alerts.append(lines)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(ae, 'send_alert', alert)
    monkeypatch.setattr(ae.asyncio, 'sleep', lambda s: real_sleep(0))
    return engine


def _receipt(chain, status, profit=0, gas_used=300_000):
    log = {'address': RECEIVER, 'topics': [EXECUTED_TOPIC, '0x' + '0' * 64],
           'data': '0x' + encode(['uint256', 'uint256', 'address', 'address'],
                                 [ETH, profit, RECEIVER, RECEIVER]).hex()}
    chain.receipt = {'status': hex(status), 'gasUsed': hex(gas_used),
                     'effectiveGasPrice': hex(10 ** 9), 'logs': [log] if status else []}


async def _rows(db):
    return await db.fetch("SELECT * FROM arbitrage_trades ORDER BY created_at")


# ---- reading the chain ----------------------------------------------------

async def test_an_idle_scan_is_one_request():
    chain = _flat_chain()
    engine = _engine(chain)
    await engine._scan()
    chain.methods.clear()
    for _ in range(5):
        await engine._scan()
    assert chain.methods == ['eth_call'] * 5
    assert engine._eth_usd == pytest.approx(3000)
    assert engine.snapshot()['scans'] == 6


async def test_reserves_follow_the_pairs_address_order():
    chain = Chain()
    # USDC sorts before WETH on mainnet, USDT after it.
    chain.set_pool('USDC', 'uniswap_v2', 5, 111)
    chain.set_pool('USDT', 'uniswap_v2', 6, 222)
    book = PoolBook(chain.cfg.tokens, ['USDC', 'USDT'], chain.cfg.routers, chain.cfg.factories)
    assert await book.resolve(chain) == []
    books = await book.read(chain)
    assert books == {'USDC': {'uniswap_v2': Pool(5 * ETH, 111)},
                     'USDT': {'uniswap_v2': Pool(6 * ETH, 222)}}


async def test_a_router_on_another_factory_is_not_priced():
    chain = _flat_chain(wrong_factory=('sushiswap',))
    engine = _engine(chain)
    await engine._scan()
    assert {venue for _, venue in engine.book.pairs} == {'uniswap_v2'}
    assert engine._near_miss_counters == {'no_comparable_pools': 1}


async def test_every_chain_has_at_least_two_venues():
    for cfg in CHAINS.values():
        assert len(cfg.routers) >= 2 and cfg.routers.keys() == cfg.factories.keys()


async def test_shallow_or_absurd_pools_never_become_trades(pool):
    chain = _flat_chain()
    chain.set_pool('LINK', 'uniswap_v2', 1, 300 * ETH)
    chain.set_pool('LINK', 'sushiswap', 1, 200 * ETH)
    chain.set_pool('UNI', 'uniswap_v2', 1000, 300_000 * ETH)
    chain.set_pool('UNI', 'sushiswap', 1000, 200_000 * ETH)
    engine = _engine(chain, pool)
    await engine._scan()
    assert engine._near_miss_counters == {'implausible_gap': 1, 'no_gap': 1}
    assert await _rows(pool) == []


# ---- paper trades ---------------------------------------------------------

async def test_a_lasting_gap_is_one_paper_trade_net_of_every_cost(pool):
    chain = _flat_chain()
    _gap(chain)
    engine = _engine(chain, pool)
    for _ in range(4):
        await engine._scan()
    row, = await _rows(pool)
    meta = json.loads(row['metadata'])
    entry = float(row['entry_usd'])
    gross = float(row['spread_pct']) / 100 * entry
    assert row['is_simulated'] and row['tx_hash'] == 'DRY_RUN'
    assert meta['gas_cost'] == pytest.approx(450_000 * 1e9 / 1e18 * engine._eth_usd)
    assert meta['flash_loan_cost'] == pytest.approx(entry * 0.0005)
    assert meta['slippage_cost'] == pytest.approx(entry * 0.004)
    assert float(row['profit_loss']) == pytest.approx(gross - meta['total_costs'])
    assert not any(m in chain.methods for m in ('eth_estimateGas', 'eth_sendRawTransaction'))


async def test_a_gap_that_costs_more_than_it_pays_is_refused(pool):
    chain = _flat_chain()
    _gap(chain)
    chain.gas_price = 300 * 10 ** 9
    engine = _engine(chain, pool)
    await engine._scan()
    assert engine._near_miss_counters == {'below_threshold': 1}
    assert await _rows(pool) == []


async def test_solana_paper_trade_has_an_exit_time(pool):
    engine = SolanaArbitrageEngine({}, pool)
    engine.sol_usd = 150.0
    await engine._record('USDC', 3_000_000, 2_000_000)
    row, = await _rows(pool)
    assert row['status'] == 'closed' and row['exit_timestamp'] and row['is_simulated']


# ---- live path ------------------------------------------------------------

def test_live_needs_every_switch(monkeypatch):
    assert ArbSettings.load(LIVE, 'ethereum').live
    assert not ArbSettings.load({}, 'ethereum').live
    for key, value in (('dry_run', 'true'), ('shadow_mode', 'true'),
                       ('live_execution_enabled', 'false'), ('use_flash_loans', 'false')):
        assert not ArbSettings.load({**LIVE, key: value}, 'ethereum').live
    for key in ('shadow_mode', 'live_execution_enabled'):
        assert not ArbSettings.load({k: v for k, v in LIVE.items() if k != key}, 'ethereum').live
    for value in ('true', 'maybe', None):
        if value is None:
            monkeypatch.delenv('DRY_RUN')
        else:
            monkeypatch.setenv('DRY_RUN', value)
        assert not ArbSettings.load(LIVE, 'ethereum').live


async def test_fill_is_booked_from_the_receipt(pool, monkeypatch):
    chain = _flat_chain()
    _gap(chain)
    _receipt(chain, 1, profit=ETH // 100)
    engine = _live_engine(chain, pool, monkeypatch)
    await engine._scan()
    row, = await _rows(pool)
    assert len(chain.sent) == 1 and chain.methods.count('private') == 1
    assert row['status'] == 'closed' and not row['is_simulated']
    assert float(row['profit_loss']) == pytest.approx((0.01 - 0.0003) * engine._eth_usd)
    assert engine.risk_manager.asked == [pytest.approx(450_000 * 1e-9 * engine._eth_usd)]
    assert engine._pending is None and engine._stats['opportunities_executed'] == 1


async def test_a_reverted_trade_is_a_loss_of_its_gas(pool, monkeypatch):
    chain = _flat_chain()
    _gap(chain)
    _receipt(chain, 0)
    engine = _live_engine(chain, pool, monkeypatch)
    await engine._scan()
    row, = await _rows(pool)
    assert row['status'] == 'failed'
    assert float(row['profit_loss']) == pytest.approx(-0.0003 * engine._eth_usd)
    assert engine._stats['opportunities_executed'] == 0
    assert engine.risk_manager.results[0]['profit'] < 0


async def test_the_contract_is_told_a_minimum_profit_that_covers_gas(monkeypatch):
    chain = _flat_chain()
    seen = []
    real = chain.call

    async def call(method, params, priority=None):
        if method == 'eth_estimateGas':
            seen.append(params[0]['data'])
        return await real(method, params, priority)
    chain.call = call
    executor = FlashLoanExecutor(chain, chain.cfg, KEY, RECEIVER)
    route = quote_route('USDC', 'uniswap_v2', 'sushiswap', Pool(1000 * ETH, 3 * 10 ** 12),
                        Pool(1000 * ETH, 2 * 10 ** 12), 10 * ETH, 0.0005)
    tx = await executor.prepare(route, 100, 3)
    data = bytes.fromhex(seen[0][2:])
    assert data[:4] == EXECUTE
    minimum = decode(['address', 'uint256', 'address', 'address', 'address', 'uint256'],
                     data[4:])[5]
    assert minimum == tx.min_profit_wei >= tx.gas_cost_wei * 1.2 > 0
    assert Account.recover_transaction(tx.raw) == executor.address


async def test_nothing_is_sent_when_the_simulation_reverts_or_a_gate_closes(pool, monkeypatch):
    chain = _flat_chain()
    _gap(chain)
    engine = _live_engine(chain, pool, monkeypatch, {**LIVE, 'opportunity_cooldown': '1'})

    async def attempt():
        engine._last_attempt.clear()
        await engine._scan()

    chain.revert = True
    await attempt()
    chain.revert = False
    engine.risk_manager.allow = False
    await attempt()
    engine.risk_manager = None
    await attempt()
    engine.risk_manager = _Risk()
    # The kill switch arrives while the transaction is being prepared.
    real = engine.executor.prepare

    async def prepare(*args):
        tx = await real(*args)
        Path('logs/.pause_arbitrage').write_text('')
        return tx
    engine.executor.prepare = prepare
    await attempt()
    assert engine._near_miss_counters['refused'] == 4
    assert chain.sent == [] and await _rows(pool) == []


async def test_an_unsettled_trade_survives_a_restart_and_blocks_the_next(pool, monkeypatch):
    chain = _flat_chain()
    _gap(chain)
    engine = _live_engine(chain, pool, monkeypatch)
    engine.settings = ae.ArbSettings(**{**engine.settings.__dict__, 'receipt_timeout_s': 0.01})
    await engine._scan()
    assert (await _rows(pool))[0]['status'] == 'pending'

    again = _live_engine(chain, pool, monkeypatch)
    await again._load_pending()
    await again._scan()
    assert len(chain.sent) == 1 and again._near_miss_counters == {'refused': 1}
    _receipt(chain, 1, profit=ETH // 100)
    await again._settle_pending()
    row, = await _rows(pool)
    assert row['status'] == 'closed' and float(row['profit_loss']) > 0


async def test_a_replaced_transaction_is_closed_at_zero(pool, monkeypatch):
    chain = _flat_chain()
    _gap(chain)
    engine = _live_engine(chain, pool, monkeypatch)
    engine.settings = ae.ArbSettings(**{**engine.settings.__dict__, 'receipt_timeout_s': 0.01})
    await engine._scan()
    chain.nonce += 1
    await engine._settle_pending()
    # The receipt may only be missing on the node that was asked.
    assert (await _rows(pool))[0]['status'] == 'pending'
    engine._pending['nonce_used_since'] -= ae.RECEIPT_GRACE_S + 1
    await engine._settle_pending()
    row, = await _rows(pool)
    assert row['status'] == 'dropped' and row['profit_loss'] == 0


async def test_refuses_while_the_wallet_has_another_transaction_in_flight():
    chain = _flat_chain()
    real = chain.call

    async def call(method, params, priority=None):
        if method == 'eth_getTransactionCount' and params[1] == 'pending':
            return hex(chain.nonce + 1)
        return await real(method, params, priority)
    chain.call = call
    executor = FlashLoanExecutor(chain, chain.cfg, KEY, RECEIVER)
    route = quote_route('USDC', 'uniswap_v2', 'sushiswap', Pool(1000 * ETH, 3 * 10 ** 12),
                        Pool(1000 * ETH, 2 * 10 ** 12), 10 * ETH, 0.0005)
    with pytest.raises(Refused, match='in flight'):
        await executor.prepare(route, 100, 3)


# ---- staying up -----------------------------------------------------------

async def test_failing_endpoints_are_reported_without_leaking_the_key(monkeypatch):
    urls = ['https://node.example/v2/SECRETKEY', 'https://other.example/v2/SECRETKEY']
    reported = []

    class Provider:
        @staticmethod
        async def get_rpc(provider, priority=None):
            return urls[len(reported) % 2]

        @staticmethod
        async def report_failure(provider, url, error_type=None, error_message=None):
            reported.append((url, error_message))

    monkeypatch.setattr(evm_rpc, 'RPCProvider', Provider)
    rpc = EvmRpc('ETHEREUM_RPC', 1)

    async def post(url, method, params):
        raise ValueError(f"bad answer from {url}")
    rpc._post = post
    with pytest.raises(RpcError) as failure:
        await rpc.call('eth_blockNumber', [])
    assert [url for url, _ in reported] == urls
    assert 'SECRET' not in str(failure.value) + str([m for _, m in reported]) + rpc.endpoint_host


async def test_the_loop_outlives_rpc_failures_and_recovers(monkeypatch):
    chain = _flat_chain()
    chain.down = True
    engine = _engine(chain)
    delays, real_sleep = [], asyncio.sleep

    async def sleep(seconds):
        delays.append(seconds)
        if len(delays) == 4:
            chain.down = False
        await real_sleep(0)
        if len(delays) == 6:
            engine.is_running = False
    monkeypatch.setattr(ae.asyncio, 'sleep', lambda s: real_sleep(0) if s == 0 else sleep(s))
    await engine.run()
    assert delays[:4] == [24, 48, 96, 192] and delays[4:] == [12, 12]
    assert engine._stats['scans'] == 2 and 'HTTP 401' in engine._last_error


async def test_the_manager_restarts_a_dead_engine_and_follows_settings(pool, monkeypatch):
    built = []

    class Engine:
        risk_manager = None

        def __init__(self, config, db):
            built.append(self)
            self.config, self.stopped, self.crash = config, False, asyncio.Event()

        async def initialize(self):
            pass

        def apply_config(self, config):
            self.config = config

        async def run(self):
            await self.crash.wait()
            raise RuntimeError("boom")

        async def stop(self):
            self.stopped = True

    monkeypatch.setattr(main_arbitrage, 'ENGINES', {'ethereum': (Engine, True), 'base': (Engine, False)})
    manager = main_arbitrage.ArbitrageManager(pool)
    await manager.supervise()
    assert len(built) == 1
    built[0].crash.set()
    await asyncio.sleep(0.01)
    await manager.supervise()
    assert len(built) == 2 and built[0].stopped
    await pool.execute("INSERT INTO config_settings (config_type, key, value, value_type) "
                       "VALUES ('arbitrage_config', 'ethereum_enabled', 'false', 'bool')")
    await manager.supervise()
    assert built[1].stopped and not manager.engines


async def test_runtime_stats_reach_the_dashboard_table(pool):
    chain = _flat_chain()
    engine = _engine(chain, pool)
    await engine._scan()
    await engine.persist_stats()
    stats = json.loads(await pool.fetchval(
        "SELECT stats FROM arbitrage_runtime_stats WHERE chain = 'ethereum'"))
    assert stats['near_misses'][0]['reason'] == 'no_gap'
    assert stats['best_margin_bps'] < 0 and stats['rpc_health']['endpoint_host'] == 'node'
