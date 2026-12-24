"""An unmined DEX transaction is replaced under its own nonce. No network: a fake chain."""
import json
import time
from types import SimpleNamespace

import pytest
from eth_account import Account
from hexbytes import HexBytes
from web3.exceptions import TransactionNotFound

from trading.executors import base_executor
from trading.executors.base_executor import TRANSFER_TOPIC, TradeExecutor, TradeOrder

KEY = '0x' + '11' * 32
WALLET = Account.from_key(KEY).address
TOKEN = '0x' + '44' * 20
GWEI = 10 ** 9


def topic(address):
    return '0x' + address[2:].lower().rjust(64, '0')


class Call:
    def __init__(self, chain, to, value=None):
        self.chain, self.to, self.value = chain, to, value

    def call(self, *_):
        return self.value

    def estimate_gas(self, _):
        return 100_000

    def build_transaction(self, fields):
        return {**fields, 'to': self.to, 'data': '0x01'}


class Chain:
    """One wallet's view of a node. `mine(n)` mines the n-th broadcast."""

    def __init__(self):
        self.sent, self.receipts, self.nonce = [], {}, 7
        self.gas_price, self.allowance = 10 * GWEI, 0
        self.eth = self

    @staticmethod
    def estimate_gas(_):
        return 21_000

    def contract(self, address, abi):
        return SimpleNamespace(functions=self._functions(address))

    def _functions(self, address):
        def swap(*_):
            return Call(self, address)
        return SimpleNamespace(
            swapExactETHForTokensSupportingFeeOnTransferTokens=swap,
            swapExactTokensForETHSupportingFeeOnTransferTokens=swap, approve=swap,
            getAmountsOut=lambda amount, path: Call(self, address, [amount, 5 * 10 ** 18]),
            decimals=lambda: Call(self, address, 18),
            balanceOf=lambda _: Call(self, address, 5 * 10 ** 18),
            allowance=lambda *_: Call(self, address, self.allowance))

    def send_raw_transaction(self, raw):
        fields = decode(raw)
        same = [t for t in self.sent if t['nonce'] == fields['nonce']]
        if same and fields['gasPrice'] * 8 < same[-1]['gasPrice'] * 9 and fields != same[-1]:
            raise ValueError({'code': -32000, 'message': 'replacement transaction underpriced'})
        if fields not in self.sent:
            self.sent.append(fields)

    def get_transaction_receipt(self, tx_hash):
        if tx_hash not in self.receipts:
            raise TransactionNotFound(tx_hash)
        return self.receipts[tx_hash]

    def get_transaction_count(self, _, block):
        waiting = {t['nonce'] for t in self.sent if t['nonce'] >= self.nonce}
        return self.nonce + (len(waiting) if block == 'pending' else 0)

    def mine(self, index):
        tx = self.sent[index]
        assert tx['nonce'] == self.nonce
        self.nonce += 1
        logs = [] if tx['to'] == WALLET.lower() else [
            {'address': TOKEN, 'data': hex(4 * 10 ** 18),
             'topics': [TRANSFER_TOPIC, topic('0x' + '99' * 20), topic(WALLET)]}]
        self.receipts[tx['hash']] = {'status': 1, 'gasUsed': 100_000, 'logs': logs,
                                     'effectiveGasPrice': tx['gasPrice']}


def decode(raw):
    import rlp
    from eth_utils import keccak
    nonce, price, gas, to, value, data = rlp.decode(bytes(HexBytes(raw)))[:6]
    return {'nonce': int.from_bytes(nonce, 'big'), 'gasPrice': int.from_bytes(price, 'big'),
            'to': '0x' + to.hex(), 'value': int.from_bytes(value, 'big'), 'data': data.hex(),
            'hash': '0x' + keccak(bytes(HexBytes(raw))).hex()}


class Clock:
    def __init__(self, monkeypatch, on_tick=lambda: None):
        self.now, self.on_tick = time.time(), on_tick
        monkeypatch.setattr(base_executor, 'time', SimpleNamespace(
            time=lambda: self.now, monotonic=lambda: self.now))

        async def sleep(seconds):
            self.now += seconds
            self.on_tick()
        monkeypatch.setattr(base_executor, 'asyncio', SimpleNamespace(
            sleep=sleep, to_thread=self.to_thread, Lock=base_executor.asyncio.Lock,
            TimeoutError=TimeoutError))

    @staticmethod
    async def to_thread(function, *args):
        return function(*args)


@pytest.fixture(autouse=True)
def no_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', False)
    monkeypatch.setattr('core.dry_run._REPO_LOGS', tmp_path / 'logs')
    (tmp_path / 'logs').mkdir()


def wallet(chain, name='base', **config):
    ex = TradeExecutor({'chain': name, 'private_key': KEY, 'DRY_RUN': False, **config})
    ex.w3, ex.router = chain, chain.eth.contract(ex.router_address, None)
    return ex


BUY = dict(token_address=TOKEN, side='buy', native_amount=0.01)
SELL = dict(token_address=TOKEN, side='sell', token_amount=5)


class Saved:
    """The broadcast hook: keeps what a database would, as JSON."""

    def __init__(self):
        self.calls = []

    async def __call__(self, tx_hash, deadline_ts, record):
        self.calls.append((tx_hash, deadline_ts, json.dumps(record)))

    def last(self):
        tx_hash, deadline, record = self.calls[-1]
        return tx_hash, deadline, json.loads(record)


async def test_the_replacement_is_mined(monkeypatch):
    chain, saved = Chain(), Saved()
    Clock(monkeypatch, lambda: len(chain.sent) == 2 and not chain.receipts and chain.mine(1))
    result = await wallet(chain).execute(TradeOrder(**BUY), saved)
    first, second = chain.sent
    assert first['nonce'] == second['nonce'] and second['gasPrice'] >= first['gasPrice'] * 1.125
    assert (first['value'], first['data']) == (second['value'], second['data'])
    assert result.success and result.tx_hash == second['hash'] and result.token_amount == 4
    # Every version was handed to the caller before it left.
    assert [c[0] for c in saved.calls] == [first['hash'], second['hash']]


async def test_the_original_is_mined_after_its_replacement_was_sent(monkeypatch):
    chain = Chain()
    Clock(monkeypatch, lambda: len(chain.sent) == 2 and not chain.receipts and chain.mine(0))
    result = await wallet(chain).execute(TradeOrder(**BUY), Saved())
    assert result.success and result.tx_hash == chain.sent[0]['hash']
    assert result.gas_native == pytest.approx(100_000 * chain.sent[0]['gasPrice'] / 1e18)


async def test_never_mined_is_never_sent_under_a_new_nonce(monkeypatch):
    chain, saved = Chain(), Saved()
    chain.allowance = 10 ** 30
    clock = Clock(monkeypatch)
    ex = wallet(chain)
    result = await ex.execute(TradeOrder(**SELL), saved)
    assert result.pending
    for _ in range(100):   # 1000 s: far past the swap's deadline
        clock.now += 10
        tx_hash, deadline, record = saved.last()
        result = await ex.settle('sell', TOKEN, tx_hash, deadline, record, saved)
        assert result.pending
    assert {t['nonce'] for t in chain.sent} == {7}
    # Expired, so the last word is an empty transfer that frees the nonce.
    assert chain.sent[-1]['to'] == WALLET.lower() and chain.sent[-1]['value'] == 0
    assert len([t for t in chain.sent if t['to'] == WALLET.lower()]) == 1, 'priced at the market'
    chain.mine(-1)
    result = await ex.settle('sell', TOKEN, *saved.last(), saved)
    assert not result.pending and not result.success and 'cancelled' in result.error
    assert result.gas_native > 0


async def test_restart_in_the_middle(monkeypatch):
    chain, saved = Chain(), Saved()
    clock = Clock(monkeypatch)
    ex = wallet(chain)
    monkeypatch.setattr(ex, 'RECEIPT_TIMEOUT_S', 60)
    assert (await ex.execute(TradeOrder(**BUY), saved)).pending
    assert len(chain.sent) == 2

    again = wallet(chain)   # only what the database kept is left
    clock.now += 60
    assert (await again.settle('buy', TOKEN, *saved.last(), saved)).pending
    assert len(chain.sent) == 3 and {t['nonce'] for t in chain.sent} == {7}
    chain.mine(0)
    result = await again.settle('buy', TOKEN, *saved.last(), saved)
    assert result.success and result.native_amount == pytest.approx(0.01)
    assert result.tx_hash == chain.sent[0]['hash']


async def test_entries_respect_the_gas_cap_and_exits_their_own(monkeypatch):
    chain = Chain()
    chain.gas_price, chain.allowance = 40 * GWEI, 10 ** 30
    clock = Clock(monkeypatch, lambda: setattr(chain, 'gas_price', 500 * GWEI))
    result = await wallet(chain, 'ethereum', max_gas_price=50).execute(TradeOrder(**BUY), Saved())
    assert result.pending
    swaps = [t for t in chain.sent if t['to'] != WALLET.lower()]
    assert max(t['gasPrice'] for t in swaps) <= 50 * GWEI
    assert chain.sent[-1]['to'] == WALLET.lower(), 'a buy that may not pay more frees its nonce'

    chain = Chain()
    chain.gas_price, chain.allowance = 40 * GWEI, 10 ** 30
    clock.on_tick = lambda: setattr(chain, 'gas_price', 500 * GWEI)
    await wallet(chain, 'ethereum', max_gas_price=50, max_exit_gas_price=120).execute(
        TradeOrder(**SELL), Saved())
    assert max(t['gasPrice'] for t in chain.sent) == 120 * GWEI


async def test_a_paused_module_cancels_its_buy_and_the_kill_switch_sends_nothing(
        monkeypatch, tmp_path):
    chain = Chain()
    clock = Clock(monkeypatch, lambda: (tmp_path / 'logs/.pause_dex').write_text(''))
    saved = Saved()
    ex = wallet(chain)
    await ex.execute(TradeOrder(**BUY), saved)
    assert [t['to'] == WALLET.lower() for t in chain.sent] == [False, True]
    chain.gas_price *= 9
    clock.now += 60
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', True)
    assert (await ex.settle('buy', TOKEN, *saved.last(), saved)).pending
    assert len(chain.sent) == 2


async def test_a_nonce_used_by_a_foreign_transaction_ends_the_wait(monkeypatch):
    chain, saved = Chain(), Saved()
    chain.allowance = 10 ** 30
    clock = Clock(monkeypatch)
    ex = wallet(chain)
    await ex.execute(TradeOrder(**SELL), saved)
    chain.nonce, sent = 8, len(chain.sent)
    clock.now += 60
    _, deadline, record = saved.last()
    assert (await ex.settle('sell', TOKEN, 'x', deadline, record, saved)).pending
    clock.now += 60   # the node may just be slow with the receipt
    assert (await ex.settle('sell', TOKEN, 'x', deadline, record, saved)).pending
    clock.now += 61
    result = await ex.settle('sell', TOKEN, 'x', deadline, record, saved)
    assert not result.pending and 'nonce' in result.error and len(chain.sent) == sent


async def test_a_stuck_approval_is_followed_not_repeated(monkeypatch):
    chain, saved = Chain(), Saved()
    clock = Clock(monkeypatch)
    ex = wallet(chain)
    result = await ex.execute(TradeOrder(**SELL), saved)
    assert result.approval_pending and {t['nonce'] for t in chain.sent} == {7}
    record = saved.last()[2]
    assert record['kind'] == 'approval'
    clock.now += 60
    again = wallet(chain)
    assert await again.settle_approval(record, saved) is None
    chain.mine(-1)
    assert await again.settle_approval(record, saved) > 0
