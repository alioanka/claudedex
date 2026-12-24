"""DEX building blocks: costs, risk rules, token safety, discovery, models."""

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from analysis.token_safety import TokenSafetyChecker
from data.collectors.dexscreener import DexScreenerCollector
from trading import costs

ROOT = Path(__file__).resolve().parents[2]
A, B, WETH = '0x' + 'aa' * 20, '0x' + 'bb' * 20, '0x4200000000000000000000000000000000000006'


def test_costs_match_the_constant_product_formula():
    buy = costs.buy_fill(2.0, 10, 1000, 0.1)
    dx = 10 * 0.997
    assert buy.amount == pytest.approx(250 * dx / (500 + dx), rel=2e-3)
    sell = costs.sell_fill(2.0, buy.amount, 1000, 0.1)
    assert sell.value_usd < 10
    taxed = costs.sell_fill(2.0, buy.amount, 1000, 0.1, 0.1)
    assert taxed.value_usd == pytest.approx(sell.value_usd * 0.9)
    assert costs.sell_fill(2.0, 1, 0, 0.1).value_usd == 0
    assert costs.round_trip_cost(10, 1000, 0.1, 0.1) == pytest.approx(
        (10 + 0.2 - sell.value_usd) / 10)


def test_nothing_heavy_is_imported_and_nothing_optional_is_needed():
    code = (
        "import sys\n"
        "for m in ('torch','tensorflow'): sys.modules[m] = None\n"
        "import core.engine\n"
        "assert not {'sklearn','xgboost','lightgbm'} & set(sys.modules)\n"
        "from ml.models.ensemble_model import EnsemblePredictor\n"
        "from ml.models.pump_predictor import PumpPredictor\n"
        "from ml.models.rug_classifier import RugClassifier\n"
        "PumpPredictor({}); RugClassifier({})\n")
    run = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]


@pytest.mark.asyncio
async def test_untrained_ensemble_gives_no_opinion(tmp_path):
    from ml.models.ensemble_model import ENSEMBLE_FEATURE_NAMES, EnsemblePredictor
    model = EnsemblePredictor({'model_dir': str(tmp_path)})
    assert not model.is_trained
    with pytest.raises(Exception, match='train'):
        await model._predict_from_features(np.zeros((1, len(ENSEMBLE_FEATURE_NAMES))))


# ---- risk manager -------------------------------------------------------

def risk(balance=400.0, safety=None, **cfg):
    from core.risk_manager import RiskManager

    async def balance_usd():
        return balance
    return RiskManager({'breaker_max_consecutive_losses': 3, 'max_position_size_pct': 0.1, **cfg},
                       collector=Feed(lambda e: None), safety=safety or Safety(),
                       balance_provider=balance_usd)


@pytest.mark.asyncio
async def test_breaker_trips_on_a_streak_and_resets_manually():
    r = risk()
    for profit in (-1, -1, 2, -1):
        r.update_trade_metrics({'success': True, 'profit': profit})
    assert (await r.validate_capital(5))[0]
    for _ in range(2):
        r.update_trade_metrics({'success': True, 'profit': -1})
    ok, reason = await r.validate_capital(5)
    assert not ok and 'consecutive' in reason
    r.reset_circuit_breaker(manual=True)
    assert (await r.validate_capital(5))[0]


@pytest.mark.asyncio
@pytest.mark.parametrize('balance,amount,ok', [
    (400, 5, True), (400, 41, False), (0, 5, False), (400, float('nan'), False), (400, -5, False)])
async def test_capital_checks(balance, amount, ok):
    assert (await risk(balance).validate_capital(amount))[0] is ok


@pytest.mark.asyncio
async def test_live_validation_fails_closed_without_facts():
    ok, reason = await risk().validate_trade(A, 5, chain='base')
    assert not ok and 'safety' in reason.lower()


# ---- token safety -------------------------------------------------------

class Safety(TokenSafetyChecker):
    def __init__(self, goplus=None, honeypot=None):
        super().__init__(cache_ttl=0)
        self.answers = goplus, honeypot

    async def _get(self, url, params):
        goplus, honeypot = self.answers
        if 'token_security' in url:
            return goplus and {'code': 1, 'result': {A: goplus}}
        return honeypot


@pytest.mark.asyncio
async def test_no_source_means_no_live_trade():
    result = await Safety().check(A, 'base')
    assert not result.available and result.reject_reason(live=True)


@pytest.mark.asyncio
async def test_missing_fields_are_not_good_news():
    result = await Safety({'is_honeypot': '0'}).check(A, 'base')
    assert result.reject_reason(live=True)


# ---- discovery ----------------------------------------------------------

def pair(token, chain='base', liquidity=50_000, quote=WETH, address=None):
    return {'chainId': chain, 'dexId': 'uniswap', 'labels': ['v2'],
            'pairAddress': address or token[:-2] + '01',
            'baseToken': {'address': token, 'symbol': 'T', 'name': 'T'},
            'quoteToken': {'address': quote, 'symbol': 'WETH', 'name': 'W'},
            'priceUsd': '1', 'priceNative': '0.0003', 'liquidity': {'usd': liquidity},
            'volume': {'h24': 90_000}, 'txns': {'h24': {'buys': 9, 'sells': 5}}, 'priceChange': {},
            'pairCreatedAt': int(datetime.now(timezone.utc).timestamp() * 1000) - 3_600_000}


class Feed(DexScreenerCollector):
    def __init__(self, handler):
        super().__init__({})
        self.handler, self.calls = handler, []

    async def _make_request(self, endpoint, params=None, base=None):
        self.calls.append(endpoint)
        return self.handler(endpoint)


@pytest.mark.asyncio
async def test_discovery_only_returns_the_asked_chain_and_the_deepest_pool():
    def handler(endpoint):
        if endpoint.startswith('networks/base/'):
            return {'data': [{'relationships': {'base_token': {'data': {'id': f'base_{A}'}}}}]}
        if endpoint.startswith('token-'):
            return [{'chainId': 'solana', 'tokenAddress': 'So1'},
                    {'chainId': 'base', 'tokenAddress': B}]
        if endpoint.startswith('tokens/v1/base/'):
            return [pair(A, liquidity=9_000, address='0x' + '01' * 20),
                    pair(A, liquidity=80_000, address='0x' + '02' * 20),
                    pair(B), pair(B, chain='solana')]
        return None
    feed = Feed(handler)
    found = await feed.get_new_pairs('base', 50)
    assert {p['chain'] for p in found} == {'base'}
    assert {p['token_address'].lower() for p in found} == {A, B}
    assert next(p for p in found if p['token_address'] == A)['liquidity_usd'] == 80_000
    assert not any('solana' in c for c in feed.calls)


@pytest.mark.asyncio
async def test_garbage_answers_do_not_raise():
    for junk in (None, [], {}, {'pairs': None}, {'data': [None, {}]}, [None, 1, {}]):
        assert await Feed(lambda e, j=junk: j).get_new_pairs('base', 10) == []


# ---- Solana helpers -----------------------------------------------------

class _Answer:
    status = 200

    def __init__(self, body):
        self.body = body

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self):
        return self.body


@pytest.mark.asyncio
@pytest.mark.parametrize('err,landed', [
    ({'Ok': None}, True), (None, True), ({'InstructionError': [0, 'Custom']}, False)])
async def test_landed_jito_bundle_is_recognised(err, landed):
    from trading.chains.solana.jito_bundle import JitoClient
    client = JitoClient()

    class Session:
        def post(self, *a, **k):
            return _Answer({'result': {'value': [
                {'confirmation_status': 'confirmed', 'slot': 1, 'err': err}]}})
    client.session = Session()
    assert await client._confirm_bundle('b' * 20, 'https://x', 2) is landed


# ---- contract -----------------------------------------------------------

def test_receiver_contract_keeps_its_guards_and_abi():
    source = (ROOT / 'contracts/FlashLoanArbitrage.sol').read_text()
    for needle in ('msg.sender == address(POOL)', 'initiator == address(this)',
                   'returned >= owed + minProfit', 'function acceptOwnership'):
        assert needle in source
    assert '.transfer(owner' not in source, 'USDT-style tokens need the low-level call'


# ---- live executor ------------------------------------------------------

def test_pause_blocks_live_buys_only_and_kill_switch_blocks_both(tmp_path, monkeypatch):
    from trading.executors.base_executor import TradeExecutor
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', False)
    (tmp_path / 'logs').mkdir()
    executor = TradeExecutor({'chain': 'base', 'private_key': '0x' + '11' * 32,
                              'DRY_RUN': False})
    assert not executor._gated('buy') and not executor._gated('sell')
    (tmp_path / 'logs' / '.pause_dex').write_text('')
    assert executor._gated('buy') and not executor._gated('sell')
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', True)
    assert executor._gated('buy') and executor._gated('sell')
    default = TradeExecutor({'chain': 'base', 'private_key': '0x' + '11' * 32})
    assert default.dry_run is True


# ---- receipts and broadcast answers --------------------------------------

def executor():
    from trading.executors.base_executor import TradeExecutor
    ex = TradeExecutor({'chain': 'base', 'private_key': '0x' + '11' * 32})
    ex.weth, ex.wallet_address = WETH, '0x' + '22' * 20

    async def scale(token):
        return 10 ** 18
    ex._scale = scale
    return ex


def log_entry(address, topic, amount, sender=None, to=None):
    topics = [topic] + ['0x' + a[2:].rjust(64, '0') for a in (sender, to) if a]
    return {'address': address, 'topics': topics, 'data': '0x' + amount.to_bytes(32, 'big').hex()}


@pytest.mark.asyncio
@pytest.mark.parametrize('unwrap', ['withdrawal', 'burn'])
async def test_sale_proceeds_exclude_the_tokens_own_fee_swap(unwrap):
    from trading.executors.base_executor import TRANSFER_TOPIC, WITHDRAWAL_TOPIC, TradeOrder
    ex, router, token = executor(), '0x' + '33' * 20, '0x' + '44' * 20

    def unwrapped(amount):
        if unwrap == 'withdrawal':
            return log_entry(WETH, WITHDRAWAL_TOPIC, amount, router)
        return log_entry(WETH, TRANSFER_TOPIC, amount, router, '0x' + '00' * 20)
    receipt = {'status': 1, 'gasUsed': 1, 'effectiveGasPrice': 1, 'logs': [
        unwrapped(7 * 10 ** 17),
        log_entry(token, TRANSFER_TOPIC, 5 * 10 ** 18, ex.wallet_address, router),
        unwrapped(10 ** 17)]}
    result = await ex._decode(TradeOrder(token_address=token, side='sell'), '0x1', receipt, 0)
    assert result.success and result.native_amount == pytest.approx(0.1)
    assert result.token_amount == pytest.approx(5)


def test_only_an_explicit_node_error_means_the_transaction_is_not_out():
    import json as jsonlib

    from web3.exceptions import BadResponseFormat
    refused = executor()._refused
    node = RuntimeError('insufficient funds')
    node.rpc_response = {'error': {'code': -32000, 'message': 'insufficient funds'}}
    assert refused(node) and refused(ValueError({'code': -32000, 'message': 'nonce too low'}))
    assert not refused(ValueError({'code': -32000, 'message': 'already known'}))
    for lost in (TimeoutError(), ConnectionError(), BadResponseFormat('?'),
                 jsonlib.JSONDecodeError('x', '<html>', 0)):
        assert not refused(lost)


@pytest.mark.asyncio
async def test_garbled_broadcast_answer_waits_for_the_receipt(monkeypatch):
    from types import SimpleNamespace

    from web3.exceptions import BadResponseFormat
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', False)
    ex = executor()
    monkeypatch.setattr(ex, '_gated', lambda side: False)
    tx = {'to': WETH, 'value': 0, 'gas': 21000, 'gasPrice': 1, 'nonce': 0, 'chainId': 8453}

    def answer(error):
        def send(raw):
            raise error
        ex.w3 = SimpleNamespace(eth=SimpleNamespace(send_raw_transaction=send))
        return ex._sign_and_send(tx, 'sell', None, 0)
    assert (await answer(BadResponseFormat('?'))).startswith('0x')
    with pytest.raises(ValueError):
        await answer(ValueError({'code': -32000, 'message': 'nonce too low'}))
