"""Dashboard and deployment: regressions found by attacking a running copy."""
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from auth.csrf import csrf_middleware_factory
from auth.models import UserRole
from monitoring import enhanced_dashboard as ed
from monitoring import rpc_pool_routes
from monitoring.telegram_bot import TelegramBotController
from security.redaction import redact_secrets

ROOT = Path(__file__).resolve().parents[2]
ADMIN = SimpleNamespace(id=1, username='a', role=UserRole.ADMIN)
OPERATOR = SimpleNamespace(id=2, username='o', role=UserRole.OPERATOR)
KEY = 'abcd1234' * 4


def _dashboard(pool=None):
    dashboard = ed.DashboardEndpoints.__new__(ed.DashboardEndpoints)
    dashboard.db = SimpleNamespace(pool=pool) if pool else None
    dashboard.db_pool = pool
    dashboard._audit_user_is_text = False
    return dashboard


class Conn:
    """fetchrow answers with ``row``; writes are kept."""
    def __init__(self, row=None):
        self.row, self.writes = row, []

    async def fetchrow(self, *_):
        return self.row

    async def execute(self, _, *args):
        self.writes.append(args)


@pytest.mark.parametrize('text', [
    f'GET https://api.example.com/x?token={KEY}',
    f'wss://node.example.com/?dkey={KEY}&network=eth',
    f'https://discord.com/api/webhooks/123456789/{KEY}',
    f'https://rpc.ankr.com/eth/{KEY}',
    f'https://solana-mainnet.api.syndica.io/api-token/{KEY}',
    f'Authorization: Basic {KEY}',
    f'bad key AIza{KEY}',
    f'private key 0x{KEY * 2} rejected',
])
def test_provider_credentials_are_redacted(text):
    assert KEY not in redact_secrets(text)


@pytest.mark.parametrize('text', [
    f'sold token={KEY}', f'tx 0x{KEY * 2} mined', f'https://etherscan.io/tx/0x{KEY * 2}', 'Basic settings loaded',
])
def test_public_identifiers_stay_readable(text):
    assert redact_secrets(text) == text


@pytest.mark.parametrize('config_type, key', [
    ('allocation_guard_config', 'budget_usd_dex'), ('allocation_guard_config', 'enabled'),
    ('polymarket_config', 'funder_address'),
])
async def test_budgets_and_receiving_addresses_are_admin_only(config_type, key):
    conn = Conn({'value': 'old', 'value_type': 'string', 'is_editable': True})
    with pytest.raises(ValueError, match='admin'):
        await _dashboard()._write_setting(conn, config_type, key, 'new', OPERATOR, 'ip')
    assert not conn.writes


async def test_only_optional_numbers_can_be_cleared():
    row = {'value': '5', 'value_type': 'float', 'is_editable': True}
    conn = Conn(row)
    write = _dashboard()._write_setting
    assert await write(conn, 'futures_risk', 'max_total_exposure', None, ADMIN, 'ip') == 'updated'
    assert conn.writes[0][2] == ''
    with pytest.raises(ValueError):
        await write(Conn(row), 'futures_risk', 'max_daily_loss_usd', None, ADMIN, 'ip')


@pytest.mark.parametrize('query, ok', [
    ('limit=50&offset=0', True), ('days=0.5', True), ('min_pnl=-20&max_pnl=', True),
    ('limit=-1', False), ('limit=abc', False), ('limit=', False), ('limit=99999999999999999999', False),
    ('days=nan', False), ('hours=1e400', False), ('symbol=%00', False),
])
async def test_unusable_query_values_are_a_client_error(query, ok):
    async def handler(request):
        return web.json_response({'ok': True})

    response = await _through_error_middleware(f'/api/x?{query}', handler)
    assert response.status == (200 if ok else 400)


async def _through_error_middleware(path, handler):
    app = web.Application(middlewares=[_dashboard().error_handler_middleware])
    app.router.add_get('/api/x', handler)
    async with TestClient(TestServer(app)) as client:
        async with client.get(path) as response:
            await response.read()
            return response


async def test_another_site_cannot_log_a_browser_in():
    async def login(request):
        return web.json_response({'ok': True})

    app = web.Application(middlewares=[csrf_middleware_factory])
    app.router.add_post('/api/auth/login', login)
    async with TestClient(TestServer(app)) as client:
        async with client.post('/api/auth/login', data='{}', headers={'Content-Type': 'text/plain'}) as r:
            assert r.status == 415
        async with client.post('/api/auth/login', json={}) as r:
            assert r.status == 200


async def test_probe_does_not_connect_to_this_host(monkeypatch):
    """Not even when the URL looked fine when it was checked."""
    async def passed(*_):
        return None

    async def answer(request):
        raise AssertionError('reached the loopback server')

    app = web.Application()
    app.router.add_get('/', answer)
    app.router.add_post('/', answer)
    monkeypatch.setattr(rpc_pool_routes, '_check_url', passed)
    async with TestServer(app) as server:
        async with rpc_pool_routes._probe_session() as session:
            for scheme in ('http', 'ws'):
                with pytest.raises((OSError, rpc_pool_routes.aiohttp.ClientError)):
                    await rpc_pool_routes.RPCPoolRoutes._request_endpoint(
                        session, f'{scheme}://127.0.0.1:{server.port}/', 'ETHEREUM_RPC')
    allowed = rpc_pool_routes._probe_socket((socket.AF_INET, socket.SOCK_STREAM, 6, '', ('10.0.0.5', 8545)))
    allowed.close()  # an own node on the local network


async def test_wallet_discovery_is_not_open_to_viewers():
    source = (ROOT / 'monitoring/enhanced_dashboard.py').read_text()
    route = source[source.index("'/api/copytrading/discover'"):][:140]
    assert 'require_operator' in route


async def test_error_messages_leave_without_credentials(monkeypatch):
    bot, sent = TelegramBotController.__new__(TelegramBotController), []
    bot.module_name, bot.db_pool = 'dex', None

    async def send(text):
        sent.append(text)

    def no_engine(**_):
        raise RuntimeError

    bot._send_message = send
    monkeypatch.setattr('monitoring.notification_engine.get_engine', no_engine)
    await bot.notify_error(f'connect to https://node.example/v2/{KEY} failed')
    assert len(sent) == 1 and KEY not in sent[0]


async def test_ai_close_needs_an_open_position(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'logs').mkdir()

    class Pool:
        async def fetchval(self, sql, trade_id):
            return 1 if trade_id == 'open-1' else None

    async def close(trade_id):
        request = make_mocked_request('POST', '/', match_info={'trade_id': trade_id})
        request['user'] = OPERATOR
        return (await _dashboard(Pool()).api_close_ai_position(request)).status

    assert await close('gone') == 404 and await close('../../x') == 400
    assert not list((tmp_path / 'logs').iterdir())
    assert await close('open-1') == 202
    assert (tmp_path / 'logs' / '.close_ai_open-1').exists()


def test_image_leaves_out_every_file_name_git_treats_as_secret():
    ignored = (ROOT / '.dockerignore').read_text().split()
    for name in ('**/.env', '**/*.p12', '**/*.pfx', '**/*.fernet', '**/private_key.txt', '**/mnemonic.txt',
                 '**/seed_phrase.txt', '**/wallet_keys.json', 'backup/'):
        assert name in ignored


def test_pages_show_what_the_endpoints_report():
    pages = {name: (ROOT / 'dashboard/templates' / name).read_text() for name in (
        'settings_ai.html', 'dashboard_ai.html', 'dashboard_copytrading.html', 'module_panel.html',
        'performance_polymarket.html')}
    assert 'yellow:' in pages['settings_ai.html']
    assert '/api/ai/positions/' in pages['dashboard_ai.html']
    assert 'bookBadge(stats.basis)' in pages['dashboard_copytrading.html']
    assert '/api/sentinel/anomalies' in pages['module_panel.html']
    assert 'body.settlement' in pages['performance_polymarket.html'] and 'net_' in pages['performance_polymarket.html']


async def test_a_few_days_are_not_scaled_up_to_a_year():
    from datetime import datetime, timedelta, timezone
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    async def metrics(days):
        rows = [{'profit_loss': (-1) ** d * (d + 1), 'exit_timestamp': start + timedelta(days=d)} for d in range(days)]

        class Pool:
            async def fetch(self, *_):
                return rows

        dashboard = _dashboard(Pool())
        dashboard.config_mgr = SimpleNamespace(get_portfolio_config=lambda: SimpleNamespace(initial_balance=1000.0))
        response = await dashboard.api_performance_metrics(make_mocked_request('GET', '/api/performance/metrics'))
        return json.loads(response.body)['data']['historical']

    short, long = await metrics(5), await metrics(60)
    names = ('sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'annual_volatility')
    assert all(short[n] is None for n in names) and all(long[n] is not None for n in names)
    assert 0 < long['annual_volatility'] < 200
