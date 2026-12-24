"""Reported results, settings writer and close requests of the dashboard."""
import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

from auth.models import UserRole
from monitoring import enhanced_dashboard as ed
from monitoring import module_stats
from monitoring.analytics_routes import performance

ADMIN = SimpleNamespace(id=1, username='a', role=UserRole.ADMIN)
OPERATOR = SimpleNamespace(id=2, username='o', role=UserRole.OPERATOR)


def _dashboard(pool=None):
    dashboard = ed.DashboardEndpoints.__new__(ed.DashboardEndpoints)
    dashboard.db = SimpleNamespace(pool=pool) if pool else None
    dashboard.db_pool = pool
    dashboard._audit_user_is_text = False
    return dashboard


# ---------------------------------------------------------------- settings
class SettingsConn:
    def __init__(self, old):
        self.old, self.writes = old, []

    async def fetchrow(self, *args):
        return self.old

    async def execute(self, sql, *args):
        self.writes.append(args)


def _row(value, value_type):
    return {'value': value, 'value_type': value_type, 'is_editable': True}


async def test_live_switches_are_admin_only():
    conn = SettingsConn(_row('true', 'bool'))
    write = _dashboard()._write_setting
    with pytest.raises(ValueError, match='admin'):
        await write(conn, 'sniper_config', 'dry_run', False, OPERATOR, 'ip')
    assert not conn.writes
    assert await write(conn, 'sniper_config', 'dry_run', False, ADMIN, 'ip') == 'updated'
    assert conn.writes[0][2] == 'false' and conn.writes[0][4] == ADMIN.id


async def test_settings_keep_their_type():
    write = _dashboard()._write_setting
    with pytest.raises(ValueError):
        await write(SettingsConn(_row('true', 'bool')), 'x', 'dry_run', 'maybe', ADMIN, 'ip')
    with pytest.raises(ValueError):
        await write(SettingsConn(_row('0.05', 'float')), 'x', 'amount', 'NaN', ADMIN, 'ip')
    assert await write(SettingsConn(None), 'x', 'typo', 1, ADMIN, 'ip') == 'missing'
    with pytest.raises(ValueError):
        await write(SettingsConn(None), 'x', 'a; b', 1, ADMIN, 'ip', create=True)


@pytest.mark.parametrize('config_type, key', [
    ('live_gate_config', 'allow_unproven_sniper'), ('capital_guard', 'capital_base_usd'),
    ('copytrading_config', 'target_wallets'), ('advisor_config', 'advisor_fonoloji_base_url'),
    ('execution_gateway', 'private_rpc_url_base'), ('advisor_config', 'advisor_telegram_bot_token'),
])
async def test_guards_destinations_and_credentials_are_admin_only(config_type, key):
    conn = SettingsConn(_row('old', 'string'))
    with pytest.raises(ValueError, match='admin'):
        await _dashboard()._write_setting(conn, config_type, key, 'new', OPERATOR, 'ip')
    assert not conn.writes


async def test_saving_an_unchanged_page_is_not_a_change():
    write = _dashboard()._write_setting
    # An operator may save the page that shows these, as long as they stay the same.
    assert await write(SettingsConn(_row('["a","b"]', 'json')), 'copytrading_config', 'target_wallets',
                       ['a', 'b'], OPERATOR, 'ip') == 'unchanged'
    assert await write(SettingsConn(_row('', 'float')), 'advisor_config', 'optional_limit',
                       '', OPERATOR, 'ip') == 'unchanged'
    for value in (ed._SECRET_MASK, ''):
        conn = SettingsConn(_row('123:real', 'string'))
        assert await write(conn, 'advisor_config', 'advisor_telegram_bot_token', value, ADMIN, 'ip') == 'unchanged'
        assert not conn.writes


async def test_settings_never_show_a_stored_credential():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row = {'config_type': 'advisor_config', 'key': 'advisor_telegram_bot_token', 'value': '123:real',
           'value_type': 'string', 'description': '', 'is_editable': True, 'requires_restart': False,
           'updated_at': now, 'updated_by': 1}

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield SimpleNamespace(fetch=fetch)

    async def fetch(*args):
        return [row]

    async def history(limit):
        return [{'key': row['key'], 'old_value': '', 'new_value': '123:real', 'timestamp': now}]

    dashboard = _dashboard(Pool())
    dashboard.config_mgr = SimpleNamespace(get_config_history=history)
    request = SimpleNamespace(match_info={'config_type': 'advisor_config'})
    for handler in (dashboard.api_config_get, dashboard.api_get_settings, dashboard.api_settings_history,
                    dashboard.api_get_advisor_settings):
        response = await handler(request)
        assert response.status == 200 and '123:real' not in response.text and ed._SECRET_MASK in response.text


def test_guess_value():
    assert [ed._guess_value(v) for v in ('True', '12', '-0.5', '1.2.3', '0xabc', None)] == [
        True, 12, -0.5, '1.2.3', '0xabc', None]


# --------------------------------------------------------------- responses
def test_api_bodies_are_valid_json_and_hide_internals():
    request = SimpleNamespace(method='GET', path='/api/x')
    body = ed._clean_api_response(request, web.json_response({'pnl': float('nan')})).body
    assert json.loads(body, parse_constant=pytest.fail) == {'pnl': None}
    failed = ed._clean_api_response(request, web.json_response({'error': 'relation "x" does not exist'}, status=500))
    assert b'relation' not in failed.body
    noted = ed._clean_api_response(request, web.json_response({'error': 'https://u:p4ssword@h down'}, status=503))
    assert b'p4ssword' not in noted.body


def test_token_names_cannot_become_spreadsheet_formulas():
    assert ed._spreadsheet_text('=HYPERLINK("http://evil")')[0] == "'"
    assert ed._spreadsheet_text('PEPE') == 'PEPE'


def test_database_rows_serialise():
    row = {'at': datetime(2026, 1, 2), 'id': uuid.UUID(int=1), 'n': Decimal('1.5')}
    assert json.loads(ed._json_text(row)) == {'at': '2026-01-02T00:00:00Z', 'id': str(uuid.UUID(int=1)), 'n': 1.5}


async def test_dashboard_routes():
    """Every mutating route is gated, and nothing can invent a trade result."""
    from auth.route_authz import audit_mutating_routes
    dashboard = ed.DashboardEndpoints(config={})
    assert audit_mutating_routes(dashboard.app) == []
    paths = {r.resource.canonical for r in dashboard.app.router.routes() if r.resource}
    assert '/api/bot/emergency-exit' in paths
    assert not [p for p in paths if 'reconcile' in p]


# ------------------------------------------------------------ sniper close
class TradePool:
    def __init__(self, *ids):
        self.rows = [{'trade_id': i} for i in ids]

    async def fetch(self, *args):
        return self.rows


async def test_sniper_close_is_done_by_the_sniper_or_reported(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('logs').mkdir()
    dashboard = _dashboard(TradePool('t1', '../../evil'))
    dashboard.SNIPER_CLOSE_WAIT_S = 1
    response = await dashboard._request_sniper_close('mint')
    assert response.status == 503 and not list(Path('logs').iterdir())

    async def sniper():
        while not Path('logs/.close_sniper_t1').exists():
            await asyncio.sleep(0.01)
        Path('logs/.close_sniper_t1').unlink()

    dashboard.SNIPER_CLOSE_WAIT_S = 3
    response, _ = await asyncio.gather(dashboard._request_sniper_close('mint'), sniper())
    assert response.status == 202


# ----------------------------------------------------------------- results
def test_performance_maths():
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    trades = [{'pnl': p, 'closed_at': now, 'opened_at': None} for p in (10.0, -20.0, 5.0)]
    result = performance(trades, 100.0)
    assert result['total_pnl'] == -5 and result['win_rate'] == 66.67
    assert result['profit_factor'] == 0.75 and result['max_drawdown'] == round(20 / 110 * 100, 2)


def test_sharpe_counts_idle_days():
    def trades(gap):
        return [{'pnl': p, 'closed_at': datetime(2026, 1, 1 + i * gap, tzinfo=timezone.utc), 'opened_at': None}
                for i, p in enumerate((10.0, 5.0, 8.0))]
    assert performance(trades(10), 100.0)['sharpe_ratio'] < performance(trades(1), 100.0)['sharpe_ratio'] / 2


@asynccontextmanager
async def _database():
    asyncpg = pytest.importorskip('asyncpg')
    try:
        conn = await asyncpg.connect(
            host=os.getenv('DB_HOST', '127.0.0.1'), port=int(os.getenv('DB_PORT', 5432)),
            database=os.getenv('DB_NAME', 'tradingbot'), user=os.getenv('DB_USER', 'bot_user'),
            password=os.getenv('DB_PASSWORD', ''), timeout=3)
    except Exception as e:
        pytest.skip(f'no usable Postgres: {e}')
    try:
        yield conn
    finally:
        await conn.close()


class OneConnPool:
    def __init__(self, conn):
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        async with self.conn.transaction():
            yield self.conn


async def test_results_keep_live_and_paper_apart_and_skip_phantom_rows():
    async with _database() as conn:
        outer = conn.transaction()
        await outer.start()
        try:
            if not await conn.fetchval("SELECT to_regclass('futures_trades')"):
                pytest.skip('database is not migrated')
            await conn.execute("DELETE FROM futures_trades")
            for pnl, paper, meta in ((7, True, None), (-3, False, None), (500, False, '{"excluded": true}'),
                                     ('NaN', True, None)):
                await conn.execute("""
                    INSERT INTO futures_trades (symbol, side, entry_price, exit_price, size, notional_value,
                        pnl, pnl_pct, net_pnl, entry_time, exit_time, is_simulated, metadata)
                    VALUES ('BTCUSDT', 'long', 1, 1, 1, 1, $1::text::numeric, 0, $1::text::numeric,
                        NOW() - INTERVAL '1 hour', NOW(), $2, $3::jsonb)""", str(pnl), paper, meta)
            pool = OneConnPool(conn)
            stats = (await module_stats.fetch_module_stats(pool, ('futures',)))['futures']
            assert stats['live']['pnl'] == stats['live']['pnl_today'] == -3
            assert stats['paper']['pnl'] == stats['paper']['pnl_7d'] == 7
            book, trades = await module_stats.closed_trades(pool, 'futures')
            assert book == 'live' and [t['pnl'] for t in trades] == [-3]
            book, trades = await module_stats.closed_trades(pool, 'futures', book='paper', hours=24)
            assert sorted(t['pnl'] for t in trades) == [0, 7]
        finally:
            await outer.rollback()
