"""What the dashboard shows and changes: results, settings maps, closes, catalog."""
import asyncio
import importlib.util
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web
from jinja2 import Environment, FileSystemLoader

from config.pool_engine import PoolEngine
from core.db_maintenance import RETENTION
from monitoring import control_plane, module_stats
from monitoring import enhanced_dashboard as ed
from monitoring.auth_routes import AuthRoutes
from monitoring.test_runner_routes import TEST_CATALOG
from tests.unit.test_g_websec_dashboard import OPERATOR, OneConnPool, _dashboard, _database

ROOT = Path(__file__).resolve().parents[2]


class _Rolled:
    """A migrated database whose changes are undone at the end."""
    async def __aenter__(self):
        self.ctx = _database()
        self.conn = await self.ctx.__aenter__()
        self.tx = self.conn.transaction()
        await self.tx.start()
        if not await self.conn.fetchval("SELECT to_regclass('advisor_sim_positions')"):
            await self.__aexit__(None, None, None)
            pytest.skip('database is not migrated')
        return self.conn

    async def __aexit__(self, *exc):
        await self.tx.rollback()
        await self.ctx.__aexit__(None, None, None)


def _body(response):
    return json.loads(response.text)


# ---------------------------------------------------------------- test runner
def test_every_test_runner_command_still_exists():
    ids = [e['id'] for e in TEST_CATALOG]
    assert len(ids) == len(set(ids))
    for entry in TEST_CATALOG:
        if 'cmd' not in entry:
            continue
        line = ' '.join(entry['cmd'])
        for path in re.findall(r'(?<![\w./-])([\w-]+(?:/[\w.-]+)+\.(?:py|sh|html|js|sql|md))\b', line):
            assert (ROOT / path).is_file(), (entry['id'], path)
        for module in re.findall(r'(?:^|[\s;"\'])(?:-m|import|from)\s+([a-z_][\w.]*)', line):
            top = module.split('.')[0]
            if (ROOT / top).is_dir():
                target = ROOT / module.replace('.', '/')
                assert target.is_dir() or target.with_suffix('.py').is_file(), (entry['id'], module)
            else:
                assert importlib.util.find_spec(top), (entry['id'], module)


def test_test_runner_probes_have_a_route():
    routes = [r.get_info() for r in ed.DashboardEndpoints(config={}).app.router.resources()]
    for entry in TEST_CATALOG:
        if entry['kind'] != 'probe':
            continue
        endpoint = entry['endpoint'].split('?')[0]
        path = '/' + endpoint[3:].lstrip('/') if endpoint.startswith('../') else '/api/' + endpoint.lstrip('/')
        if path == '/api/credentials':
            continue  # registered at startup, once the database is connected
        assert any(i.get('path') == path or (i.get('pattern') and i['pattern'].fullmatch(path))
                   for i in routes), (entry['id'], path)


async def test_test_runner_queries_run_on_the_schema():
    async with _Rolled() as conn:
        for entry in TEST_CATALOG:
            if entry['kind'] == 'db_query':
                try:
                    async with conn.transaction():
                        await conn.fetch(entry['sql'])
                except Exception as e:
                    pytest.fail(f"{entry['id']}: {e}")


# ---------------------------------------------------------------- results
def test_usd_puts_the_sign_before_the_dollar():
    assert [module_stats.usd(v) for v in (-7.5, 0, 1234.567)] == ['-$7.50', '$0.00', '$1,234.57']


async def test_failed_copy_costs_gas_but_is_not_a_trade():
    async with _Rolled() as conn:
        await conn.execute("DELETE FROM copytrading_trades")
        for i, (status, pnl) in enumerate((('closed', 5), ('failed', -1), ('pending', 0), ('open', 0))):
            await conn.execute("""
                INSERT INTO copytrading_trades (trade_id, token_address, chain, source_wallet, side, amount,
                    entry_price, entry_usd, status, profit_loss, is_simulated, entry_timestamp, exit_timestamp)
                VALUES ($1, 'mint', 'ethereum', 'leader', 'buy', 1, 1, 10, $2::text, $3::text::numeric, TRUE,
                    NOW(), CASE WHEN $2::text IN ('closed', 'failed') THEN NOW() END)""", f't{i}', status, str(pnl))
        pool = OneConnPool(conn)
        book = (await module_stats.fetch_module_stats(pool, ('copy',)))['copy']['paper']
        assert (book['trades'], book['wins'], book['pnl']) == (1, 1, 4)
        stats = _body(await _dashboard(pool).api_get_copytrading_trades(SimpleNamespace(query={})))
        totals = stats.get('stats') or stats.get('aggregate_stats')
        assert (totals['total_trades'], totals['total_pnl'], totals['win_rate']) == (2, 4, 100)


async def test_open_copy_with_an_exit_request_is_shown_as_closing():
    async with _Rolled() as conn:
        await conn.execute("DELETE FROM copytrading_trades")
        await conn.execute("DELETE FROM copytrading_positions")
        await conn.execute("""
            INSERT INTO copytrading_trades (trade_id, token_address, chain, source_wallet, side, amount,
                entry_price, entry_usd, status, is_simulated, entry_timestamp, metadata)
            VALUES ('t', '0xabc', 'ethereum', 'leader', 'buy', 1, 1, 10, 'open', TRUE, NOW(),
                '{"exit": {"reason": "manual"}}')""")
        shown = _body(await _dashboard(OneConnPool(conn)).api_get_copytrading_positions(SimpleNamespace(query={})))
        assert [p['status'] for p in shown['positions']] == ['closing']


async def test_ai_performance_uses_the_stored_result_of_one_book():
    async with _Rolled() as conn:
        await conn.execute("DELETE FROM ai_trades")
        for i, (pnl, paper, meta) in enumerate(((9, True, None), (-2, False, None),
                                                (500, False, '{"excluded": true}'))):
            await conn.execute("""
                INSERT INTO ai_trades (trade_id, token_symbol, chain, side, entry_price, exit_price, amount, entry_usd,
                    profit_loss, status, is_simulated, entry_timestamp, exit_timestamp, metadata)
                VALUES ($1, 'BTC', 'bybit', 'sell', 100, 90, 1, 100, $2::text::numeric, 'closed', $3,
                    NOW() - INTERVAL '1 hour', NOW(), $4::jsonb)""", f'a{i}', str(pnl), paper, meta)
        metrics = _body(await _dashboard(OneConnPool(conn)).api_get_ai_performance(None))['metrics']
        assert (metrics['basis'], metrics['trades'], metrics['total_pnl'], metrics['win_rate']) == ('live', 1, -2, 0)


@pytest.mark.parametrize('calls, colour', [
    ([None, None], 'green'), ([None, 'timeout'], 'yellow'), (['timeout', 'timeout'], 'red'),
    (['not_found_error', None], 'red'), ([None, 'not_found_error'], 'yellow'),
])
async def test_ai_model_health_colour(calls, colour):
    async with _Rolled() as conn:
        await conn.execute("DELETE FROM ai_analysis_logs")
        columns = {r['column_name'] for r in await conn.fetch(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'ai_analysis_logs'")}
        assert {'provider', 'success', 'error_code', 'created_at'} <= columns
        for age, error in enumerate(calls):
            await conn.execute("""
                INSERT INTO ai_analysis_logs (provider, model, success, error_code, created_at)
                VALUES ('anthropic', 'm', $1, $2, NOW() - make_interval(mins => $3))""",
                               error is None, error, age)
        health = _body(await _dashboard(OneConnPool(conn)).api_get_ai_model_health(None))
        assert health['status'] == colour


async def test_polymarket_reports_settled_results_and_net_returns():
    async with _Rolled() as conn:
        await conn.execute("DELETE FROM polymarket_trades")
        await conn.execute("DELETE FROM polymarket_signal_outcomes")
        for status, paper, pnl in (('simulated', True, 1.5), ('simulated', True, None),
                                   ('live_failed', True, None), ('live_filled', False, -2)):
            await conn.execute("""
                INSERT INTO polymarket_trades (market_id, strategy, side, outcome, price, size_usd, status,
                    is_simulated, realized_pnl_usd, settled_at)
                VALUES ('m', 'neg_risk_no_basket', 'BUY', 'NO', 0.5, 10, $1, $2, $3::text::numeric,
                    CASE WHEN $3::text IS NOT NULL THEN NOW() END)""", status, paper, None if pnl is None else str(pnl))
        body = _body(await _dashboard(OneConnPool(conn)).api_polymarket_performance(SimpleNamespace(query={})))
        assert body['settlement'] == {
            'paper': {'settled': 1, 'open': 1, 'wins': 1, 'realized_pnl': 1.5},
            'live': {'settled': 1, 'open': 0, 'wins': 0, 'realized_pnl': -2.0}}


# ---------------------------------------------------------------- status
async def test_status_comes_from_the_process_not_from_trades():
    dashboard = _dashboard()

    async def runtime(module):
        return {'enabled': module != 'off', 'running': module == 'up'}
    dashboard._resolve_module_runtime = runtime
    assert [await dashboard._module_badge(m) for m in ('off', 'up', 'down')] == ['Disabled', 'Online', 'Offline']


def test_modules_are_probed_on_their_own_port():
    dashboard = _dashboard()
    ports = {}
    for module in ('orchestrator_ai', 'portfolio_allocator', 'capital_guard', 'trend_desk', 'copy_trading'):
        spec = ed.DashboardEndpoints._RUNTIME_STATUS_MODULES.get(module) or dashboard._aux_runtime_spec(module)
        ports[module] = spec['port_env'][1]
    assert ports['copy_trading'] == 8088
    assert sorted(ports.values()) == [8088, 8106, 8107, 8108, 8109]


# ---------------------------------------------------------------- settings
async def test_module_settings_follow_what_the_engine_reads():
    async with _Rolled() as conn:
        dashboard = _dashboard(OneConnPool(conn))
        saved = []

        async def save(request, items, **kwargs):
            saved.append((list(items), kwargs))
            return web.json_response({'success': True})
        dashboard._save_module_settings = save

        def request(**data):
            async def read():
                return data
            return SimpleNamespace(json=read, __getitem__=None)
        await dashboard.api_save_futures_settings(request(
            futures_live_entries_suppressed=False, futures_no_such_knob=1))
        await dashboard.api_save_solana_settings(request(solana_no_such_knob=1))
        (futures, options), (solana, solana_options) = saved
        assert [(t, k) for t, k, _ in futures] == [('futures_config', 'entries_suppressed')]
        assert options['ignored'] == ['futures_no_such_knob']
        assert not solana and solana_options['ignored'] == ['solana_no_such_knob']


async def test_the_live_entry_switch_is_admin_only():
    class Conn:
        async def fetchrow(self, *_):
            return {'value': 'true', 'value_type': 'bool', 'is_editable': True}
    with pytest.raises(ValueError, match='admin'):
        await _dashboard()._write_setting(Conn(), 'futures_config', 'entries_suppressed', False, OPERATOR, 'ip')


# ---------------------------------------------------------------- closes
def _sim(**changes):
    return {'symbol': 'X', 'market': 'crypto', 'direction': 'long', 'horizon': 'short', 'entry_price': 100,
            'current_price': 110, 'notional_usd': 1000, 'pnl_pct': 9.8, 'pnl_usd': 98.0, 'cost_bps': 20,
            'entry_fx': None, **changes}


def test_a_simulation_closed_by_hand_is_net_of_cost_and_fx():
    close = ed._advisor_close_values
    assert close(_sim(), None) == close(_sim(), 110.0) == (110, 9.8, 98.0)
    assert close(_sim(), 90.0) == (90, -10.2, -102.0)
    assert close(_sim(direction='short'), 90.0) == (90, 9.8, 98.0)
    assert close(_sim(current_price=None, pnl_pct=None, pnl_usd=None), None) == (None, None, None)
    # Lira asset: 10% up at 40 -> 44 TRY per USD is flat in dollars, less the cost.
    lira = _sim(market='bist', entry_fx=40, pnl_pct=-0.2, pnl_usd=-2.0)
    assert close(lira, 121.0) == (121, 9.8, 98.0)
    assert close({**lira, 'current_price': None, 'pnl_pct': None}, 121.0) == (121, None, None)


async def test_bulk_close_keeps_the_net_mark():
    async with _Rolled() as conn:
        await conn.execute("DELETE FROM advisor_sim_positions")
        for symbol, price, pct, pnl in (('X', 110, 9.8, 98), ('Y', None, None, None)):
            await conn.execute("""
                INSERT INTO advisor_sim_positions (symbol, market, channel, direction, horizon, entry_price,
                    current_price, pnl_pct, pnl_usd, notional_usd, status)
                VALUES ($4, 'crypto', 'crypto', 'long', 'short', 100, $1::text::numeric, $2::text::numeric,
                    $3::text::numeric, 1000, 'open')""", *(None if v is None else str(v) for v in (price, pct, pnl)), symbol)
        body = _body(await _dashboard(OneConnPool(conn)).api_close_advisor_channel_sims(
            SimpleNamespace(match_info={'channel': 'crypto'})))
        assert body['closed'] == 2
        rows = await conn.fetch("SELECT pnl_usd FROM advisor_sim_positions WHERE status = 'closed' ORDER BY id")
        assert [r['pnl_usd'] for r in rows] == [98, None]


async def test_emergency_exit_asks_flag_driven_modules_to_sell(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', False, raising=False)
    open_rows = {'sniper_trades': ['s1', '../../evil'], 'trades': ['7'], 'copytrading_trades': []}

    class Conn:
        async def fetch(self, sql):
            return [{'id': i} for table, ids in open_rows.items() if f'FROM {table} ' in sql for i in ids]

        async def fetchval(self, sql, *args):
            if not args:
                return 0
            return sum(i in args[0] for table, ids in open_rows.items() if f'FROM {table} ' in sql for i in ids)

    async def unreachable(session, module, *_):
        return {'module': module, 'success': False, 'message': ''}

    async def sniper():
        flag = Path('logs/.close_sniper_s1')
        while not flag.exists():
            await asyncio.sleep(0.01)
        assert not control_plane.killswitch_active()
        flag.unlink()
        open_rows['sniper_trades'].remove('s1')

    monkeypatch.setattr(control_plane, '_close_all', unreachable)
    monkeypatch.setattr(control_plane, 'set_global_kill_switch', lambda on: None)
    seller = asyncio.create_task(sniper())
    result = await control_plane.emergency_exit(OneConnPoolStub(Conn()), 'test', close_timeout=2)
    await asyncio.wait_for(seller, 1)
    done = {c['module']: c['success'] for c in result['close_requests']}
    assert done['sniper'] and done['copy_trading'] and not done['dex']
    assert control_plane.killswitch_active()
    # The request nobody took must not sell after the kill switch is reset.
    assert not list(Path('logs').glob('.close_*'))


class OneConnPoolStub:
    def __init__(self, conn):
        self.conn = conn

    def acquire(self):
        conn = self.conn

        class Ctx:
            async def __aenter__(self):
                return conn

            async def __aexit__(self, *exc):
                return False
        return Ctx()


# ---------------------------------------------------------------- pages, sentinel, upkeep
async def test_users_page_is_a_template():
    app = web.Application()
    routes = AuthRoutes(app, None)
    app['jinja_env'] = Environment(loader=FileSystemLoader(str(ROOT / 'dashboard/templates')))
    text = (await routes.users_page(SimpleNamespace(app=app))).text
    assert '{%' not in text and '</html>' in text
    assert 'jinja_env' in ed.DashboardEndpoints(config={}).app


async def test_sentinel_anomaly_can_be_acknowledged_once():
    async with _Rolled() as conn:
        await conn.execute("DELETE FROM sentinel_anomalies")
        now = datetime.now(timezone.utc)
        required = await conn.fetch("""
            SELECT column_name, data_type FROM information_schema.columns
            WHERE table_name = 'sentinel_anomalies' AND is_nullable = 'NO' AND column_default IS NULL""")
        values = [now if r['data_type'].startswith('timestamp') else
                  '{}' if r['data_type'] == 'jsonb' else
                  'warning' if r['column_name'] == 'severity' else 'x' for r in required]
        anomaly = await conn.fetchval(
            f"INSERT INTO sentinel_anomalies ({', '.join(r['column_name'] for r in required)}) "
            f"VALUES ({', '.join(f'${i + 1}' for i in range(len(values)))}) RETURNING id", *values)
        dashboard = _dashboard(OneConnPool(conn))
        assert [a['id'] for a in _body(await dashboard.api_sentinel_anomalies(None))['anomalies']] == [anomaly]

        class Request(dict):
            match_info = {'anomaly_id': str(anomaly)}
        request = Request(user=OPERATOR)
        assert [(await dashboard.api_sentinel_ack(request)).status for _ in range(2)] == [200, 404]
        request.match_info = {'anomaly_id': "1; DROP"}
        assert (await dashboard.api_sentinel_ack(request)).status == 400


def test_no_socket_io_route_is_left():
    paths = [str(r.canonical) for r in ed.DashboardEndpoints(config={}).app.router.resources()]
    assert '/api/sentinel/anomalies/{anomaly_id}/ack' in paths
    assert not any('socket.io' in p for p in paths)


async def test_retention_columns_exist():
    async with _Rolled() as conn:
        for table, (column, _) in RETENTION.items():
            kind = await conn.fetchval(
                "SELECT data_type FROM information_schema.columns WHERE table_name = $1 AND column_name = $2",
                table, column)
            assert kind and kind.startswith('timestamp'), (table, column)


async def test_a_missing_provider_is_logged_once_an_hour(caplog, monkeypatch):
    pool = PoolEngine()
    pool.initialized = True

    async def no_wait(*_):
        return None
    monkeypatch.setattr(pool, '_governor_pace', no_wait)
    for provider in ('NOPE_RPC', 'NOPE_RPC', 'OTHER_RPC'):
        await pool.get_endpoint(provider)
    assert sum('No endpoints for provider type' in r.message for r in caplog.records) == 2
