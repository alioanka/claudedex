"""Kill switch, emergency exit, Telegram, probes, stored credentials, logs."""
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import asyncpg
import pytest
from aiohttp import web

from monitoring import control_plane, rpc_pool_routes
from monitoring.credentials_routes import CredentialsRoutes
from monitoring.log_reader import tail_logs
from monitoring.telegram_bot import TelegramBotController
from security.redaction import redact_secrets


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('core.dry_run._GLOBAL_KILL_SWITCH', False, raising=False)
    (tmp_path / 'logs').mkdir()
    return tmp_path


async def test_emergency_exit_closes_before_the_kill_switch_blocks_exits(monkeypatch):
    calls, running = [], set()

    async def close(session, module, *_):
        calls.append((module, control_plane.killswitch_active()))
        running.update(set(control_plane.TRADING_MODULES) - set(control_plane.paused_modules()))
        raise RuntimeError('module down')

    async def still_open(pool):
        return {'futures': 2, 'solana': 0, 'ai': None}

    monkeypatch.setattr(control_plane, '_close_all', close)
    monkeypatch.setattr(control_plane, 'open_live_positions', still_open)
    monkeypatch.setattr(control_plane, 'set_global_kill_switch', lambda on: None)
    result = await control_plane.emergency_exit(object(), 'test')
    assert calls and not any(blocked for _, blocked in calls)
    # Nobody else may open a position while these two are closing.
    assert running == {'futures', 'solana'}
    assert control_plane.killswitch_active()
    assert result['success'] is False
    assert result['open_live_positions'] == {'futures': 2} and result['unverified_modules'] == ['ai']


def test_restart_keys_are_the_ones_main_py_polls():
    source = (Path(control_plane.__file__).parent.parent / 'main.py').read_text()
    for restart_key, flag in control_plane.TRADING_MODULES.values():
        assert re.search(rf"""['"]{restart_key}['"]""", source) and flag in source


def _update(sender=1, age=0, chat=-100, text='/stop_all'):
    return {'message': {'text': text, 'date': time.time() - age, 'from': {'id': sender}, 'chat': {'id': chat}}}


async def test_frozen_entries_reach_the_dashboard(workdir):
    from monitoring.enhanced_dashboard import DashboardEndpoints

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield SimpleNamespace(fetch=fetch)

    async def fetch(sql):
        return []

    dashboard = DashboardEndpoints.__new__(DashboardEndpoints)
    dashboard.db = SimpleNamespace(pool=Pool())
    assert json.loads((await dashboard._api_breaker_active(None)).text)['entries_frozen'] is None
    (workdir / 'logs/.entries_frozen').write_text('{"reason": "daily loss"}')
    assert json.loads((await dashboard._api_breaker_active(None)).text)['entries_frozen'] == 'daily loss'


async def test_telegram_commands_need_a_known_sender_and_a_fresh_message():
    bot = TelegramBotController()
    bot.admin_ids = {'1'}
    ran, sent = [], []

    async def command(args):
        ran.append(args)
        return 'done'

    async def send(text, chat_id):
        sent.append(text)

    bot._commands['stop_all'] = command
    bot._send_plain = send
    await bot._handle_update(_update(sender=2))  # another member of the same group
    await bot._handle_update(_update(age=86400))  # queued while the bot was down
    assert not ran and not sent
    await bot._handle_update(_update())
    assert ran == [[]] and sent == ['done']
    await bot._handle_update(_update(text='/help'))
    await bot._handle_update(_update())  # right after another command
    assert len(ran) == 2


@pytest.mark.parametrize('url, kind', [
    ('http://127.0.0.1:8081/positions/close-all', 'ETHEREUM_RPC'), ('http://169.254.169.254/latest', 'ETHEREUM_RPC'),
    ('http://[::1]/', 'ETHEREUM_RPC'), ('http://[::ffff:127.0.0.1]/', 'ETHEREUM_RPC'),
    ('file:///etc/passwd', 'ETHEREUM_RPC'), ('https://192.0.2.1', 'ETHEREUM_WS'),
])
async def test_rpc_probe_refuses_local_targets(url, kind):
    with pytest.raises(web.HTTPBadRequest):
        await rpc_pool_routes._check_url(url, kind)


async def test_rpc_probe_accepts_a_public_address():
    await rpc_pool_routes._check_url('https://1.1.1.1/v2/key', 'ETHEREUM_RPC')


def test_credentials_are_not_stored_without_encryption():
    routes = CredentialsRoutes(web.Application(), object(), None,
                               SimpleNamespace(initialize=lambda pool: None, encryption_available=lambda: False))
    assert routes._can_store().status == 503


def test_clearing_trades_checks_open_positions_under_the_right_name():
    from monitoring.credentials_routes import TRADE_TABLES
    names = {{'copy_trading': 'copytrading'}.get(m, m) for m in control_plane.LIVE_POSITION_TABLES}
    # Modules whose rows this page cannot delete.
    assert names - set(TRADE_TABLES) == {'stat_arb', 'polymarket', 'options_vol'}


async def test_live_holdings_cover_every_module_with_a_live_path():
    asked = []

    class Conn:
        async def fetchval(self, sql):
            asked.append(sql)
            if 'stat_arb_trades' in sql:
                raise asyncpg.UndefinedTableError('no table')  # never started: nothing open
            if 'ai_trades' in sql:
                raise OSError('connection lost')
            return 1

    class Pool:
        @asynccontextmanager
        async def acquire(self):
            yield Conn()

    counts = await control_plane.open_live_positions(Pool())
    assert counts['polymarket'] == counts['options_vol'] == 1
    assert counts['stat_arb'] == 0 and counts['ai'] is None


@pytest.mark.parametrize('text, secret', [
    ('POST https://api.telegram.org/bot123456789:AAbbCCddEEffGGhhIIjjKKllMMnnOOppQQ/getMe', 'AAbbCC'),
    ('postgresql://bot:hunter2secret@db:5432/x', 'hunter2secret'),
    ('https://x.example/v2/abcdefghijklmnopqrstuv failed', 'abcdefghijkl'),
    ('https://rpc.example/?api-key=abcd1234efgh', 'abcd1234'),
    ('{"private_key": "0123456789abcdef"}', '0123456789'),
])
def test_redaction(text, secret):
    assert secret not in redact_secrets(text)


def test_log_reader_stays_inside_logs_and_redacts(workdir):
    (workdir / 'outside.log').write_text('2026-01-01 - x - ERROR - outside\n')
    folder = workdir / 'logs' / 'sniper'
    folder.mkdir()
    (folder / 'sniper.log').write_text('2026-01-01 00:00:00,000 - x - ERROR - api_key=abcd1234efgh\n')
    lines = tail_logs(workdir / 'logs', 10, 'sniper')
    assert len(lines) == 1 and 'abcd1234' not in json.dumps(lines)
    assert tail_logs(workdir / 'logs', 10, '../') == [] and tail_logs(workdir / 'logs', 10, '..') == []


def test_dashboard_log_lines_are_valid_redacted_json(workdir):
    root = logging.getLogger()
    before = root.handlers[:]
    from modules.dashboard.main_dashboard import _JsonFormatter
    root.handlers[:] = before
    record = logging.LogRecord('x', logging.ERROR, __file__, 1, 'say "hi"\n{"level": "FAKE"} token: %s',
                               ('Bearer abcdefghijkl',), None)
    line = _JsonFormatter().format(record)
    assert '\n' not in line and 'abcdefghijkl' not in line
    assert json.loads(line)['message'].startswith('say "hi"')


async def test_dashboard_exit_code_reports_a_crash(workdir, monkeypatch):
    from modules.dashboard import main_dashboard
    monkeypatch.setattr(main_dashboard, 'start_heartbeat', lambda: None)

    async def nothing():
        return True

    async def crash():
        raise OSError('port in use')

    def app():
        dashboard = main_dashboard.StandaloneDashboard()
        dashboard.initialize = dashboard._start_messaging = dashboard.shutdown = nothing
        return dashboard

    crashed = app()
    crashed.dashboard = SimpleNamespace(start=crash)
    assert await crashed.run() == 1

    stopped = app()
    stopped.dashboard = SimpleNamespace(start=stopped.shutdown_event.wait)
    stopped.shutdown_event.set()
    assert await stopped.run() == 0
