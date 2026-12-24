"""Login, sessions, CSRF, client address, roles."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pyotp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

import auth.auth_service as auth_service
from auth.auth_service import AuthService, AuthUnavailable, password_policy_error
from auth.csrf import csrf_middleware_factory
from auth.headers import add_security_headers
from auth.middleware import (auth_middleware_factory, get_client_ip, require_admin, require_auth,
                             require_operator)
from auth.models import UserRole
from auth.throttle import FailureThrottle, client_bucket

PASSWORD = 'Correct-horse-9-battery'
HASH = auth_service._hash_password(PASSWORD)


class FakePool:
    """Just enough of asyncpg for AuthService, with one user."""

    def __init__(self, **user):
        now = datetime.now(timezone.utc)
        self.user = dict(id=1, username='owner', password_hash=HASH, role='admin', email=None, is_active=True,
                         require_2fa=False, totp_secret=None, failed_login_attempts=0, last_login=None,
                         created_at=now, updated_at=now)
        self.user.update(user)
        self.known_address = False
        self.sessions = {}
        self.down = False

    def acquire(self):
        return self

    async def __aenter__(self):
        if self.down:
            raise OSError('database down')
        return self

    async def __aexit__(self, *exc):
        return False

    async def fetchrow(self, sql, *args):
        if 'FROM sessions' in sql:
            session = self.sessions.get(args[0])
            return {**self.user, **session} if session else None
        return self.user if args[0] == self.user['username'] else None

    async def fetchval(self, sql, *args):
        return 1 if 'FROM sessions' in sql and self.known_address else None

    async def execute(self, sql, *args):
        if 'failed_login_attempts = COALESCE' in sql:
            self.user.update(failed_login_attempts=self.user['failed_login_attempts'] + 1,
                             updated_at=datetime.now(timezone.utc))
        elif 'failed_login_attempts = 0' in sql:
            self.user['failed_login_attempts'] = 0
        elif 'INSERT INTO sessions' in sql:
            now = datetime.now(timezone.utc)
            self.sessions[args[0]] = {'expires_at': args[4], 'last_activity': now, 'session_created': now}


async def _login(service, password=PASSWORD, ip='198.51.100.7', user='owner', code=None):
    ok, _, error = await service.authenticate(user, password, code, ip_address=ip)
    return ok, error


async def test_one_client_is_throttled_and_others_are_not():
    service = AuthService(FakePool(), max_failed_attempts=3)
    for _ in range(3):
        assert not (await _login(service, 'wrong', user='nobody'))[0]
    assert (await _login(service)) == (False, auth_service.TOO_MANY_ATTEMPTS)
    assert (await _login(service, ip='203.0.113.9'))[0]


async def test_account_lock_never_shuts_out_the_owners_usual_address():
    pool = FakePool()
    service = AuthService(pool, max_failed_attempts=3)
    for i in range(3):
        await _login(service, 'wrong', ip=f'203.0.113.{i}')
    assert (await _login(service, ip='192.0.2.1'))[1] == auth_service.TOO_MANY_ATTEMPTS
    pool.known_address = True
    assert (await _login(service, ip='192.0.2.1'))[0]


async def test_account_lock_ends_by_itself():
    pool = FakePool(failed_login_attempts=50, updated_at=datetime.now(timezone.utc) - timedelta(hours=1))
    assert (await _login(AuthService(pool)))[0]


async def test_totp_code_works_once():
    secret = pyotp.random_base32()
    service = AuthService(FakePool(require_2fa=True, totp_secret=secret))
    code = pyotp.TOTP(secret).now()
    assert (await _login(service)) == (False, '2FA code required')
    assert (await _login(service, code=code))[0]
    assert not (await _login(service, code=code))[0]


async def test_database_never_holds_a_usable_session_id():
    pool = FakePool()
    service = AuthService(pool)
    session_id = await service.create_session(1, '192.0.2.1', 'test')
    assert session_id not in pool.sessions
    assert (await service.validate_session(session_id)).username == 'owner'
    assert await service.validate_session(next(iter(pool.sessions))) is None
    pool.down = True
    with pytest.raises(AuthUnavailable):
        await service.validate_session(session_id)


async def test_active_session_still_ends_after_a_week():
    pool = FakePool()
    service = AuthService(pool)
    session_id = await service.create_session(1, '192.0.2.1', 'test')
    pool.sessions[auth_service._session_key(session_id)]['session_created'] -= timedelta(days=8)
    assert await service.validate_session(session_id) is None


def test_password_policy():
    assert password_policy_error('short1!')
    assert password_policy_error(None)
    assert password_policy_error(PASSWORD, 'owner') is None


def test_throttle_window_and_ipv6_network():
    now = [0.0]
    throttle = FailureThrottle(limit=2, window=10, clock=lambda: now[0])
    throttle.record_failure('a')
    throttle.record_failure('a')
    assert throttle.retry_after('a') and not throttle.retry_after('b')
    now[0] = 11
    assert not throttle.retry_after('a')
    assert client_bucket('2001:db8::1') == client_bucket('2001:db8::ffff')


@pytest.mark.parametrize('trusted, expected', [('', '203.0.113.5'), ('203.0.113.0/24', '198.51.100.1')])
def test_forwarded_for_counts_only_from_a_trusted_proxy(monkeypatch, trusted, expected):
    monkeypatch.setenv('DASHBOARD_TRUSTED_PROXIES', trusted)
    transport = SimpleNamespace(get_extra_info=lambda name, default=None: (
        ('203.0.113.5', 1) if name == 'peername' else default))
    request = make_mocked_request('GET', '/', headers={'X-Forwarded-For': '6.6.6.6, 198.51.100.1'},
                                  transport=transport)
    assert get_client_ip(request) == expected


class _Sessions:
    def __init__(self):
        self.down = False

    async def validate_session(self, session_id, touch=True):
        if self.down:
            raise AuthUnavailable()
        roles = {r.value: r for r in UserRole}
        return SimpleNamespace(id=1, username=session_id, role=roles[session_id]) if session_id in roles else None


@pytest.fixture
async def client():
    async def ok(request):
        return web.json_response({'ok': True})

    app = web.Application(middlewares=[auth_middleware_factory, csrf_middleware_factory])
    app.on_response_prepare.append(add_security_headers)
    app['auth_service'] = _Sessions()
    app.router.add_get('/api/read', ok)
    app.router.add_post('/api/ungated', ok)
    app.router.add_post('/api/operate', require_auth(require_operator(ok)))
    app.router.add_post('/api/admin', require_auth(require_admin(ok)))
    async with TestClient(TestServer(app)) as test_client:
        yield test_client


async def _status(client, method, path, role=None, csrf=True):
    cookie = '; '.join(filter(None, (role and f'session_id={role}', csrf and 'csrf_token=t')))
    headers = {'Cookie': cookie, **({'X-CSRF-Token': 't'} if csrf else {})}
    async with client.request(method, path, headers=headers) as response:
        return response.status


async def test_roles(client):
    assert await _status(client, 'GET', '/api/read') == 401
    assert await _status(client, 'GET', '/api/read', 'viewer') == 200
    assert await _status(client, 'POST', '/api/ungated', 'viewer') == 403
    assert await _status(client, 'POST', '/api/operate', 'operator') == 200
    assert await _status(client, 'POST', '/api/admin', 'operator') == 403
    assert await _status(client, 'POST', '/api/admin', 'admin') == 200


async def test_state_change_needs_the_csrf_header(client):
    assert await _status(client, 'POST', '/api/admin', 'admin', csrf=False) == 403


async def test_auth_fails_closed(client):
    client.app['auth_service'].down = True
    assert await _status(client, 'GET', '/api/read', 'admin') == 503
    # Even an unhandled path leaves with the headers.
    async with client.get('/nope') as response:
        assert "frame-ancestors 'none'" in response.headers['Content-Security-Policy']
        assert response.headers['Cache-Control'] == 'no-store'
