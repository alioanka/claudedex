"""
Authentication Middleware
Provides route protection decorators and middleware functions
"""
import ipaddress
import logging
import os
from functools import lru_cache, wraps
from typing import Callable, Optional

from aiohttp import web

from .models import UserRole
from .auth_service import AuthUnavailable

logger = logging.getLogger(__name__)


def _deny(request: web.Request, status: int, error: str) -> web.StreamResponse:
    """JSON error for API calls, login redirect (or text) for pages."""
    if request.path.startswith('/api/'):
        return web.json_response({'error': error}, status=status)
    if status == 401:
        response = web.Response(status=302, headers={'Location': '/login'})
        response.del_cookie('session_id', path='/')
        return response
    return web.Response(text=error, status=status)


async def _authenticate_request(request: web.Request) -> Optional[web.StreamResponse]:
    """Attach request['user'], or return the response that denies the request."""
    auth_service = request.app.get('auth_service')
    if auth_service is None:
        logger.error("Auth service missing, blocking %s", request.path)
        return _deny(request, 503, 'Authentication system not available')

    session_id = request.cookies.get('session_id')
    if not session_id:
        return _deny(request, 401, 'Authentication required')
    try:
        user = await auth_service.validate_session(session_id)
    except AuthUnavailable:
        return _deny(request, 503, 'Database unavailable, please retry')
    if not user:
        return _deny(request, 401, 'Session expired or invalid')
    request['user'] = user
    return None


def require_auth(handler: Callable) -> Callable:
    """
    Decorator to require authentication for a route
    Usage: @require_auth
    """
    @wraps(handler)
    async def middleware(request: web.Request):
        # The global middleware normally attached the user already.
        if 'user' not in request:
            denied = await _authenticate_request(request)
            if denied is not None:
                return denied
        return await handler(request)

    return middleware


def require_admin(handler: Callable) -> Callable:
    """
    Decorator to require admin role
    Must be used together with @require_auth
    Usage:
        @require_auth
        @require_admin
    """
    @wraps(handler)
    async def middleware(request: web.Request):
        user = request.get('user')

        if not user:
            logger.warning(
                "RBAC deny (no session) gate=admin route=%s %s",
                request.method, request.path,
            )
            return web.json_response({'error': 'Authentication required'}, status=401)

        if user.role != UserRole.ADMIN:
            logger.warning(
                "RBAC deny actor=%s role=%s gate=admin route=%s %s",
                user.username, user.role.value, request.method, request.path,
            )
            return web.json_response({'error': 'Admin access required'}, status=403)

        logger.info(
            "RBAC allow actor=%s role=%s gate=admin route=%s %s",
            user.username, user.role.value, request.method, request.path,
        )
        return await handler(request)

    # Marker consumed by auth.route_authz.audit_mutating_routes — lets the
    # startup self-test verify every mutating route carries an RBAC gate.
    # functools.wraps propagates __dict__, so require_auth(require_admin(h))
    # keeps the marker on the outermost wrapper.
    middleware.__rbac_gate__ = 'admin'
    return middleware


def require_operator(handler: Callable) -> Callable:
    """
    Decorator to require OPERATOR or ADMIN role.

    The gate for state-changing trading/settings routes: VIEWER — and any
    unknown/future role, default-deny — gets 403. Use together with
    @require_auth, same registration style as require_admin:
        require_auth(require_operator(handler))
    Every decision emits an audit log line (actor, role, route, outcome).
    """
    @wraps(handler)
    async def middleware(request: web.Request):
        user = request.get('user')

        if not user:
            logger.warning(
                "RBAC deny (no session) gate=operator route=%s %s",
                request.method, request.path,
            )
            return web.json_response({'error': 'Authentication required'}, status=401)

        if user.role not in (UserRole.ADMIN, UserRole.OPERATOR):
            logger.warning(
                "RBAC deny actor=%s role=%s gate=operator route=%s %s",
                user.username, user.role.value, request.method, request.path,
            )
            return web.json_response(
                {'error': 'Operator or admin access required'}, status=403
            )

        logger.info(
            "RBAC allow actor=%s role=%s gate=operator route=%s %s",
            user.username, user.role.value, request.method, request.path,
        )
        return await handler(request)

    middleware.__rbac_gate__ = 'operator'
    return middleware


# Mutating endpoints every authenticated role may call — self-service auth
# only. Everything else that mutates state is denied to VIEWER by the
# default-deny floor in auth_middleware_factory below.
MUTATION_ALLOWED_ANY_ROLE = frozenset((
    '/api/auth/change-password',
    '/api/auth/logout',
))

_MUTATING_METHODS = frozenset(('POST', 'PUT', 'DELETE', 'PATCH'))


# Reachable without a session. /health is probed by Docker; Socket.IO checks
# the session cookie itself in its connect handler.
PUBLIC_PATHS = frozenset(('/login', '/api/auth/login', '/api/auth/logout', '/health'))
PUBLIC_PREFIXES = ('/static/', '/socket.io/')


async def auth_middleware_factory(app: web.Application, handler: Callable) -> Callable:
    """Require a session on every non-public route, and deny every
    state-changing request from a VIEWER whether or not the route carries its
    own RBAC gate."""
    async def middleware(request: web.Request):
        if request.path in PUBLIC_PATHS or request.path.startswith(PUBLIC_PREFIXES):
            return await handler(request)

        denied = await _authenticate_request(request)
        if denied is not None:
            return denied

        user = request['user']
        if (
            request.method.upper() in _MUTATING_METHODS
            and request.path not in MUTATION_ALLOWED_ANY_ROLE
            and user.role not in (UserRole.ADMIN, UserRole.OPERATOR)
        ):
            logger.warning(
                "RBAC deny actor=%s role=%s gate=write-floor route=%s %s",
                user.username, user.role.value, request.method, request.path,
            )
            return web.json_response(
                {'error': 'Read-only role: write access denied'}, status=403
            )

        return await handler(request)

    return middleware


def cookie_secure(request: web.Request) -> bool:
    """Whether cookies get the Secure flag.

    Browsers silently drop Secure cookies over plain HTTP, which is how the
    dashboard is served on :8080 by default, so this follows the real scheme
    unless DASHBOARD_HTTPS forces it.
    """
    forced = os.getenv('DASHBOARD_HTTPS', 'auto').lower()
    if forced in ('true', '1', 'yes'):
        return True
    if forced in ('false', '0', 'no'):
        return False
    return (request.scheme == 'https'
            or request.headers.get('X-Forwarded-Proto', '').lower() == 'https')


@lru_cache(maxsize=4)
def _trusted_proxies(raw: str) -> tuple:
    networks = []
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            logger.error("DASHBOARD_TRUSTED_PROXIES: ignoring invalid entry %r", item)
    return tuple(networks)


def _parse_ip(value: str):
    try:
        return ipaddress.ip_address(value.strip())
    except ValueError:
        return None


def get_client_ip(request: web.Request) -> str:
    """Client address used for throttling and the audit log.

    X-Forwarded-For is client-controlled, so it only counts when the TCP peer
    is listed in DASHBOARD_TRUSTED_PROXIES (comma-separated addresses or
    CIDRs). The right-most hop that is not itself a trusted proxy is the
    client; everything left of it can be forged.
    """
    peer = request.remote or 'unknown'
    proxies = _trusted_proxies(os.getenv('DASHBOARD_TRUSTED_PROXIES', ''))

    def trusted(value: str) -> bool:
        addr = _parse_ip(value)
        return addr is not None and any(addr in net for net in proxies)

    if not trusted(peer):
        return peer
    hops = [h.strip() for h in ','.join(request.headers.getall('X-Forwarded-For', [])).split(',')]
    for hop in reversed([h for h in hops if h]):
        if _parse_ip(hop) is None:
            break
        if not trusted(hop):
            return hop
    return peer


def get_user_agent(request: web.Request) -> str:
    """Get user agent from request"""
    return request.headers.get('User-Agent', 'unknown')[:500]
