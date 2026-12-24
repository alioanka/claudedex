"""
CSRF protection: double-submit cookie.

The dashboard authenticates with a cookie, so a state-changing request must
also echo the csrf_token cookie in the X-CSRF-Token header, which another
origin cannot read. 403 bodies carry code='csrf' so the frontend can fetch a
fresh token from /api/auth/csrf and retry once.
"""
import secrets
from typing import Callable

from aiohttp import web

from .middleware import cookie_secure

CSRF_COOKIE = 'csrf_token'
CSRF_HEADER = 'X-CSRF-Token'
CSRF_MAX_AGE = 7 * 24 * 3600

_PROTECTED_METHODS = frozenset(('POST', 'PUT', 'DELETE', 'PATCH'))
_EXEMPT_PATHS = frozenset(('/api/auth/login', '/api/auth/logout'))


def csrf_token_for(request: web.Request) -> str:
    """Current token of the client, or a new one."""
    if '_csrf_token' not in request:
        request['_csrf_token'] = request.cookies.get(CSRF_COOKIE) or secrets.token_urlsafe(32)
    return request['_csrf_token']


async def csrf_middleware_factory(app: web.Application, handler: Callable) -> Callable:
    async def middleware(request: web.Request):
        path = request.path
        if request.method.upper() == 'POST' and path in _EXEMPT_PATHS and request.content_type != 'application/json':
            # Without a token to check: another site's form cannot send JSON,
            # so it can neither sign a browser in nor out.
            return web.json_response({'error': 'Send application/json'}, status=415)
        if (request.method.upper() in _PROTECTED_METHODS
                and path not in _EXEMPT_PATHS):
            cookie = request.cookies.get(CSRF_COOKIE, '').encode('utf-8', 'surrogateescape')
            header = request.headers.get(CSRF_HEADER, '').encode('utf-8', 'surrogateescape')
            if not cookie or not secrets.compare_digest(cookie, header):
                return web.json_response(
                    {'error': 'CSRF token missing or invalid', 'code': 'csrf'}, status=403,
                )

        response = await handler(request)

        # Slide the cookie so a tab left open keeps working. Streaming
        # responses have already sent their headers.
        if not response.prepared:
            response.set_cookie(
                CSRF_COOKIE, csrf_token_for(request),
                httponly=False,  # JS must read it to echo the header
                secure=cookie_secure(request),
                samesite='Lax',
                max_age=CSRF_MAX_AGE,
                path='/',
            )
        return response

    return middleware
