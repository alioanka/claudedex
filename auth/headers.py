"""Security headers for every dashboard response."""
from aiohttp import web

from .middleware import cookie_secure

# The templates rely on inline scripts, inline styles and onclick handlers, so
# 'unsafe-inline' stays. What this policy does enforce: no scripts from other
# hosts, no framing, no plugins, no <base> hijack, and nowhere for injected
# markup to post data to.
CONTENT_SECURITY_POLICY = '; '.join((
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self' data:",
    "img-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'none'",
    "form-action 'self'",
    "frame-ancestors 'none'",
))


async def add_security_headers(request: web.Request, response: web.StreamResponse) -> None:
    """on_response_prepare signal handler; also covers static files and errors."""
    headers = response.headers
    headers.setdefault('Content-Security-Policy', CONTENT_SECURITY_POLICY)
    headers.setdefault('X-Content-Type-Options', 'nosniff')
    headers.setdefault('X-Frame-Options', 'DENY')
    headers.setdefault('Referrer-Policy', 'same-origin')
    headers.setdefault('Permissions-Policy', 'camera=(), microphone=(), geolocation=()')
    headers['Server'] = 'claudedex'
    if not request.path.startswith('/static/'):
        headers.setdefault('Cache-Control', 'no-store')
    if cookie_secure(request):
        headers.setdefault('Strict-Transport-Security', 'max-age=31536000')
