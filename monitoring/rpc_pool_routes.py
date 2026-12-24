"""
RPC/API Pool Management Routes for Dashboard

API endpoints for managing RPC and API endpoints through the web interface
"""

import asyncio
import ipaddress
import json
import logging
import re
import socket
import time
from typing import Dict, Optional, Tuple
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

from auth.middleware import require_auth, require_admin, require_operator
from security.redaction import redact_secrets

_MAX_PROBE_BYTES = 64 * 1024
_PROBE_TIMEOUT = aiohttp.ClientTimeout(total=12)
_RATE_LIMIT = re.compile(r'rate.?limit|too many request|request limit|exceeded|throttl|quota|capacity', re.I)


def _error(message: str, status: int) -> web.Response:
    return web.json_response({'success': False, 'error': message}, status=status)


async def _json_object(request: web.Request) -> Dict:
    try:
        data = await request.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise web.HTTPBadRequest(text='A JSON object is required')
    return data


async def _check_url(url: str, provider_type: str) -> None:
    """Refuse URLs that would turn a probe into a request to this host.

    The module control servers listen on loopback without a login, and cloud
    metadata services on link-local addresses. Other private addresses stay
    allowed: people do run their own nodes.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except (ValueError, TypeError, AttributeError):
        raise web.HTTPBadRequest(text='Invalid URL')
    allowed = ('ws', 'wss') if provider_type.endswith('_WS') else ('http', 'https')
    if parts.scheme not in allowed or not parts.hostname:
        raise web.HTTPBadRequest(text=f"URL must start with {' or '.join(s + '://' for s in allowed)}")
    try:
        found = await asyncio.get_running_loop().getaddrinfo(
            parts.hostname, port or 443, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return  # not resolvable now, so nothing can be reached either
    for *_, address in found:
        if _is_local_address(address[0]):
            raise web.HTTPBadRequest(text='URL points at this host or a link-local address')


def _is_local_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split('%')[0])
    ip = getattr(ip, 'ipv4_mapped', None) or ip
    return ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast


def _probe_socket(addr_info) -> socket.socket:
    """The address actually connected to. _check_url sees neither a redirect
    nor a name that resolves differently the second time."""
    family, kind, proto, _, address = addr_info
    if _is_local_address(address[0]):
        raise OSError('URL points at this host or a link-local address')
    return socket.socket(family, kind, proto)


def _probe_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        timeout=_PROBE_TIMEOUT, connector=aiohttp.TCPConnector(socket_factory=_probe_socket))


async def _checked_fields(data: Dict, provider_type: str) -> Dict:
    """Validated subset of the columns a client may set."""
    fields = {}
    if 'url' in data:
        url = str(data['url']).strip()
        await _check_url(url, provider_type)
        fields['url'] = url
    if 'name' in data:
        name = str(data['name'] or '').strip()
        if not name:
            raise web.HTTPBadRequest(text='name must not be empty')
        fields['name'] = name[:100]
    if 'api_key' in data:
        fields['api_key'] = str(data['api_key']).strip() if data['api_key'] else None
    for key in ('priority', 'weight'):
        if data.get(key) is not None:
            try:
                fields[key] = int(data[key])
            except (TypeError, ValueError):
                raise web.HTTPBadRequest(text=f'{key} must be a whole number')
    if 'is_enabled' in data:
        if not isinstance(data['is_enabled'], bool):
            raise web.HTTPBadRequest(text='is_enabled must be true or false')
        fields['is_enabled'] = data['is_enabled']
    return fields


class RPCPoolRoutes:
    """
    RPC/API Pool management API routes

    Provides endpoints for:
    - Viewing all endpoints
    - Adding/editing/deleting endpoints
    - Testing endpoints
    - Running health checks
    - Viewing usage statistics
    """

    def __init__(self, pool_engine=None, jinja_env=None):
        """
        Initialize RPC pool routes

        Args:
            pool_engine: PoolEngine instance
            jinja_env: Jinja2 environment for templates
        """
        self.pool_engine = pool_engine
        self.jinja_env = jinja_env
        self.logger = logging.getLogger("RPCPoolRoutes")

    def setup_routes(self, app: web.Application):
        """
        Setup RPC pool routes on the application

        Args:
            app: aiohttp web application
        """
        add = app.router
        add.add_get('/settings/rpc-api', self.rpc_api_settings_page)

        # Endpoint URLs embed provider keys and decide what every on-chain
        # module broadcasts through: admin only, reading included.
        def admin(handler):
            return require_auth(require_admin(self._api(handler)))

        def operator(handler):
            return require_auth(require_operator(self._api(handler)))

        one = r'/api/rpc-pool/endpoints/{endpoint_id:\d{1,9}}'
        add.add_get('/api/rpc-pool/endpoints', admin(self.get_endpoints))
        add.add_post('/api/rpc-pool/endpoints', admin(self.add_endpoint))
        add.add_put(one, admin(self.update_endpoint))
        add.add_delete(one, admin(self.delete_endpoint))
        add.add_post(one + '/test', operator(self.test_endpoint))
        add.add_post('/api/rpc-pool/test-all', operator(self.test_all_endpoints))
        add.add_post('/api/rpc-pool/health-check', operator(self.run_health_check))
        add.add_get('/api/rpc-pool/provider-types', self._api(self.get_provider_types))
        add.add_get('/api/rpc-pool/stats', self._api(self.get_usage_stats))
        add.add_get('/api/rpc-pool/governor', self._api(self.get_governor_status))

        self.logger.info("RPC Pool routes registered")

    def _api(self, handler):
        async def wrapped(request: web.Request) -> web.Response:
            if not self.pool_engine:
                return _error('Pool engine not initialized', 503)
            try:
                return await handler(request)
            except web.HTTPBadRequest as e:
                return _error(e.text, 400)
            except Exception as e:
                self.logger.error(f"RPC pool request failed: {redact_secrets(str(e))}")
                return _error('Internal error, see the dashboard log', 500)
        wrapped.__name__ = handler.__name__
        return wrapped

    async def set_pool_engine(self, pool_engine):
        """Set the pool engine after initialization"""
        self.pool_engine = pool_engine

    async def rpc_api_settings_page(self, request: web.Request) -> web.Response:
        """Render RPC/API settings page"""
        html = self.jinja_env.get_template('settings_rpc_api.html').render()
        return web.Response(text=html, content_type='text/html')

    async def get_endpoints(self, request: web.Request) -> web.Response:
        """All endpoints, including URLs that embed provider keys (admin only)"""
        endpoints = await self.pool_engine.get_all_endpoints_data()
        return web.json_response({'success': True, 'endpoints': endpoints})

    async def add_endpoint(self, request: web.Request) -> web.Response:
        """Add a new RPC/API endpoint"""
        data = await _json_object(request)
        provider_type = str(data.get('provider_type') or '')
        if provider_type not in await self._provider_types():
            return _error('Unknown provider_type', 400)
        name = str(data.get('name') or '').strip()
        if not name:
            return _error('Missing required field: name', 400)
        fields = await _checked_fields({**data, 'url': data.get('url') or ''}, provider_type)

        chain = None
        if provider_type.endswith(('_RPC', '_WS')):
            chain = provider_type.rsplit('_', 1)[0].lower()
        endpoint_id = await self.pool_engine.add_endpoint(
            provider_type=provider_type, name=name[:100], url=fields['url'],
            api_key=fields.get('api_key'), chain=chain, priority=fields.get('priority', 100))
        if not endpoint_id:
            return _error('Not added. This URL may already be in the list.', 409)
        self.logger.info(f"Endpoint {endpoint_id} ({provider_type}) added by {request['user'].username}")
        return web.json_response({'success': True, 'endpoint_id': endpoint_id,
                                  'message': 'Endpoint added successfully'})

    async def update_endpoint(self, request: web.Request) -> web.Response:
        """Update an existing endpoint"""
        data = await _json_object(request)
        endpoint = await self._endpoint(request)
        if not endpoint:
            return _error('Endpoint not found', 404)
        fields = await _checked_fields(data, endpoint['provider_type'])
        if not fields:
            return _error('Nothing to update', 400)
        if not await self.pool_engine.update_endpoint(endpoint['id'], fields):
            return _error('Failed to update endpoint', 500)
        self.logger.info(f"Endpoint {endpoint['id']} updated by {request['user'].username}")
        return web.json_response({'success': True, 'message': 'Endpoint updated successfully'})

    async def delete_endpoint(self, request: web.Request) -> web.Response:
        """Delete an endpoint"""
        endpoint = await self._endpoint(request)
        if not endpoint:
            return _error('Endpoint not found', 404)
        if not await self.pool_engine.delete_endpoint(endpoint['id']):
            return _error('Failed to delete endpoint', 500)
        self.logger.info(f"Endpoint {endpoint['id']} deleted by {request['user'].username}")
        return web.json_response({'success': True, 'message': 'Endpoint deleted successfully'})

    async def _endpoint(self, request: web.Request) -> Optional[Dict]:
        endpoint_id = int(request.match_info['endpoint_id'])
        endpoints = await self.pool_engine.get_all_endpoints_data()
        return next((e for e in endpoints if e['id'] == endpoint_id), None)

    async def _provider_types(self) -> set:
        return {t['provider_type'] for t in await self.pool_engine.get_provider_types()}

    async def _probe_endpoint(self, endpoint: Dict, session: aiohttp.ClientSession) -> Dict:
        """
        Probe one endpoint and report the outcome to the pool engine.
        Never raises: any failure ends up in the result.
        """
        provider_type, url = endpoint['provider_type'], endpoint['url']
        started = time.monotonic()
        error, rate_limited = None, False
        try:
            await _check_url(url, provider_type)
            error, rate_limited = await asyncio.wait_for(
                self._request_endpoint(session, url, provider_type), timeout=15)
        except web.HTTPBadRequest as e:
            error = e.text
        except asyncio.TimeoutError:
            error = 'Connection timeout'
        except Exception as e:
            # Not str(e): aiohttp puts the URL, and so the key, in the text.
            error = f'Connection error ({type(e).__name__})'
        success = error is None
        latency_ms = int((time.monotonic() - started) * 1000)

        try:
            if success:
                await self.pool_engine.report_success(provider_type, url, latency_ms)
            elif rate_limited:
                await self.pool_engine.report_rate_limit(
                    provider_type, url, duration_seconds=300, error_message=error)
            else:
                await self.pool_engine.report_failure(provider_type, url, 'test_failure', error)
        except Exception as e:
            self.logger.warning(f"Pool engine did not take the probe result: {e}")

        return {
            'id': endpoint.get('id'),
            'name': endpoint.get('name'),
            'provider_type': provider_type,
            'chain': endpoint.get('chain'),
            'success': success,
            'latency_ms': latency_ms,
            'error': error,
            'rate_limited': rate_limited,
        }

    @staticmethod
    async def _request_endpoint(session, url: str, provider_type: str) -> Tuple[Optional[str], bool]:
        """(error or None, rate limited?)"""
        is_chain = provider_type.endswith(('_RPC', '_WS'))
        payload = {'jsonrpc': '2.0', 'id': 1, 'params': [],
                   'method': 'getHealth' if provider_type.startswith('SOLANA') else 'eth_blockNumber'}
        if url.startswith(('ws://', 'wss://')):
            async with session.ws_connect(url, max_msg_size=_MAX_PROBE_BYTES) as ws:
                await ws.send_json(payload)
                status, text = 200, await ws.receive_str(timeout=10)
        else:
            request = (session.post(url, json=payload, allow_redirects=False) if is_chain
                       else session.get(url, allow_redirects=False))
            async with request as resp:
                status = resp.status
                text = (await resp.content.read(_MAX_PROBE_BYTES)).decode('utf-8', 'replace')

        limited = status == 429 or (status != 200 and bool(_RATE_LIMIT.search(text)))
        if limited:
            return f'Rate limited (HTTP {status})', True
        if status in (401, 403):
            return f'Authentication failed (HTTP {status})', False
        if not is_chain:
            return (None if status in (200, 201) else f'HTTP {status}'), False
        if status != 200:
            return f'HTTP {status}', False
        try:
            body = json.loads(text)
        except ValueError:
            return 'Invalid JSON response', False
        if isinstance(body, dict) and 'result' in body:
            return None, False
        rpc_error = body.get('error') if isinstance(body, dict) else None
        message = rpc_error.get('message') if isinstance(rpc_error, dict) else rpc_error
        code = rpc_error.get('code') if isinstance(rpc_error, dict) else None
        limited = code in (-32005, -32097, -32098, -32099) or bool(_RATE_LIMIT.search(str(message)))
        return redact_secrets(str(message or 'No result in the response'))[:200], limited

    async def test_endpoint(self, request: web.Request) -> web.Response:
        """Test a single endpoint's connectivity and response time."""
        endpoint = await self._endpoint(request)
        if not endpoint:
            return _error('Endpoint not found', 404)
        async with _probe_session() as session:
            return web.json_response(await self._probe_endpoint(endpoint, session))

    async def test_all_endpoints(self, request: web.Request) -> web.Response:
        """Probe every endpoint, eight at a time."""
        endpoints = await self.pool_engine.get_all_endpoints_data()
        slots = asyncio.Semaphore(8)

        async with _probe_session() as session:
            async def probe(endpoint):
                async with slots:
                    return await self._probe_endpoint(endpoint, session)
            results = await asyncio.gather(*(probe(e) for e in endpoints))

        passed = sum(r['success'] for r in results)
        rate_limited = sum(r['rate_limited'] for r in results)
        return web.json_response({
            'success': True,
            'results': results,
            'summary': {'total': len(results), 'passed': passed, 'rate_limited': rate_limited,
                        'failed': len(results) - passed - rate_limited},
        })

    async def get_provider_types(self, request: web.Request) -> web.Response:
        """Get all available provider types"""
        return web.json_response({
            'success': True, 'provider_types': await self.pool_engine.get_provider_types()})

    async def get_usage_stats(self, request: web.Request) -> web.Response:
        """Get usage statistics"""
        try:
            hours = min(max(int(request.query.get('hours', 24)), 1), 24 * 90)
        except ValueError:
            return _error('hours must be a number', 400)
        return web.json_response({
            'success': True, 'stats': await self.pool_engine.get_usage_stats(hours)})

    async def get_governor_status(self, request: web.Request) -> web.Response:
        """RPC consumption and throttle state per (module, provider)"""
        return web.json_response({
            'success': True, 'rows': await self.pool_engine.get_governor_status()})

    async def run_health_check(self, request: web.Request) -> web.Response:
        """Run health checks on all endpoints"""
        return web.json_response({
            'success': True, 'results': await self.pool_engine.run_health_checks()})
