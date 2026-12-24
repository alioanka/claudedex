"""Async JSON-RPC over the shared endpoint pool."""
import asyncio
import os
import time
from typing import Any, List, Optional

import aiohttp

from config.rpc_provider import RPCProvider


class RpcError(Exception):
    """No endpoint gave a usable answer."""


class CallReverted(RpcError):
    """The node answered: the call itself fails."""


def host_of(url: Optional[str]) -> Optional[str]:
    """Host only: provider URLs carry the API key in the path or query."""
    if not url:
        return None
    return url.split('//')[-1].split('/')[0].split('?')[0].split('@')[-1] or None


class EvmRpc:
    ATTEMPTS = 2

    def __init__(self, provider: str, chain_id: int, env_keys: tuple = ()):
        self.provider = provider
        self.chain_id = chain_id
        self.env_keys = env_keys
        self.endpoint_host: Optional[str] = None
        self.failures = 0                 # since start, for the dashboard
        self.last_failure_at: Optional[float] = None
        self._verified = set()
        self._session: Optional[aiohttp.ClientSession] = None

    async def close(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def _endpoint(self, priority: Optional[str]) -> str:
        url = await RPCProvider.get_rpc(self.provider, priority=priority)
        for key in self.env_keys:
            url = url or os.getenv(key)
        if not url:
            raise RpcError(f"no {self.provider} endpoint configured")
        url = url.split(',')[0].strip()
        self.endpoint_host = host_of(url)
        return url

    async def _post(self, url: str, method: str, params: List[Any]) -> Any:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12))
        async with self._session.post(url, json={
                'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}) as resp:
            if resp.status == 429:
                raise _RateLimited()
            if resp.status in (401, 403):
                raise RpcError(f"HTTP {resp.status}")
            body = await resp.json(content_type=None)
        if not isinstance(body, dict):
            raise RpcError("malformed answer")
        error = body.get('error')
        if error:
            code = error.get('code') if isinstance(error, dict) else None
            message = str(error.get('message') if isinstance(error, dict) else error)[:160]
            if code == 3 or 'revert' in message.lower():
                raise CallReverted(message)
            if code == -32005 or 'rate limit' in message.lower() or 'too many' in message.lower():
                raise _RateLimited()
            raise RpcError(message)
        if 'result' not in body:
            raise RpcError("answer without result")
        return body['result']

    async def call(self, method: str, params: List[Any], priority: Optional[str] = None) -> Any:
        """Result of one request, retried once on another endpoint."""
        last = "no attempt"
        for _ in range(self.ATTEMPTS):
            url = await self._endpoint(priority)
            started = time.monotonic()
            try:
                if url not in self._verified:
                    chain = int(await self._post(url, 'eth_chainId', []), 16)
                    if chain != self.chain_id:
                        raise RpcError(f"endpoint serves chain {chain}, expected {self.chain_id}")
                    self._verified.add(url)
                result = await self._post(url, method, params)
            except CallReverted:
                await RPCProvider.report_success(self.provider, url)
                raise
            except _RateLimited:
                last = "rate limited"
                await RPCProvider.report_rate_limit(self.provider, url, 60)
            except (RpcError, aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                # aiohttp messages can quote the URL, and with it the API key.
                last = str(e) if isinstance(e, RpcError) else type(e).__name__
                await RPCProvider.report_failure(self.provider, url, error_type='rpc_error',
                                                 error_message=last)
            else:
                await RPCProvider.report_success(
                    self.provider, url, int((time.monotonic() - started) * 1000))
                return result
            self.failures += 1
            self.last_failure_at = time.time()
        raise RpcError(f"{method}: {last}")

    async def send_private(self, relay_url: str, raw: str) -> str:
        """Hand a signed transaction to a relay that keeps it out of the mempool."""
        return await self._post(relay_url, 'eth_sendRawTransaction', [raw])


class _RateLimited(Exception):
    pass
