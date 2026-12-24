"""Small Solana JSON-RPC client over the shared endpoint pool."""
import asyncio
import logging
import time
from typing import Any, List, Optional

import aiohttp

from config.rpc_provider import RPCProvider

logger = logging.getLogger("CopyTradingEngine")

TOKEN_PROGRAMS = (
    "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
    "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb",  # Token-2022
)


class RpcError(Exception):
    """No endpoint answered. Never carries the URL, which embeds the API key."""


class SolanaRpc:
    ATTEMPTS = 2

    def __init__(self):
        self._session: Optional[aiohttp.ClientSession] = None

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _endpoint(self, priority: Optional[str]) -> tuple:
        # Helius first: the public endpoints throttle a polling client at once.
        for provider in ('HELIUS_API', 'SOLANA_RPC'):
            url = await RPCProvider.get_rpc(provider, priority=priority)
            if url and (provider == 'SOLANA_RPC' or 'helius-rpc.com' in url):
                return provider, url
        raise RpcError('no Solana RPC endpoint available')

    async def call(self, method: str, params: List[Any],
                   priority: Optional[str] = None) -> Any:
        """Result of one RPC call; raises RpcError when nobody could answer."""
        if self._session is None:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        problem = 'unknown'
        for _ in range(self.ATTEMPTS):
            provider, url = await self._endpoint(priority)
            started = time.monotonic()
            try:
                async with self._session.post(url, json={
                        'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params}) as resp:
                    if resp.status == 429:
                        problem = 'rate limited'
                        await RPCProvider.report_rate_limit(provider, url, 60)
                        continue
                    data = await resp.json(content_type=None) if resp.status == 200 else None
                    problem = f'HTTP {resp.status}'
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                data, problem = None, type(e).__name__
            if not isinstance(data, dict):
                await RPCProvider.report_failure(provider, url, error_type=problem)
                continue
            await RPCProvider.report_success(
                provider, url, latency_ms=int((time.monotonic() - started) * 1000))
            if data.get('error'):
                error = data['error']
                raise RpcError(f"{method}: {error.get('message') if isinstance(error, dict) else error}")
            return data.get('result')
        raise RpcError(f'{method}: {problem}')

    async def token_balance(self, owner: str, mint: str) -> int:
        """Raw balance over all of the owner's accounts for the mint."""
        result = await self.call('getTokenAccountsByOwner', [
            owner, {'mint': mint}, {'encoding': 'jsonParsed'}], priority='execution')
        return sum(
            int(a['account']['data']['parsed']['info']['tokenAmount']['amount'])
            for a in (result or {}).get('value') or []
        )

    async def held_mints(self, owner: str) -> set:
        held = set()
        for program in TOKEN_PROGRAMS:
            result = await self.call('getTokenAccountsByOwner', [
                owner, {'programId': program}, {'encoding': 'jsonParsed'}])
            for account in (result or {}).get('value') or []:
                info = account['account']['data']['parsed']['info']
                if int(info['tokenAmount']['amount']) > 0:
                    held.add(info['mint'])
        return held

    async def get_transaction(self, signature: str) -> Optional[dict]:
        """Parsed transaction, or None while the node does not know it yet."""
        return await self.call('getTransaction', [signature, {
            'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 0,
            'commitment': 'confirmed'}])

    async def signature_state(self, signature: str) -> str:
        """'confirmed', 'failed' or 'unknown'."""
        result = await self.call('getSignatureStatuses', [
            [signature], {'searchTransactionHistory': True}], priority='execution')
        status = ((result or {}).get('value') or [None])[0]
        if not status:
            return 'unknown'
        if status.get('err') is not None:
            return 'failed'
        return ('confirmed' if status.get('confirmationStatus') in ('confirmed', 'finalized')
                else 'unknown')
