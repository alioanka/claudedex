"""Minimal read-only Solana JSON-RPC client that tries each endpoint in turn."""

import logging
from decimal import Decimal
from typing import Any, List, Optional
from urllib.parse import urlsplit

import aiohttp

logger = logging.getLogger(__name__)


class SolanaClient:
    def __init__(self, rpc_urls: List[str], timeout: int = 30):
        self.rpc_urls = rpc_urls
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.session: Optional[aiohttp.ClientSession] = None

    async def initialize(self) -> None:
        self.session = aiohttp.ClientSession(timeout=self.timeout)

    async def cleanup(self) -> None:
        if self.session:
            await self.session.close()

    async def _request(self, method: str, params: List[Any]) -> Any:
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        for url in self.rpc_urls:
            host = urlsplit(url).hostname   # the full URL may hold an API key
            try:
                async with self.session.post(url, json=payload) as response:
                    data = await response.json() if response.status == 200 else {}
                if data.get('result') is not None:
                    return data['result']
                logger.warning("%s on %s: HTTP %s %s", method, host, response.status,
                               data.get('error', ''))
            except Exception as e:
                logger.warning("%s on %s failed: %s", method, host, type(e).__name__)
        return None

    async def get_balance(self, address: str) -> Optional[Decimal]:
        """SOL balance, or None when no endpoint answered."""
        result = await self._request("getBalance", [address])
        return None if result is None else Decimal(result['value']) / 10 ** 9

    async def get_token_balance(self, address: str, mint: str) -> Optional[Decimal]:
        """Balance over all token accounts, or None when no endpoint answered."""
        result = await self._request(
            "getTokenAccountsByOwner", [address, {"mint": mint}, {"encoding": "jsonParsed"}])
        if result is None:
            return None
        return sum((Decimal(a['account']['data']['parsed']['info']['tokenAmount']['uiAmountString'])
                    for a in result['value']), Decimal(0))
