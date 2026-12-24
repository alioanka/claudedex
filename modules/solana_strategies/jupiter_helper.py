"""Jupiter swap API client: quotes, and sign + send + confirm for live swaps."""
import asyncio
import base64
import json
import logging
import os
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

import aiohttp
import base58
from solders.keypair import Keypair
from solders.null_signer import NullSigner
from solders.signature import Signature
from solders.transaction import VersionedTransaction

from config.jupiter_rate_limiter import SharedJupiterRateLimiter
from modules.solana_strategies.solana_rpc import SOL_MINT, SolanaRPC, redact_url

try:
    from config.rpc_provider import RPCProvider
except ImportError:
    RPCProvider = None

logger = logging.getLogger("SolanaTradingEngine")

JUPITER_LITE = "https://lite-api.jup.ag/swap/v1"
JUPITER_MAIN = "https://api.jup.ag/swap/v1"
JUPITER_PRICE_URL = "https://api.jup.ag/price/v3"
JITO_TX_URL = "https://mainnet.block-engine.jito.wtf/api/v1/transactions"


def _secret(name: str) -> Optional[str]:
    try:
        from security.secrets_manager import secrets
        value = secrets.get(name, default=None, log_access=False)
        if value:
            return value
    except Exception as exc:
        logger.debug("secrets lookup for %s failed: %s", name, type(exc).__name__)
    return os.getenv(name) or None


def jupiter_endpoint() -> Tuple[str, Dict[str, str]]:
    """(swap base URL, headers).

    With an API key the keyed host is used: Jupiter keys are only accepted there,
    in the x-api-key header. The retired v6 host is rewritten to its replacement.
    """
    key = _secret("JUPITER_API_KEY")
    if key and not key.startswith("your_"):     # the placeholder of .env.example
        return JUPITER_MAIN, {"x-api-key": key}
    url = (os.getenv("JUPITER_API_URL") or JUPITER_LITE).strip().rstrip("/")
    if "quote-api.jup.ag" in url:
        return JUPITER_LITE, {}
    if url in ("https://lite-api.jup.ag", "https://api.jup.ag") or url.endswith("jup.ag/ultra"):
        return ("https://api.jup.ag" if "//api." in url else "https://lite-api.jup.ag") + "/swap/v1", {}
    return url, {}


def load_keypair(value: str) -> Keypair:
    """Keypair from a JSON array, base58 or hex secret (64-byte key or 32-byte seed)."""
    value = value.strip()
    if value.startswith("["):
        raw = bytes(json.loads(value))
    else:
        try:
            raw = base58.b58decode(value)
        except ValueError:
            raw = b""
        if len(raw) not in (32, 64):
            try:
                raw = bytes.fromhex(value.removeprefix("0x"))
            except ValueError:
                raw = b""
    if len(raw) == 64:
        return Keypair.from_bytes(raw)
    if len(raw) == 32:
        return Keypair.from_seed(raw)
    raise ValueError("private key is not a 32/64-byte JSON array, base58 or hex string")


@dataclass
class SwapResult:
    """status: confirmed | failed | unknown | blocked.

    failed means nothing was or can still be swapped by this transaction.
    unknown means it may have: never send a replacement before checking balances.
    Amounts are raw units; None when the landed transaction could not be read.
    """
    status: str
    signature: Optional[str] = None
    out_amount: Optional[int] = None
    in_amount: Optional[int] = None
    fee_lamports: int = 0
    sol_delta_lamports: Optional[int] = None
    error: str = ""
    quote: Optional[Dict] = None

    @property
    def ok(self) -> bool:
        return self.status == "confirmed"


class JupiterHelper:
    """Without a private key the helper can only quote; it cannot sign anything."""

    def __init__(
        self,
        solana_rpc_url: Optional[str] = None,
        private_key: Optional[str] = None,
        priority_fee_lamports: Optional[int] = None,
        *,
        jito_tip_lamports: int = 0,
        caller: str = "SolanaTrading",
        rpc: Optional[SolanaRPC] = None,
    ):
        self.api_url, self._headers = jupiter_endpoint()
        self._switched_host = False
        if rpc is None:
            urls = [solana_rpc_url] if solana_rpc_url else []
            if RPCProvider:
                urls += [u for u in (RPCProvider.get_rpcs_sync("SOLANA_RPC", max_count=5) or []) if u not in urls]
            rpc = SolanaRPC(urls)
        self.rpc = rpc
        self.keypair: Optional[Keypair] = load_keypair(private_key) if private_key else None
        # Upper bound for the auto-estimated priority fee, not a fixed bid.
        self.max_priority_fee_lamports = max(0, int(priority_fee_lamports or 1_000_000))
        self.jito_tip_lamports = int(jito_tip_lamports)
        self.rate_limiter = SharedJupiterRateLimiter(caller=caller)
        self._session: Optional[aiohttp.ClientSession] = None
        # 'no_route' (Jupiter answered: cannot be swapped) or 'unavailable'.
        self.last_quote_error: Optional[str] = None
        logger.info("Jupiter endpoint: %s (api key: %s)", self.api_url, "yes" if self._headers else "no")

    @property
    def pubkey(self) -> Optional[str]:
        return str(self.keypair.pubkey()) if self.keypair else None

    async def initialize(self) -> None:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12))

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()
        await self.rpc.close()

    def _switch_host(self) -> bool:
        """One-time move between Jupiter's hosts when the current one is gone or refuses us."""
        if self._headers:
            logger.error("Jupiter refuses JUPITER_API_KEY: continuing without it")
            self._headers, self.api_url = {}, JUPITER_LITE
            return True
        if self._switched_host or self.api_url not in (JUPITER_LITE, JUPITER_MAIN):
            return False
        self._switched_host = True
        self.api_url = JUPITER_MAIN if self.api_url == JUPITER_LITE else JUPITER_LITE
        logger.warning("Jupiter host unusable, switching to %s", self.api_url)
        return True

    async def _request(self, method: str, path: str, *, max_retries: int = 2,
                       urgent: bool = False, **kwargs) -> Tuple[Optional[int], object]:
        """(status, body); status is None when Jupiter could not be reached."""
        await self.initialize()
        attempt = 0
        while True:
            await self.rate_limiter.acquire(urgent=urgent)
            status, body = None, None
            try:
                async with self._session.request(
                    method, f"{self.api_url}{path}", headers=self._headers, **kwargs
                ) as resp:
                    status = resp.status
                    text = await resp.text()
                    try:
                        body = json.loads(text)
                    except ValueError:
                        body = {"error": text[:200]}
                if status == 200:
                    self.rate_limiter.record_success()
                    return status, body
                if status == 429:
                    self.rate_limiter.record_429()  # the next acquire() waits it out
                elif status in (401, 403, 410) and self._switch_host():
                    continue
                elif status < 500:
                    return status, body
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                body = {"error": type(exc).__name__}
                if isinstance(exc, aiohttp.ClientConnectorError) and not self._headers and self._switch_host():
                    continue
            attempt += 1
            if attempt > max_retries:
                return status, body
            await asyncio.sleep(1.0)

    async def get_quote(
        self,
        input_mint: str,
        output_mint: str,
        amount: int,
        slippage_bps: int = 50,
        *,
        max_retries: int = 2,
        restrict_intermediate_tokens: bool = False,
        urgent: bool = False,
    ) -> Optional[Dict]:
        """ExactIn quote, or None with the cause in `last_quote_error`."""
        if amount <= 0:
            self.last_quote_error = "no_route"
            return None
        params = {
            "inputMint": input_mint, "outputMint": output_mint,
            "amount": str(int(amount)), "slippageBps": str(int(slippage_bps)),
        }
        if restrict_intermediate_tokens:
            params["restrictIntermediateTokens"] = "true"
        status, body = await self._request("GET", "/quote", max_retries=max_retries, urgent=urgent, params=params)
        if status == 200 and isinstance(body, dict) and int(body.get("outAmount") or 0) > 0:
            self.last_quote_error = None
            return body
        # A 4xx with a JSON error is an answer about this pair; everything else is an outage.
        if status == 200 or (status in (400, 404) and isinstance(body, dict)):
            self.last_quote_error = "no_route"
        else:
            self.last_quote_error = "unavailable"
        logger.warning(
            "Jupiter quote %s -> %s: %s (HTTP %s, %s)", input_mint[:8], output_mint[:8],
            self.last_quote_error, status, str((body or {}).get("error", ""))[:120] if isinstance(body, dict) else "",
        )
        return None

    async def get_swap_transaction(self, quote: Dict, user_public_key: str, urgent: bool = False) -> Optional[Dict]:
        fee = (
            {"jitoTipLamports": self.jito_tip_lamports} if self.jito_tip_lamports
            else {"priorityLevelWithMaxLamports": {
                "maxLamports": self.max_priority_fee_lamports, "priorityLevel": "high"}}
        )
        status, body = await self._request("POST", "/swap", urgent=urgent, json={
            "quoteResponse": quote,
            "userPublicKey": user_public_key,
            "wrapAndUnwrapSol": True,
            "dynamicComputeUnitLimit": True,
            "prioritizationFeeLamports": fee,
        })
        if status == 200 and isinstance(body, dict) and body.get("swapTransaction"):
            return body
        logger.error("Jupiter swap build failed: HTTP %s %s", status,
                     str(body.get("error", ""))[:200] if isinstance(body, dict) else "")
        return None

    def sign_transaction(self, transaction_b64: str) -> Tuple[str, str]:
        """(signed base64, signature). Keeps signatures other parties already added."""
        if not self.keypair:
            raise RuntimeError("no keypair loaded")
        tx = VersionedTransaction.from_bytes(base64.b64decode(transaction_b64))
        message, ours = tx.message, self.keypair.pubkey()
        signer_keys = list(message.account_keys)[:message.header.num_required_signatures]
        if not signer_keys or signer_keys[0] != ours:
            raise ValueError("transaction fee payer is not our wallet")
        signed = VersionedTransaction(
            message, [self.keypair if key == ours else NullSigner(key) for key in signer_keys])
        signatures: List[Signature] = list(signed.signatures)
        for i, existing in enumerate(tx.signatures):
            if i < len(signatures) and signer_keys[i] != ours and existing != Signature.default():
                signatures[i] = existing
        signed = VersionedTransaction.populate(message, signatures)
        return base64.b64encode(bytes(signed)).decode(), str(signatures[0])

    async def swap(
        self,
        input_mint: str,
        output_mint: str,
        amount: int,
        slippage_bps: int,
        *,
        blocked: Callable[[], bool],
        on_signed: Optional[Callable[[str], Awaitable[None]]] = None,
        restrict_intermediate_tokens: bool = False,
        urgent: bool = False,
    ) -> SwapResult:
        """Quote, sign, send and confirm one live swap.

        `blocked` is evaluated right before signing, so a kill switch that
        appears while the quote is being fetched still stops the broadcast.
        `on_signed` receives the signature before anything is sent, so the
        caller can persist it and recover the swap after a crash.
        """
        if not self.keypair:
            return SwapResult("failed", error="no keypair loaded")
        quote = await self.get_quote(input_mint, output_mint, amount, slippage_bps,
                                     restrict_intermediate_tokens=restrict_intermediate_tokens, urgent=urgent)
        if not quote:
            return SwapResult("failed", error=self.last_quote_error or "no quote")
        built = await self.get_swap_transaction(quote, self.pubkey, urgent=urgent)
        if not built:
            return SwapResult("failed", error="swap build failed", quote=quote)
        if blocked():
            return SwapResult("blocked", error="live gate engaged", quote=quote)
        try:
            signed, signature = self.sign_transaction(built["swapTransaction"])
        except (ValueError, RuntimeError) as exc:
            return SwapResult("failed", error=f"signing: {exc}", quote=quote)

        if on_signed:
            await on_signed(signature)
        logger.info("Sending swap %s", signature)
        status, detail = await self.rpc.send_until_final(
            signed, signature, built.get("lastValidBlockHeight"),
            send_urls=[JITO_TX_URL] if self.jito_tip_lamports else None,
        )
        result = SwapResult(status, signature, error=detail, quote=quote)
        if status in ("confirmed", "failed") and not detail.startswith(("rejected", "blockhash")):
            outcome = await self.rpc.transaction_outcome(signature, self.pubkey)
            if outcome:
                result.fee_lamports = outcome.fee_lamports
                result.sol_delta_lamports = outcome.sol_delta_lamports
                if status == "confirmed":
                    result.out_amount = (
                        outcome.sol_delta_lamports if output_mint == SOL_MINT
                        else outcome.token_deltas.get(output_mint))
                    result.in_amount = (
                        -outcome.sol_delta_lamports if input_mint == SOL_MINT
                        else -outcome.token_deltas.get(input_mint, 0))
        level = logging.INFO if result.ok else logging.ERROR
        logger.log(level, "Swap %s: %s %s", signature, status, detail)
        return result


__all__ = ["JupiterHelper", "SwapResult", "jupiter_endpoint", "load_keypair", "redact_url",
           "JUPITER_PRICE_URL", "SOL_MINT"]
