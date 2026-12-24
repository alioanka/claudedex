"""Small JSON-RPC client for the Solana calls the trading paths depend on.

Every read distinguishes "the chain says zero / not found" from "the RPC did
not answer" (None). Treating the second as the first is how live positions get
dropped or sold twice, so callers must handle None explicitly.
"""
import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import aiohttp

try:
    from config.rpc_provider import RPCProvider
except ImportError:
    RPCProvider = None

logger = logging.getLogger("SolanaTradingEngine")

SOL_MINT = "So11111111111111111111111111111111111111112"
LAMPORTS_PER_SOL = 1_000_000_000
BASE_FEE_LAMPORTS = 5_000
# Rent locked in a new token account; it is not returned unless the account is closed.
TOKEN_ACCOUNT_RENT_LAMPORTS = 2_039_280
# Blocks to wait past a blockhash's end: height and signature status may come from
# different nodes, and one that lags has not seen a transaction that just landed.
EXPIRY_MARGIN = 30

_EXECUTION_METHODS = frozenset({
    "sendTransaction", "getSignatureStatuses", "getBlockHeight", "getTransaction",
    "getTokenAccountsByOwner",
})


def redact_url(url: Optional[str]) -> str:
    """scheme://host only: provider keys live in the path or the query."""
    if not url:
        return "none"
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.hostname}" if parts.hostname else "invalid-url"


class RpcError(Exception):
    """The node answered with a JSON-RPC error (as opposed to not answering)."""

    def __init__(self, error: Any):
        self.error = error if isinstance(error, dict) else {"message": str(error)}
        super().__init__(str(self.error.get("message", "rpc error")))


@dataclass
class TxOutcome:
    """Realised effect of a confirmed transaction on our wallet."""
    fee_lamports: int
    sol_delta_lamports: int          # wallet lamports after - before (fee included)
    token_deltas: Dict[str, int]     # mint -> raw units after - before


class SolanaRPC:
    def __init__(self, urls: Optional[List[str]] = None, timeout_s: float = 12.0):
        self.urls = [u for u in (urls or []) if u]
        if not self.urls and RPCProvider:
            self.urls = [u for u in (RPCProvider.get_rpcs_sync("SOLANA_RPC", max_count=5) or []) if u]
        if not self.urls:
            env_url = os.getenv("SOLANA_RPC_URL")
            self.urls = [env_url] if env_url else []
        self._index = 0
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._session: Optional[aiohttp.ClientSession] = None
        self._decimals: Dict[str, int] = {}

    @property
    def current_url(self) -> Optional[str]:
        return self.urls[self._index % len(self.urls)] if self.urls else None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def call(self, method: str, params: list) -> Any:
        """Return the JSON-RPC result. Tries each endpoint once.

        Raises RpcError for an error reply and ConnectionError when no
        endpoint answered.
        """
        last = "no RPC endpoint configured"
        for _ in range(max(1, len(self.urls))):
            url = self.current_url
            if not url:
                break
            try:
                if RPCProvider:
                    await RPCProvider.acquire_rate_limit(
                        "SOLANA_RPC", method=method,
                        priority="execution" if method in _EXECUTION_METHODS else None)
                session = await self._get_session()
                payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        data = await resp.json(content_type=None)
                        if "error" in data:
                            # -32005 node behind / -32429 rate limited: another node may serve it.
                            if (data["error"] or {}).get("code") in (-32005, -32429):
                                last = f"{redact_url(url)}: {data['error'].get('message')}"
                            else:
                                raise RpcError(data["error"])
                        else:
                            return data.get("result")
                    else:
                        last = f"{redact_url(url)}: HTTP {resp.status}"
                        if resp.status == 429 and RPCProvider:
                            await RPCProvider.report_rate_limit("SOLANA_RPC", url)
            except RpcError:
                raise
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                last = f"{redact_url(url)}: {type(exc).__name__}"
            self._index += 1
        raise ConnectionError(f"{method} failed: {last}")

    async def _read(self, method: str, params: list) -> Tuple[bool, Any]:
        try:
            return True, await self.call(method, params)
        except (RpcError, ConnectionError) as exc:
            logger.debug("RPC read %s: %s", method, exc)
            return False, None

    async def token_balance(self, owner: str, mint: str) -> Optional[Tuple[int, Optional[int]]]:
        """(raw_amount, decimals) across all accounts of `mint`, or None if unknown.

        Filtering by mint covers both the SPL Token and the Token-2022 program.
        """
        ok, result = await self._read("getTokenAccountsByOwner", [
            owner, {"mint": mint}, {"encoding": "jsonParsed", "commitment": "confirmed"},
        ])
        if not ok or not isinstance(result, dict) or "value" not in result:
            return None
        raw, decimals = 0, None
        try:
            for account in result["value"]:
                token_amount = account["account"]["data"]["parsed"]["info"]["tokenAmount"]
                raw += int(token_amount["amount"])
                decimals = int(token_amount["decimals"])
        except (KeyError, TypeError, ValueError):
            return None
        if decimals is not None:
            self._decimals[mint] = decimals
        return raw, decimals

    async def mint_decimals(self, mint: str) -> Optional[int]:
        if mint == SOL_MINT:
            return 9
        if mint not in self._decimals:
            info = await self.mint_info(mint)
            if not info:
                return None
        return self._decimals.get(mint)

    async def mint_info(self, mint: str) -> Optional[Dict]:
        """Parsed mint account ({'program', 'decimals', 'freezeAuthority', 'extensions', ...})."""
        ok, result = await self._read("getAccountInfo", [
            mint, {"encoding": "jsonParsed", "commitment": "confirmed"},
        ])
        try:
            parsed = result["value"]["data"]["parsed"]
            if not ok or parsed.get("type") != "mint":
                return None
            info = dict(parsed["info"], program=result["value"]["data"].get("program"))
            self._decimals[mint] = int(info["decimals"])
            return info
        except (KeyError, TypeError, ValueError):
            return None

    async def mint_blockers(self, mint: str) -> Optional[List[str]]:
        """Mint features that let someone else freeze, tax or take our tokens.

        [] means none found; None means the mint could not be read.
        """
        info = await self.mint_info(mint)
        if info is None:
            return None
        found = []
        if info.get("freezeAuthority"):
            found.append("freeze authority set")
        for ext in info.get("extensions") or []:
            name, state = ext.get("extension"), ext.get("state") or {}
            if name == "nonTransferable":
                found.append("non-transferable")
            elif name == "permanentDelegate" and state.get("delegate"):
                found.append("permanent delegate")
            elif name == "transferHook" and state.get("programId"):
                found.append("transfer hook")
            elif name == "defaultAccountState" and state.get("accountState") == "frozen":
                found.append("accounts start frozen")
            elif name == "transferFeeConfig":
                fees = [state.get("newerTransferFee") or {}, state.get("olderTransferFee") or {}]
                bps = max(int(f.get("transferFeeBasisPoints") or 0) for f in fees)
                if bps or state.get("transferFeeConfigAuthority"):
                    found.append(f"transfer fee {bps} bps (changeable)")
        return found

    async def sol_balance(self, owner: str) -> Optional[int]:
        ok, result = await self._read("getBalance", [owner, {"commitment": "confirmed"}])
        return int(result["value"]) if ok and isinstance(result, dict) and "value" in result else None

    async def block_height(self) -> Optional[int]:
        ok, result = await self._read("getBlockHeight", [{"commitment": "confirmed"}])
        return int(result) if ok and result is not None else None

    async def signature_status(self, signature: str) -> Optional[str]:
        """'confirmed' | 'failed' | 'pending' (not seen or only processed), None if unknown."""
        ok, result = await self._read("getSignatureStatuses", [
            [signature], {"searchTransactionHistory": True},
        ])
        if not ok or not isinstance(result, dict):
            return None
        value = (result.get("value") or [None])[0]
        if not value:
            return "pending"
        if value.get("confirmationStatus") not in ("confirmed", "finalized"):
            return "pending"
        return "failed" if value.get("err") else "confirmed"

    async def transaction_outcome(self, signature: str, owner: str, attempts: int = 5) -> Optional[TxOutcome]:
        """What a landed transaction really did to `owner`'s balances."""
        for attempt in range(attempts):
            ok, tx = await self._read("getTransaction", [signature, {
                "encoding": "jsonParsed", "commitment": "confirmed", "maxSupportedTransactionVersion": 0,
            }])
            if ok and tx and tx.get("meta"):
                try:
                    return self._parse_outcome(tx, owner)
                except (KeyError, TypeError, ValueError, StopIteration) as exc:
                    logger.warning("Could not parse transaction %s: %s", signature[:16], type(exc).__name__)
                    return None
            if attempt < attempts - 1:
                await asyncio.sleep(1.5)
        return None

    @staticmethod
    def _parse_outcome(tx: Dict, owner: str) -> TxOutcome:
        meta = tx["meta"]
        keys = [k["pubkey"] if isinstance(k, dict) else k for k in tx["transaction"]["message"]["accountKeys"]]
        i = keys.index(owner)
        deltas: Dict[str, int] = {}
        for sign, field in ((-1, "preTokenBalances"), (1, "postTokenBalances")):
            for bal in meta.get(field) or []:
                if bal.get("owner") == owner:
                    amount = int(bal["uiTokenAmount"]["amount"])
                    deltas[bal["mint"]] = deltas.get(bal["mint"], 0) + sign * amount
        return TxOutcome(
            fee_lamports=int(meta["fee"]),
            sol_delta_lamports=int(meta["postBalances"][i]) - int(meta["preBalances"][i]),
            token_deltas=deltas,
        )

    async def send_until_final(
        self,
        signed_tx_b64: str,
        signature: str,
        last_valid_block_height: Optional[int],
        *,
        send_urls: Optional[List[str]] = None,
        timeout_s: float = 120.0,
        poll_s: float = 2.0,
    ) -> Tuple[str, str]:
        """Broadcast one signed transaction and wait for a definite answer.

        The same bytes are re-sent until they land or their blockhash expires,
        so a retry can never produce a second fill. Returns (status, detail):
          confirmed - landed and succeeded
          failed    - landed with an error, was rejected by preflight, or expired
                      (it can no longer land; a new transaction is safe)
          unknown   - no definite answer; the caller must not send another one
        """
        params = [signed_tx_b64, {
            "encoding": "base64", "skipPreflight": False,
            "preflightCommitment": "confirmed", "maxRetries": 0,
        }]
        started = time.monotonic()
        maybe_sent = False
        while time.monotonic() - started < timeout_s:
            node = self._index
            try:
                if send_urls:
                    await self._send_direct(send_urls, params)
                else:
                    await self.call("sendTransaction", params)
                maybe_sent = True
            except RpcError as exc:
                message = str(exc)
                # A moved index means another node failed first, perhaps after taking it.
                if not maybe_sent and self._index == node and "already been processed" not in message:
                    return "failed", f"rejected: {_program_error(exc)}"
                maybe_sent = True
            except ConnectionError as exc:
                # The node may have accepted it before the connection dropped.
                maybe_sent = True
                logger.warning("sendTransaction: %s", exc)
            # Later sends skip preflight: the first one already passed it.
            params[1]["skipPreflight"] = True

            # Height is read before the status, so a transaction that landed in
            # the last valid block is still seen by the status read after it.
            height = await self.block_height() if last_valid_block_height else None
            status = await self.signature_status(signature)
            if status == "confirmed":
                return "confirmed", ""
            if status == "failed":
                return "failed", "failed on-chain"
            if status == "pending" and height is not None and height > last_valid_block_height + EXPIRY_MARGIN:
                await asyncio.sleep(poll_s)
                status = await self.signature_status(signature)
                if status == "confirmed":
                    return "confirmed", ""
                if status == "failed":
                    return "failed", "failed on-chain"
                if status == "pending":
                    return "failed", "blockhash expired before landing"
            await asyncio.sleep(poll_s)
        return "unknown", f"no definite status after {timeout_s:.0f}s"

    async def _send_direct(self, urls: List[str], params: list) -> None:
        session = await self._get_session()
        for url in urls:
            payload = {"jsonrpc": "2.0", "id": 1, "method": "sendTransaction",
                       "params": [params[0], {"encoding": "base64"}]}
            try:
                async with session.post(url, json=payload) as resp:
                    data = await resp.json(content_type=None)
                    if resp.status == 200 and "error" not in data:
                        return
                    logger.warning("%s refused the transaction: HTTP %s", redact_url(url), resp.status)
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                logger.warning("%s: %s", redact_url(url), type(exc).__name__)


def _program_error(exc: RpcError) -> str:
    """Error text plus the last program logs, which name the failing program."""
    data = exc.error.get("data")
    logs = (data.get("logs") or [])[-2:] if isinstance(data, dict) else []
    return " | ".join([str(exc), *logs])[:400]
