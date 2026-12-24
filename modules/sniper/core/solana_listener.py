"""Finds newly created Solana pools.

Pool creations always touch a low-traffic account (pump.fun's migration
authority, Raydium's pool-creation fee accounts), so polling that account's
signatures sees every new pool for a handful of RPC calls a minute. Watching the
AMM programs themselves returns almost only swaps.

pump.fun tokens are picked up when they graduate to PumpSwap: before that they
have no pool, and nearly all of them never reach the liquidity gate.
"""
import hashlib
import logging
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import base58

from modules.solana_strategies.solana_rpc import SOL_MINT, RpcError, SolanaRPC

logger = logging.getLogger("SolanaListener")

QUOTE_MINTS = {
    SOL_MINT,
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",   # USDC
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",   # USDT
}
SIGNATURE_PAGE = 100
MAX_POOL_AGE_S = 3600.0
FETCH_ATTEMPTS = 5


def _anchor(name: str) -> bytes:
    return hashlib.sha256(f"global:{name}".encode()).digest()[:8]


@dataclass(frozen=True)
class PoolSource:
    name: str
    watch: str                       # account whose signatures are polled
    program: str
    create: Tuple[bytes, ...]        # instruction data prefixes that create a pool
    pool_at: int                     # account positions inside that instruction
    base_at: int
    quote_at: int


SOURCES = {s.name: s for s in (
    PoolSource("pump_fun", "39azUYFWPz3VHgKCf3VChUwbpURdCHRxjWVowf5jUJjg",
               "pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA", (_anchor("create_pool"),), 0, 3, 4),
    PoolSource("raydium_v4", "7YttLkHDoNj9wyDur5pM1ejNaAvT9X4eqaYcHQqtj2G5",
               "675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8", (b"\x01",), 4, 8, 9),
    PoolSource("raydium_cpmm", "DNXgeM9EiiaAbaWvwjHj9fQQLAX5ZsfHyvmYUNRAdNC8",
               "CPMMoo8L3F4NbTegBCKVNunggL7H1ZpdTHKxQB5qKP1C",
               (_anchor("initialize"), _anchor("initialize_v2")), 3, 4, 5),
)}


@dataclass
class NewPool:
    mint: str
    pool: str
    source: str
    created_at: float        # unix time of the block
    seen_at: float
    signature: str


def parse_pool_creation(tx: Dict, source: PoolSource) -> Optional[Tuple[str, str]]:
    """(token mint, pool address) when the transaction creates a pool, else None."""
    if not tx or (tx.get("meta") or {}).get("err") is not None:
        return None
    instructions = list(tx["transaction"]["message"].get("instructions") or [])
    for inner in (tx.get("meta") or {}).get("innerInstructions") or []:
        instructions += inner.get("instructions") or []
    for ix in instructions:
        accounts = ix.get("accounts") or []
        if ix.get("programId") != source.program or len(accounts) <= source.quote_at:
            continue
        try:
            data = base58.b58decode(ix.get("data") or "")
        except ValueError:
            continue
        if not data.startswith(source.create):
            continue
        base, quote = accounts[source.base_at], accounts[source.quote_at]
        if base in QUOTE_MINTS:
            base, quote = quote, base
        if quote in QUOTE_MINTS and base not in QUOTE_MINTS:
            return base, accounts[source.pool_at]
    return None


def enabled_sources() -> List[PoolSource]:
    names = [n.strip().lower() for n in os.getenv("SNIPER_AMM_SOURCES", "raydium_v4,pump_fun").split(",") if n.strip()]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        logger.warning("Unknown pool sources ignored: %s (known: %s)", ", ".join(unknown), ", ".join(SOURCES))
    return [SOURCES[n] for n in names if n in SOURCES] or [SOURCES["pump_fun"]]


class SolanaListener:
    def __init__(self, rpc: SolanaRPC):
        self.rpc = rpc
        self.sources = enabled_sources()
        self.poll_interval = max(5.0, float(os.getenv("SNIPER_POLL_INTERVAL", "20")))
        self._cursor: Dict[str, str] = {}             # source -> newest signature seen
        self._backlog: deque = deque(maxlen=1000)     # (source, signature info, failed fetches)
        self._last_ok = 0.0
        self._last_error = "not polled yet"
        self._last_error_log = 0.0
        self.stats = {"polls": 0, "pools_detected": 0, "not_a_pool": 0, "unreadable": 0, "gaps": 0,
                      "by_source": {s.name: 0 for s in self.sources}}

    @property
    def status(self) -> str:
        if self._last_ok and time.monotonic() - self._last_ok < 5 * self.poll_interval:
            return "ok"
        if any(code in self._last_error for code in ("401", "403")):
            return "rpc_auth_failed"
        return "rpc_unavailable" if self.stats["polls"] else "starting"

    async def poll(self) -> List[NewPool]:
        """One round: new signatures of every source, then their transactions."""
        self.stats["polls"] += 1
        for source in self.sources:
            await self._collect(source)
        pools, lost = [], 0
        for _ in range(len(self._backlog)):
            source, info, failures = self._backlog.popleft()
            try:
                tx = await self.rpc.call("getTransaction", [info["signature"], {
                    "encoding": "jsonParsed", "commitment": "confirmed", "maxSupportedTransactionVersion": 0}])
                found = parse_pool_creation(tx, source) if tx else None
                lost = 0
            except (RpcError, ConnectionError, KeyError, TypeError) as exc:
                logger.debug("getTransaction: %s", exc)
                tx = None
                lost = lost + 1 if isinstance(exc, ConnectionError) else 0
            if tx is None:
                if failures + 1 < FETCH_ATTEMPTS:
                    self._backlog.append((source, info, failures + 1))
                else:
                    self.stats["unreadable"] += 1
                if lost >= 3:
                    break          # the node is down; working off the backlog would only add timeouts
                continue
            if not found:
                self.stats["not_a_pool"] += 1
                continue
            self.stats["pools_detected"] += 1
            self.stats["by_source"][source.name] += 1
            pools.append(NewPool(found[0], found[1], source.name, float(tx.get("blockTime") or time.time()),
                                 time.time(), info["signature"]))
            logger.info("New %s pool: %s", source.name, found[0])
        return pools

    async def _collect(self, source: PoolSource) -> None:
        options = {"limit": SIGNATURE_PAGE, "commitment": "confirmed"}
        cursor = self._cursor.get(source.name)
        if cursor:
            options["until"] = cursor
        try:
            found = await self.rpc.call("getSignaturesForAddress", [source.watch, options]) or []
        except (RpcError, ConnectionError) as exc:
            self._last_error = str(exc)
            if time.monotonic() - self._last_error_log > 900 or not self._last_error_log:
                self._last_error_log = time.monotonic()
                logger.error("No new pools can be seen: %s", exc)
            return
        self._last_ok = time.monotonic()
        if not found:
            return
        if cursor and len(found) == SIGNATURE_PAGE:
            self.stats["gaps"] += 1       # more than one page since the last poll: older ones are skipped
        self._cursor[source.name] = found[0]["signature"]
        oldest = time.time() - MAX_POOL_AGE_S
        for info in reversed(found):
            if info.get("err") is None and float(info.get("blockTime") or time.time()) >= oldest:
                self._backlog.append((source, info, 0))
