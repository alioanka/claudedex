"""Measures Solana round trips (SOL -> token -> SOL) through Jupiter.

Observation only. Jupiter's own router already routes across every pool, two
HTTP quotes are seconds old by the time a bundle could be built, and each quote
is taken from the request budget that copy trading and the Solana module need to
send real orders. The numbers show whether that ever leaves anything to take.
"""
import asyncio
import json
import logging
import time
import uuid
from collections import Counter, deque
from datetime import datetime
from typing import Any, Dict, Optional

import aiohttp

from config.jupiter_rate_limiter import SharedJupiterRateLimiter
from core.dry_run import is_global_kill_switch, is_module_paused
from modules.arbitrage.arbitrage_engine import save_runtime_stats
from modules.arbitrage.settings import as_float

logger = logging.getLogger("SolanaArbitrageEngine")

JUPITER_QUOTE = "https://lite-api.jup.ag/swap/v1/quote"
SOL = 'So11111111111111111111111111111111111111112'
TOKENS = {   # symbol -> mint; USDC first because it also prices SOL
    'USDC': 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v',
    'USDT': 'Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB',
    'JUP': 'JUPyiwrYJFskUPiHa7hkeR8VUtAeFoSYbKedZNsDvCN',
    'RAY': '4k3Dyjzvzp8eMZWUXbBCjEvwSkkk59S5iCNLY3QrkX6R',
    'BONK': 'DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263',
    'WIF': 'EKpQGSJtjMFqKZ9KQanSqYXRcFBfBopzLHYxdM65zcjm',
}
PAIR_INTERVAL_S = 30.0
# Two signatures plus an ordinary priority fee; the bundle tip comes on top.
NETWORK_FEE_LAMPORTS = 110_000
# A wider round trip is a broken pool in the route.
MAX_PLAUSIBLE_FRAC = 0.03


class SolanaArbitrageEngine:
    chain_name = 'solana'

    def __init__(self, config: Dict[str, Any], db_pool):
        self.db_pool = db_pool
        self.is_running = False
        self.last_loop_at: Optional[float] = None
        self.limiter = SharedJupiterRateLimiter(caller="SolanaArbitrage")
        self.session: Optional[aiohttp.ClientSession] = None
        self.sol_usd: Optional[float] = None
        self._stats = Counter(scans=0, opportunities_found=0)
        self._margins: deque = deque(maxlen=500)
        self._open: set = set()
        self._last_tick_at: Optional[datetime] = None
        self._last_error: Optional[str] = None
        self._reported_at = time.monotonic()
        self.apply_config(config)

    def apply_config(self, config: Dict[str, Any]) -> None:
        self.amount = int(as_float(config.get('sol_trade_amount'), 1, 0.01, 1000) * 1e9)
        self.threshold = as_float(config.get('sol_arb_threshold'), 0.2, 0, 100) / 100
        self.tip = int(as_float(config.get('jito_tip_lamports'), 10_000, 0, 1e9))

    async def initialize(self) -> None:
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10))
        logger.info("[SOLANA] observing %d round trips of %.2f SOL", len(TOKENS), self.amount / 1e9)

    async def _quote(self, source: str, target: str, amount: int) -> int:
        await self.limiter.acquire()
        async with self.session.get(JUPITER_QUOTE, params={
                'inputMint': source, 'outputMint': target, 'amount': str(amount),
                'slippageBps': 0}) as resp:
            if resp.status == 429:
                self.limiter.record_429()
                raise ConnectionError("Jupiter rate limited")
            if resp.status != 200:
                raise ConnectionError(f"Jupiter HTTP {resp.status}")
            data = await resp.json(content_type=None)
        self.limiter.record_success()
        out = int(data.get('outAmount') or 0)
        if out <= 0:
            raise ValueError("quote without output")
        return out

    async def _check(self, symbol: str) -> None:
        middle = await self._quote(SOL, TOKENS[symbol], self.amount)
        if symbol == 'USDC':
            self.sol_usd = (middle / 1e6) / (self.amount / 1e9)
        returned = await self._quote(TOKENS[symbol], SOL, middle)
        self._stats['scans'] += 1
        self._last_tick_at = datetime.now()
        gross = returned - self.amount
        net = gross - self.tip - NETWORK_FEE_LAMPORTS
        self._margins.append(net / self.amount * 10_000)
        if (net <= 0 or net / self.amount < self.threshold
                or gross / self.amount > MAX_PLAUSIBLE_FRAC):
            self._open.discard(symbol)
            return
        if symbol not in self._open:       # one paper trade per gap, not per look
            self._open.add(symbol)
            self._stats['opportunities_found'] += 1
            await self._record(symbol, gross, net)

    async def _record(self, symbol: str, gross: int, net: int) -> None:
        logger.info("[SOLANA] paper trade SOL->%s->SOL: gross %.1f bps, net %.6f SOL", symbol,
                    gross / self.amount * 10_000, net / 1e9)
        if not self.db_pool or not self.sol_usd:
            return
        amount = self.amount / 1e9
        entry, pnl = amount * self.sol_usd, net / 1e9 * self.sol_usd
        async with self.db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO arbitrage_trades (
                    trade_id, token_address, chain, buy_dex, sell_dex, side, entry_price,
                    exit_price, amount, amount_eth, entry_usd, exit_usd, profit_loss,
                    profit_loss_pct, spread_pct, status, is_simulated, tx_hash,
                    eth_price_at_trade, metadata, exit_timestamp
                ) VALUES ($1, $2, 'solana', 'jupiter', 'jupiter', 'buy', $3, $4, $5, $5, $6, $7,
                          $8, $9, $10, 'closed', true, 'DRY_RUN', $3, $11::jsonb, NOW())
                """, f"arb_{uuid.uuid4().hex[:12]}", TOKENS[symbol], self.sol_usd,
                self.sol_usd * (1 + net / self.amount), amount, entry, entry + pnl, pnl,
                net / self.amount * 100, gross / self.amount * 100,
                json.dumps({'chain': 'solana', 'token_symbol': symbol, 'dry_run': True,
                            'pair_symbol': f"{symbol}/SOL", 'assumes_uncontested_fill': True,
                            'gas_cost': (gross - net) / 1e9 * self.sol_usd}))

    async def run(self) -> None:
        self.is_running = True
        symbols = list(TOKENS)
        turn = 0
        while self.is_running:
            self.last_loop_at = time.monotonic()
            if not (is_global_kill_switch() or is_module_paused('arbitrage')):
                symbol = symbols[turn % len(symbols)]
                turn += 1
                try:
                    await self._check(symbol)
                    self._last_error = None
                except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError, ValueError) as e:
                    error = str(e) or type(e).__name__
                    if error != self._last_error:
                        logger.warning("[SOLANA] %s not quoted: %s", symbol, error)
                    self._last_error = error
            self._report()
            await self.persist_stats()
            await asyncio.sleep(PAIR_INTERVAL_S)

    def _report(self) -> None:
        if time.monotonic() - self._reported_at < 3600:
            return
        self._reported_at = time.monotonic()
        if self._margins:
            ordered = sorted(self._margins)
            logger.info("[SOLANA] SPREAD DISTRIBUTION: %d round trips, net median %.1f bps, "
                        "best %.1f bps", len(ordered), ordered[len(ordered) // 2], ordered[-1])

    async def persist_stats(self) -> None:
        if not self.db_pool:
            return
        try:
            await save_runtime_stats(self.db_pool, 'solana', {
                'chain': 'solana', 'mode': 'observe', 'scans': self._stats['scans'],
                'opportunities_found': self._stats['opportunities_found'],
                'opportunities_executed': 0, 'shadow_mode': True, 'live_execution_enabled': False,
                'best_margin_bps': round(self._margins[-1], 2) if self._margins else None,
                'last_tick_at': self._last_tick_at and self._last_tick_at.isoformat(),
                'last_error': self._last_error, 'near_misses': [], 'near_miss_counters': {},
            })
        except Exception as e:
            logger.warning("[SOLANA] runtime stats not saved: %s", e)

    async def stop(self) -> None:
        self.is_running = False
        await self.persist_stats()
        if self.session:
            await self.session.close()
            self.session = None
