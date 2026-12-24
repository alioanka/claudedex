"""
Token safety verdicts from GoPlus and honeypot.is (both keyless).

A verdict separates three things callers must not confuse:
  * `blockers`       - confirmed reasons nobody should buy (honeypot, sell tax...)
  * `live_blockers`  - missing protection or missing data; real money must not
                       be risked on them, paper trading may record and go on
  * `available`      - False when no source answered. Unknown is never "safe".
"""

import asyncio
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

GOPLUS_URL = "https://api.gopluslabs.io/api/v1"
HONEYPOT_URL = "https://api.honeypot.is/v2/IsHoneypot"

GOPLUS_CHAIN_IDS = {
    'ethereum': 1, 'bsc': 56, 'polygon': 137, 'arbitrum': 42161, 'base': 8453,
    'optimism': 10, 'avalanche': 43114, 'fantom': 250, 'cronos': 25,
    'pulsechain': 369, 'monad': 143,
}
HONEYPOT_CHAIN_IDS = {'ethereum': 1, 'bsc': 56, 'base': 8453}

EVM_ADDRESS = re.compile(r'^0x[0-9a-fA-F]{40}$')
SOLANA_ADDRESS = re.compile(r'^[1-9A-HJ-NP-Za-km-z]{32,44}$')
_DEAD_ADDRESSES = {
    '0x0000000000000000000000000000000000000000',
    '0x000000000000000000000000000000000000dead',
    '0x0000000000000000000000000000000000000001',
}


def infer_chain(address: str, chain: Optional[str] = None) -> Optional[str]:
    """Chain of a token address, or None when `address` is not one (a perp
    symbol, a pair key...)."""
    if EVM_ADDRESS.match(address or ''):
        return (chain or 'ethereum').lower()
    if SOLANA_ADDRESS.match(address or ''):
        return 'solana'
    return None


@dataclass
class TokenSafety:
    address: str
    chain: str
    available: bool = False
    honeypot: Optional[bool] = None
    buy_tax: Optional[float] = None    # fractions: 0.05 = 5%
    sell_tax: Optional[float] = None
    verified: Optional[bool] = None
    proxy: Optional[bool] = None
    mintable: Optional[bool] = None
    pausable: Optional[bool] = None
    blacklist: Optional[bool] = None
    owner_renounced: Optional[bool] = None
    top10_pct: Optional[float] = None
    holder_count: Optional[int] = None
    lp_locked_pct: Optional[float] = None
    creator_pct: Optional[float] = None
    blockers: List[str] = field(default_factory=list)
    live_blockers: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)

    def reject_reason(self, live: bool) -> Optional[str]:
        reasons = self.blockers + (self.live_blockers if live else [])
        return ', '.join(reasons) or None

    def as_metadata(self) -> Dict[str, Any]:
        return {
            'available': self.available, 'sources': self.sources,
            'honeypot': self.honeypot, 'buy_tax': self.buy_tax,
            'sell_tax': self.sell_tax, 'lp_locked_pct': self.lp_locked_pct,
            'top10_pct': self.top10_pct, 'verified': self.verified,
            'would_block_live': self.live_blockers,
        }


def _flag(data: Dict, key: str) -> Optional[bool]:
    value = data.get(key)
    if isinstance(value, dict):  # Solana wraps flags as {"status": "0", ...}
        value = value.get('status')
    return None if value in (None, '') else str(value) == '1'


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class TokenSafetyChecker:
    def __init__(self, max_tax: float = 0.10, min_lp_locked_pct: float = 50.0,
                 cache_ttl: float = 300.0):
        self.max_tax = max_tax
        self.min_lp_locked_pct = min_lp_locked_pct
        self.cache_ttl = cache_ttl
        self._cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        self._session: Optional[aiohttp.ClientSession] = None
        self._gate = asyncio.Semaphore(2)  # GoPlus allows ~30 calls/min keyless

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def _get(self, url: str, params: Dict) -> Any:
        """GET JSON, or None when the source cannot answer."""
        try:
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=10, connect=5))
            async with self._gate, self._session.get(url, params=params) as response:
                if response.status != 200:
                    logger.debug("safety source %s -> HTTP %s", url, response.status)
                    return None
                return await response.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, OSError) as e:
            logger.debug("safety source %s failed: %s", url, e)
            return None

    async def check(self, address: str, chain: str, force: bool = False) -> TokenSafety:
        chain = (chain or '').lower()
        key = (chain, address if chain == 'solana' else address.lower())
        hit = self._cache.get(key)
        if hit and not force and time.monotonic() - hit[1] < self.cache_ttl:
            return hit[0]
        safety = TokenSafety(address=address, chain=chain)
        if chain == 'solana':
            await self._goplus_solana(safety)
        else:
            await asyncio.gather(self._goplus_evm(safety), self._honeypot_is(safety))
        self._judge(safety)
        if safety.available:  # an outage must be retried, not remembered
            self._cache[key] = (safety, time.monotonic())
            while len(self._cache) > 1000:
                self._cache.popitem(last=False)
        return safety

    @staticmethod
    def _goplus_row(data: Any, address: str) -> Dict:
        result = data.get('result') if isinstance(data, dict) else None
        if not isinstance(result, dict):
            return {}
        row = result.get(address) or result.get(address.lower())
        return row if isinstance(row, dict) else {}

    async def _goplus_evm(self, s: TokenSafety) -> None:
        chain_id = GOPLUS_CHAIN_IDS.get(s.chain)
        if chain_id is None:
            return
        row = self._goplus_row(await self._get(
            f"{GOPLUS_URL}/token_security/{chain_id}",
            {'contract_addresses': s.address}), s.address)
        if not row:
            return
        s.available = True
        s.sources.append('goplus')
        if _flag(row, 'is_honeypot') is not None:
            s.honeypot = bool(s.honeypot) or _flag(row, 'is_honeypot')
        for attr in ('buy_tax', 'sell_tax'):
            self._raise_tax(s, attr, _float(row.get(attr)))
        s.verified = _flag(row, 'is_open_source')
        s.proxy = _flag(row, 'is_proxy')
        s.mintable = _flag(row, 'is_mintable')
        s.pausable = _flag(row, 'transfer_pausable')
        s.blacklist = _flag(row, 'is_blacklisted')
        owner = row.get('owner_address')
        if owner is not None:
            s.owner_renounced = owner == '' or owner.lower() in _DEAD_ADDRESSES
        s.holder_count = int(_float(row.get('holder_count')) or 0) or None
        s.top10_pct = self._top10(row.get('holders'))
        creator = _float(row.get('creator_percent'))
        s.creator_pct = creator * 100 if creator is not None else None
        lps = [h for h in row.get('lp_holders') or [] if isinstance(h, dict)]
        if lps:
            s.lp_locked_pct = 100 * sum(
                _float(h.get('percent')) or 0 for h in lps
                if str(h.get('is_locked')) == '1'
                or str(h.get('address', '')).lower() in _DEAD_ADDRESSES)
        for key, label in (
                ('cannot_sell_all', 'cannot sell full balance'),
                ('cannot_buy', 'buying disabled'),
                ('can_take_back_ownership', 'ownership can be reclaimed'),
                ('hidden_owner', 'hidden owner'),
                ('owner_change_balance', 'owner can change balances'),
                ('selfdestruct', 'contract can self-destruct')):
            if _flag(row, key):
                s.blockers.append(label)

    async def _goplus_solana(self, s: TokenSafety) -> None:
        row = self._goplus_row(await self._get(
            f"{GOPLUS_URL}/solana/token_security",
            {'contract_addresses': s.address}), s.address)
        if not row:
            return
        s.available = True
        s.sources.append('goplus')
        s.mintable = _flag(row, 'mintable')
        s.pausable = _flag(row, 'freezable')
        s.honeypot = bool(_flag(row, 'non_transferable'))
        s.owner_renounced = not (s.mintable or s.pausable)
        s.holder_count = int(_float(row.get('holder_count')) or 0) or None
        s.top10_pct = self._top10(row.get('holders'))
        fee = row.get('transfer_fee') or {}
        rate = _float((fee.get('current_fee_rate') or {}).get('fee_rate')) \
            if isinstance(fee, dict) else None
        s.buy_tax = s.sell_tax = (rate / 10_000 if rate else 0.0)
        burns = [_float(d.get('burn_percent')) for d in row.get('dex') or []
                 if isinstance(d, dict)]
        burns = [b for b in burns if b is not None]
        if burns:
            s.lp_locked_pct = max(burns)
        for key, label in (('freezable', 'accounts can be frozen'),
                           ('balance_mutable_authority', 'balances can be changed'),
                           ('closable', 'mint can be closed')):
            if _flag(row, key):
                s.blockers.append(label)

    async def _honeypot_is(self, s: TokenSafety) -> None:
        chain_id = HONEYPOT_CHAIN_IDS.get(s.chain)
        if chain_id is None:
            return
        data = await self._get(HONEYPOT_URL, {'address': s.address, 'chainID': str(chain_id)})
        if not isinstance(data, dict) or not data.get('simulationSuccess'):
            return
        verdict = (data.get('honeypotResult') or {}).get('isHoneypot')
        if verdict is None:
            return
        s.available = True
        s.sources.append('honeypot.is')
        s.honeypot = bool(s.honeypot) or bool(verdict)
        sim = data.get('simulationResult') or {}
        for attr, key in (('buy_tax', 'buyTax'), ('sell_tax', 'sellTax')):
            percent = _float(sim.get(key))
            self._raise_tax(s, attr, percent / 100 if percent is not None else None)

    @staticmethod
    def _raise_tax(s: TokenSafety, attr: str, value: Optional[float]) -> None:
        """Sources disagree at times; keep the worse number."""
        if value is not None:
            setattr(s, attr, max(getattr(s, attr) or 0.0, value))

    @staticmethod
    def _top10(holders: Any) -> Optional[float]:
        rows = [h for h in holders or [] if isinstance(h, dict)]
        if not rows:
            return None
        # Pools, lockers and burn addresses are not sellers.
        wallets = [_float(h.get('percent')) or 0 for h in rows
                   if str(h.get('is_contract')) != '1' and str(h.get('is_locked')) != '1'
                   and str(h.get('address', '')).lower() not in _DEAD_ADDRESSES]
        return 100 * sum(sorted(wallets, reverse=True)[:10])

    def _judge(self, s: TokenSafety) -> None:
        if s.honeypot:
            s.blockers.insert(0, 'honeypot')
        for label, tax in (('buy', s.buy_tax), ('sell', s.sell_tax)):
            if tax is not None and tax > self.max_tax:
                s.blockers.append(f'{label} tax {tax:.0%}')
        if not s.available:
            s.live_blockers.append('no safety source answered')
            return
        if s.honeypot is None:
            s.live_blockers.append('honeypot status unknown')
        if s.buy_tax is None or s.sell_tax is None:
            s.live_blockers.append('taxes unknown')
        if s.mintable and not s.owner_renounced:
            s.live_blockers.append('supply can be minted')
        if s.lp_locked_pct is None:
            s.live_blockers.append('liquidity lock unknown')
        elif s.lp_locked_pct < self.min_lp_locked_pct:
            s.live_blockers.append(f'only {s.lp_locked_pct:.0f}% of liquidity locked')
