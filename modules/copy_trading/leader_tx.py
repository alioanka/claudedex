"""Turn a leader's raw transaction into the trades it represents. Pure functions.

A trade is recognised by opposite flows in the leader's own balances: one token
in and something out (buy), or one token out and something in (sell). Judging by
balances rather than by a list of DEX program ids or method selectors covers
every venue and cannot be fooled by a router we have never seen.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

from modules.copy_trading.chains import (
    EVM_USD_TOKENS,
    SOLANA_USD_MINTS,
    WRAPPED_NATIVE,
    WSOL_MINT,
)

# Opening or closing token accounts moves ~0.002 SOL of rent each, so smaller
# SOL flows say nothing about a trade.
MIN_SOL_FLOW = 0.005
MIN_USD_FLOW = 0.5
# Staked SOL is a carry position, not a token call.
LIQUID_STAKING_MINTS = frozenset({
    "mSoLzYCxHdYgdzU16g5QSh3i5K3z3KZK7ytfqcJm7So",
    "J1toso1uCk3RLmjorhTtrVwY9HJ7X8V9yYac6Y7kGCPn",
    "bSo13r4TkiE4KumL71LsHTPpL2euBYLFx6h9HP3piy1",
})
_ERC20_TRANSFER_SELECTORS = ('0xa9059cbb', '0x23b872dd')


@dataclass(frozen=True)
class LeaderTrade:
    chain: str
    wallet: str
    tx_hash: str
    side: str                        # 'buy' | 'sell'
    token: str
    amount: float                    # tokens moved, UI units
    decimals: Optional[int]
    native_amount: float             # native coin paid (buy) or received (sell)
    usd_amount: float                # stablecoins paid or received
    sold_fraction: Optional[float]   # share of the leader's bag sold; None = unknown
    timestamp: Optional[float]       # epoch seconds

    def value_usd(self, native_price: Optional[float]) -> Optional[float]:
        """USD size of the trade, or None when it was paid in another token."""
        value = self.usd_amount
        if self.native_amount > 0:
            if not native_price:
                return None
            value += self.native_amount * native_price
        return value if value > 0 else None

    def price_usd(self, native_price: Optional[float]) -> Optional[float]:
        value = self.value_usd(native_price)
        return value / self.amount if value and self.amount > 0 else None

    @property
    def time(self) -> Optional[datetime]:
        if self.timestamp is None:
            return None
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc)


def _classify(chain: str, wallet: str, tx_hash: str, timestamp: Optional[float],
              deltas: Dict[str, float], decimals: Dict[str, int],
              native_flow: float, usd_flow: float,
              before: Optional[Dict[str, float]]) -> List[LeaderTrade]:
    """Sells first, so a token-to-token rotation frees a slot before it buys."""
    bought = [t for t, d in deltas.items() if d > 0]
    sold = [t for t, d in deltas.items() if d < 0]
    paid = native_flow < 0 or usd_flow < 0
    received = native_flow > 0 or usd_flow > 0
    trades: List[LeaderTrade] = []

    # Two or more tokens on one side is liquidity being added or removed.
    if len(sold) == 1 and (received or len(bought) == 1):
        token = sold[0]
        amount = -deltas[token]
        fraction = None
        if before is not None and before.get(token, 0.0) > 0:
            fraction = min(1.0, amount / before[token])
        trades.append(LeaderTrade(
            chain, wallet, tx_hash, 'sell', token, amount, decimals.get(token),
            max(native_flow, 0.0), max(usd_flow, 0.0), fraction, timestamp,
        ))
    if len(bought) == 1 and (paid or len(sold) == 1):
        token = bought[0]
        trades.append(LeaderTrade(
            chain, wallet, tx_hash, 'buy', token, deltas[token], decimals.get(token),
            max(-native_flow, 0.0), max(-usd_flow, 0.0), None, timestamp,
        ))
    return trades


def _solana_balances(rows: Optional[Iterable[dict]], wallet: str,
                     decimals: Dict[str, int]) -> Dict[str, float]:
    totals: Dict[str, float] = {}
    for row in rows or []:
        # Pools and routers appear in the same lists; without the owner check
        # their opposite deltas cancel the leader's.
        if row.get('owner') != wallet or not row.get('mint'):
            continue
        token = row.get('uiTokenAmount') or {}
        try:
            places = int(token.get('decimals') or 0)
            amount = int(token.get('amount') or 0) / 10 ** places
        except (TypeError, ValueError):
            continue
        decimals[row['mint']] = places
        totals[row['mint']] = totals.get(row['mint'], 0.0) + amount
    return totals


def parse_solana_trades(tx: dict, wallet: str) -> List[LeaderTrade]:
    """Trades in one jsonParsed getTransaction result."""
    meta = tx.get('meta') or {}
    if meta.get('err') is not None:
        return []
    decimals: Dict[str, int] = {}
    before = _solana_balances(meta.get('preTokenBalances'), wallet, decimals)
    after = _solana_balances(meta.get('postTokenBalances'), wallet, decimals)
    deltas = {m: after.get(m, 0.0) - before.get(m, 0.0) for m in {*before, *after}}

    sol_flow = deltas.pop(WSOL_MINT, 0.0)
    transaction = tx.get('transaction') or {}
    keys = (transaction.get('message') or {}).get('accountKeys') or []
    pre, post = meta.get('preBalances') or [], meta.get('postBalances') or []
    for i, key in enumerate(keys):
        address = key.get('pubkey') if isinstance(key, dict) else key
        if address == wallet and i < len(pre) and i < len(post):
            fee = int(meta.get('fee') or 0) if i == 0 else 0
            sol_flow += (int(post[i]) - int(pre[i]) + fee) / 1e9
            break

    usd_flow = sum(deltas.pop(m, 0.0) for m in SOLANA_USD_MINTS)
    deltas = {m: d for m, d in deltas.items()
              if m not in LIQUID_STAKING_MINTS and abs(d) > 1e-9}
    signatures = transaction.get('signatures') or ['']
    return _classify(
        'solana', wallet, signatures[0], tx.get('blockTime'), deltas, decimals,
        sol_flow if abs(sol_flow) >= MIN_SOL_FLOW else 0.0,
        usd_flow if abs(usd_flow) >= MIN_USD_FLOW else 0.0,
        before,
    )


def is_plain_evm_transfer(tx: dict) -> bool:
    data = tx.get('input') or '0x'
    return len(data) < 10 or data[:10].lower() in _ERC20_TRANSFER_SELECTORS


def parse_evm_trades(chain: str, wallet: str, tx: dict,
                     token_transfers: Iterable[dict],
                     internal_txs: Iterable[dict] = ()) -> List[LeaderTrade]:
    """Trades in one Etherscan transaction.

    ``token_transfers`` are the tokentx rows and ``internal_txs`` the
    txlistinternal rows of the same hash; the internal rows carry the native
    coin a router pays out on a sell.
    """
    me = wallet.lower()
    if str(tx.get('from', '')).lower() != me or str(tx.get('isError', '0')) == '1':
        return []
    if is_plain_evm_transfer(tx):
        return []

    deltas: Dict[str, float] = {}
    decimals: Dict[str, int] = {}
    for row in token_transfers:
        try:
            token = row['contractAddress'].lower()
            places = int(row.get('tokenDecimal') or 0)
            amount = int(row['value']) / 10 ** places
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
        decimals[token] = places
        if str(row.get('to', '')).lower() == me:
            deltas[token] = deltas.get(token, 0.0) + amount
        if str(row.get('from', '')).lower() == me:
            deltas[token] = deltas.get(token, 0.0) - amount

    native = -int(tx.get('value') or 0) / 1e18
    for row in internal_txs:
        if str(row.get('to', '')).lower() == me and str(row.get('isError', '0')) != '1':
            native += int(row.get('value') or 0) / 1e18
    native += deltas.pop(WRAPPED_NATIVE.get(chain, '').lower(), 0.0)
    usd_flow = sum(deltas.pop(t, 0.0) for t in EVM_USD_TOKENS.get(chain, ()))
    deltas = {t: d for t, d in deltas.items() if abs(d) > 1e-12}
    timestamp = float(tx['timeStamp']) if tx.get('timeStamp') else None
    return _classify(
        chain, wallet, str(tx.get('hash', '')), timestamp, deltas, decimals,
        native if abs(native) > 1e-9 else 0.0,
        usd_flow if abs(usd_flow) >= MIN_USD_FLOW else 0.0,
        None,
    )
