"""Constant-product (Uniswap V2) pool reads and round-trip maths.

Every pool of a chain is read in ONE eth_call through Multicall3, so all prices
belong to the same block and an idle scan costs one request.
"""
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from eth_abi import decode, encode
from eth_utils import function_signature_to_4byte_selector as selector

MULTICALL3 = '0xcA11bde05977b3631167028862bE2a173976CA11'
ZERO_ADDRESS = '0x' + '0' * 40
# Every venue used here charges the V2 standard 0.3% per swap.
FEE_NUM, FEE_DEN = 997, 1000
_FEE = FEE_NUM / FEE_DEN

_AGGREGATE3 = selector('aggregate3((address,bool,bytes)[])')
_FACTORY = selector('factory()')
_GET_PAIR = selector('getPair(address,address)')
_GET_RESERVES = selector('getReserves()')


@dataclass(frozen=True)
class Pool:
    """One venue's pool of token against WETH, in raw units."""
    weth: int
    token: int


@dataclass(frozen=True)
class Route:
    """Borrow WETH, buy the token on one venue, sell it back on another."""
    token: str
    buy: str
    sell: str
    amount: int          # WETH borrowed; 0 when no size is profitable
    tokens_bought: int
    weth_returned: int
    edge_bps: float      # round trip at vanishing size, after LP fees


def amount_out(amount_in: int, reserve_in: int, reserve_out: int) -> int:
    if amount_in <= 0 or reserve_in <= 0 or reserve_out <= 0:
        return 0
    paid = amount_in * FEE_NUM
    return paid * reserve_out // (reserve_in * FEE_DEN + paid)


def quote_route(token: str, buy: str, sell: str, buy_pool: Pool, sell_pool: Pool,
                cap: int, flash_fee: float) -> Route:
    """Best trade between two pools, sized to maximise profit under ``cap``.

    Two chained constant-product swaps are one of the form a*N/(D0 + a*D1); its
    profit peaks where the marginal return equals 1 + flash_fee.
    """
    n = _FEE * _FEE * buy_pool.token * sell_pool.weth
    d0 = float(sell_pool.token) * buy_pool.weth
    d1 = _FEE * sell_pool.token + _FEE * _FEE * buy_pool.token
    if d0 <= 0 or d1 <= 0:
        return Route(token, buy, sell, 0, 0, 0, -10_000.0)
    rate = n / d0
    edge_bps = (rate - 1) * 10_000
    amount = 0
    if rate > 1 + flash_fee:
        amount = min(int(cap), int(d0 * (math.sqrt(rate / (1 + flash_fee)) - 1) / d1))
    if amount <= 0:
        return Route(token, buy, sell, 0, 0, 0, edge_bps)
    tokens_bought = amount_out(amount, buy_pool.weth, buy_pool.token)
    weth_returned = amount_out(tokens_bought, sell_pool.token, sell_pool.weth)
    return Route(token, buy, sell, amount, tokens_bought, weth_returned, edge_bps)


def best_route(token: str, pools: Dict[str, Pool], cap: int, flash_fee: float) -> Optional[Route]:
    """Most profitable ordered venue pair; None with fewer than two venues."""
    routes = [quote_route(token, buy, sell, pools[buy], pools[sell], cap, flash_fee)
              for buy in pools for sell in pools if buy != sell]
    if not routes:
        return None
    return max(routes, key=lambda r: (r.weth_returned - r.amount * (1 + flash_fee), r.edge_bps))


def eth_price_usd(books: Dict[str, Dict[str, Pool]], stables: Dict[str, int],
                  min_weth: int = 10 * 10 ** 18) -> Optional[float]:
    """WETH price in the deepest stablecoin pool; None when no pool is deep enough."""
    best = None
    for symbol, decimals in stables.items():
        for pool in books.get(symbol, {}).values():
            if pool.weth >= min_weth and (best is None or pool.weth > best[0]):
                best = (pool.weth, (pool.token / 10 ** decimals) / (pool.weth / 1e18))
    return best[1] if best else None


def encode_aggregate(calls: Iterable[Tuple[str, bytes]]) -> str:
    data = encode(['(address,bool,bytes)[]'], [[(to, True, payload) for to, payload in calls]])
    return '0x' + (_AGGREGATE3 + data).hex()


def decode_aggregate(result: str) -> List[Optional[bytes]]:
    """Return data per call, None where the call failed or returned nothing."""
    rows, = decode(['(bool,bytes)[]'], bytes.fromhex(result.removeprefix('0x')))
    return [data if ok and data else None for ok, data in rows]


def _address(data: Optional[bytes]) -> Optional[str]:
    if data is None or len(data) < 32:
        return None
    address = '0x' + data[12:32].hex()
    return None if address == ZERO_ADDRESS else address


class PoolBook:
    """Finds and reads the token/WETH pool of every configured venue."""

    def __init__(self, tokens: Dict[str, str], symbols: List[str],
                 routers: Dict[str, str], factories: Dict[str, str]):
        self.tokens = tokens
        self.symbols = symbols
        self.routers = routers
        self.factories = factories
        self.weth = tokens['WETH']
        self.pairs: Dict[Tuple[str, str], str] = {}   # (symbol, venue) -> pair

    async def _aggregate(self, rpc, calls: List[Tuple[str, bytes]]) -> List[Optional[bytes]]:
        result = await rpc.call('eth_call', [
            {'to': MULTICALL3, 'data': encode_aggregate(calls)}, 'latest'])
        rows = decode_aggregate(result)
        if len(rows) != len(calls):
            raise ValueError(f"multicall answered {len(rows)} of {len(calls)} calls")
        return rows

    async def resolve(self, rpc) -> List[str]:
        """Look up pair addresses. Returns the venues dropped because the
        router does not trade on the factory we would be reading prices from."""
        venues = list(self.routers)
        rows = await self._aggregate(rpc, [(self.routers[v], _FACTORY) for v in venues])
        good = [v for v, row in zip(venues, rows)
                if _address(row) == self.factories[v].lower()]
        keys = [(symbol, venue) for symbol in self.symbols for venue in good]
        pairs: Dict[Tuple[str, str], str] = {}
        if keys:
            rows = await self._aggregate(rpc, [
                (self.factories[venue],
                 _GET_PAIR + encode(['address', 'address'], [self.tokens[symbol], self.weth]))
                for symbol, venue in keys])
            pairs = {key: _address(row) for key, row in zip(keys, rows) if _address(row)}
        self.pairs = pairs
        return [v for v in venues if v not in good]

    async def read(self, rpc) -> Dict[str, Dict[str, Pool]]:
        """symbol -> venue -> reserves. A pool that cannot be read is left out."""
        keys = list(self.pairs)
        if not keys:
            return {}
        rows = await self._aggregate(rpc, [(self.pairs[k], _GET_RESERVES) for k in keys])
        books: Dict[str, Dict[str, Pool]] = {}
        for (symbol, venue), row in zip(keys, rows):
            if row is None or len(row) < 64:
                continue
            first, second = decode(['uint256', 'uint256'], row[:64])
            # A pair stores its tokens sorted by address.
            weth_first = int(self.weth, 16) < int(self.tokens[symbol], 16)
            weth, token = (first, second) if weth_first else (second, first)
            if weth > 0 and token > 0:
                books.setdefault(symbol, {})[venue] = Pool(weth, token)
        return books
