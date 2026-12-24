"""
Live EVM swaps through Uniswap-V2-style routers.

The caller decides what to trade; this module only moves the money and reports
exactly what moved. Every figure in an ExecutionResult is decoded from the
mined receipt, in human units (tokens and native currency), never from a quote.
"""

import asyncio
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

from eth_account import Account
from hexbytes import HexBytes
from web3 import Web3
from web3.exceptions import TransactionNotFound

from core.dry_run import should_skip_live
from core.evm_compat import hex0x, raw_tx, refused_by_node

logger = logging.getLogger(__name__)

# A buy quote this many times above the market price's token amount is refused.
MAX_QUOTE_SURPLUS = 1.25


def _get_private_key_from_secrets(config: dict) -> str:
    """
    Get private key from secrets manager, database, or config.

    Priority:
    1. Config dict (already decrypted and passed in)
    2. Secrets manager (handles Docker secrets, DB, env)
    3. Environment variable with Fernet decryption

    Returns:
        Decrypted private key string
    """
    # Check if already in config
    private_key = config.get('private_key') or config.get('security', {}).get('private_key')
    if private_key:
        return private_key

    # Try secrets manager
    try:
        from security.secrets_manager import secrets
        private_key = secrets.get('PRIVATE_KEY', log_access=False)
        if private_key:
            logger.info("Loaded PRIVATE_KEY from secrets manager")
            return private_key
    except Exception as e:
        logger.debug(f"Secrets manager not available: {e}")

    # Fallback: Environment variable with potential decryption
    encrypted_key = os.getenv('PRIVATE_KEY')
    if not encrypted_key:
        return None

    # Check if encrypted (Fernet tokens start with gAAAAAB)
    if encrypted_key.startswith('gAAAAAB'):
        try:
            from cryptography.fernet import Fernet

            # Get encryption key
            encryption_key = None
            key_file = Path('.encryption_key')
            if key_file.exists():
                encryption_key = key_file.read_text().strip()
            if not encryption_key:
                encryption_key = os.getenv('ENCRYPTION_KEY')

            if encryption_key:
                f = Fernet(encryption_key.encode() if isinstance(encryption_key, str) else encryption_key)
                private_key = f.decrypt(encrypted_key.encode()).decode()
                logger.info("Decrypted PRIVATE_KEY from environment")
                return private_key
        except Exception as e:
            logger.error(f"Failed to decrypt PRIVATE_KEY: {e}")
            return None

    # Not encrypted, return as-is
    return encrypted_key


class BaseExecutor(ABC):
    """Abstract base for all executors"""
    SUPPORTED_CHAINS = ['ethereum', 'bsc', 'base', 'arbitrum', 'polygon', 'solana']

    def __init__(self, config: Dict, db_manager=None):
        """
        Initialize base executor
        
        Args:
            config: Configuration dictionary
            db_manager: Optional database manager for order persistence
        """
        self.config = config
        self.db_manager = db_manager
        self.stats = {'total_trades': 0, 'successful_trades': 0, 'failed_trades': 0}
    
    @abstractmethod
    async def initialize(self):
        """Initialize executor"""
        pass
    
    @abstractmethod
    async def execute_trade(self, order, quote=None) -> Dict:
        """Execute a trade"""
        pass
    
    @abstractmethod
    async def get_quote(self, *args, **kwargs):
        """Get quote for a trade"""
        pass
    
    @abstractmethod
    def validate_order(self, order) -> bool:
        """Validate order"""
        pass
    
    @abstractmethod
    async def cleanup(self):
        """Cleanup resources"""
        pass
    
    async def get_execution_stats(self) -> Dict:
        """Get execution stats"""
        return self.stats.copy()


def _view(name, inputs, outputs, mutability='view'):
    return {'type': 'function', 'name': name, 'stateMutability': mutability,
            'inputs': [{'name': f'a{i}', 'type': t} for i, t in enumerate(inputs)],
            'outputs': [{'name': '', 'type': t} for t in outputs]}


ROUTER_ABI = [
    _view('WETH', [], ['address']),
    _view('getAmountsOut', ['uint256', 'address[]'], ['uint256[]']),
    # The plain swapExact* variants revert on tokens that tax transfers.
    _view('swapExactETHForTokensSupportingFeeOnTransferTokens',
          ['uint256', 'address[]', 'address', 'uint256'], [], 'payable'),
    _view('swapExactTokensForETHSupportingFeeOnTransferTokens',
          ['uint256', 'uint256', 'address[]', 'address', 'uint256'], [], 'nonpayable'),
]
ERC20_ABI = [
    _view('decimals', [], ['uint8']),
    _view('balanceOf', ['address'], ['uint256']),
    _view('allowance', ['address', 'address'], ['uint256']),
    _view('approve', ['address', 'uint256'], ['bool'], 'nonpayable'),
]
TRANSFER_TOPIC = hex0x(Web3.keccak(text='Transfer(address,address,uint256)'))
WITHDRAWAL_TOPIC = hex0x(Web3.keccak(text='Withdrawal(address,uint256)'))


@dataclass(frozen=True)
class ChainSpec:
    chain_id: int
    wrapped_native: str
    v2_router: str


# `initialize` checks each router's WETH() against `wrapped_native` on-chain
# and refuses to trade on a mismatch.
CHAINS: Dict[str, ChainSpec] = {
    'ethereum': ChainSpec(1, '0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2',
                          '0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D'),
    'bsc': ChainSpec(56, '0xbb4CdB9CBd36B01bD1cBaEBF2De08d9173bc095c',
                     '0x10ED43C718714eb63d5aA57B78B54704E256024E'),
    'polygon': ChainSpec(137, '0x0d500B1d8E8eF31E21C99d1Db9A6444d3ADf1270',
                         '0xa5E0829CaCEd8fFDD4De3c43696c57F7D7A678ff'),
    'arbitrum': ChainSpec(42161, '0x82aF49447D8a07e3bd95BD0d56f35241523fBab1',
                          '0x4752ba5DBc23f44D87826276BF6Fd6b1C372aD24'),
    'base': ChainSpec(8453, '0x4200000000000000000000000000000000000006',
                      '0x4752ba5DBc23f44D87826276BF6Fd6b1C372aD24'),
    'optimism': ChainSpec(10, '0x4200000000000000000000000000000000000006',
                          '0x4A7b5Da61326A6379179b40d00F57E5bbDC962c2'),
    'avalanche': ChainSpec(43114, '0xB31f66AA3C1e785363F0875A1B74E27b85FD66c7',
                           '0x4752ba5DBc23f44D87826276BF6Fd6b1C372aD24'),
    'pulsechain': ChainSpec(369, '0xA1077a294dDE1B09bB078844df40758a5D0f9a27',
                            '0x165C3410fC91EF562C50559f7d2289fEbed552d9'),
}


@dataclass
class TradeOrder:
    token_address: str
    side: str                    # 'buy' or 'sell'
    native_amount: float = 0.0   # buy: native currency to spend
    token_amount: float = 0.0    # sell: tokens; buy: tokens the market price implies
    slippage: float = 0.05
    deadline: int = 300
    gas_price_multiplier: float = 1.2


@dataclass
class ExecutionResult:
    success: bool = False
    error: Optional[str] = None
    tx_hash: Optional[str] = None
    # Broadcast but not mined yet. The money may still move: call settle()
    # with what the broadcast hook got instead of sending again.
    pending: bool = False
    approval_pending: bool = False   # the same for an approval: settle_approval()
    deadline_ts: int = 0
    skipped: bool = False         # DRY_RUN / kill switch / pause: nothing sent
    token_amount: float = 0.0     # received (buy) or sold (sell)
    native_amount: float = 0.0    # spent (buy) or received (sell), before gas
    gas_native: float = 0.0       # swap plus approval, also when it reverted


# (tx_hash, deadline_ts, record). The record is plain JSON and enough to follow
# the transaction, and to replace it, after a restart.
BroadcastHook = Callable[[str, int, Dict], Awaitable[None]]


class ApprovalPending(RuntimeError):
    pass


class TradeExecutor(BaseExecutor):
    """One wallet on one EVM chain.

    A transaction with too low a fee blocks every later nonce, so an unmined one
    is sent again under the SAME nonce with a higher fee, and cancelled once it
    is no longer wanted. All its hashes are kept; whichever is mined counts.
    """

    POLL_S = 2
    RECEIPT_TIMEOUT_S = 180
    # Without a gwei cap (every chain but mainnet) a fee may grow to this
    # multiple of the first one. Exits have their own configurable limit.
    ENTRY_FEE_GROWTH = 2.0
    # A mined block timestamp may trail the wall clock a little.
    DEADLINE_GRACE_S = 120

    def __init__(self, config: Dict, db_manager=None):
        super().__init__(config, db_manager)
        self.chain = (config.get('chain') or 'ethereum').lower()
        if self.chain not in CHAINS:
            raise ValueError(f"no V2 router configured for chain {self.chain!r}")
        self.spec = CHAINS[self.chain]
        self.chain_id = self.spec.chain_id
        self.router_address = Web3.to_checksum_address(self.spec.v2_router)
        self.weth = Web3.to_checksum_address(self.spec.wrapped_native)

        self.dry_run = config.get('DRY_RUN', True)
        self.max_gas_price = float(config.get('max_gas_price') or 50)  # gwei, buys on mainnet
        self.max_exit_gas_price = float(config.get('max_exit_gas_price') or 300)
        self.max_exit_fee_growth = max(1.125, float(config.get('max_exit_fee_growth') or 5))
        self.replace_after_s = max(5.0, float(config.get('tx_replace_after_seconds') or 45))
        self.rpc_urls: List[str] = [u for u in config.get('rpc_urls') or [] if u]

        private_key = _get_private_key_from_secrets(config)
        if not private_key:
            raise ValueError("PRIVATE_KEY not found in configuration or secrets manager")
        self.account = Account.from_key(private_key)
        self.wallet_address = self.account.address
        expected = config.get('wallet_address')
        if expected and expected.lower() != self.wallet_address.lower():
            raise ValueError("configured wallet_address does not belong to PRIVATE_KEY")

        self.w3: Optional[Web3] = None
        self._decimals: Dict[str, int] = {}
        # One transaction at a time: the pending nonce is read under this lock.
        self._send_lock = asyncio.Lock()

    # ---- connection -----------------------------------------------------

    async def initialize(self):
        """Connect to the first RPC that is on the right chain. URLs are never
        logged: they embed API keys."""
        errors = []
        for index, url in enumerate(self.rpc_urls):
            w3 = Web3(Web3.HTTPProvider(url, request_kwargs={'timeout': 15}))
            try:
                chain_id = await asyncio.to_thread(lambda: w3.eth.chain_id)
                if chain_id != self.chain_id:
                    raise ValueError(f"RPC serves chain {chain_id}")
                router = w3.eth.contract(address=self.router_address, abi=ROUTER_ABI)
                weth = await asyncio.to_thread(router.functions.WETH().call)
                if weth.lower() != self.weth.lower():
                    raise ValueError("router uses another wrapped native token")
            except Exception as e:
                errors.append(f"#{index + 1} {type(e).__name__}")
                continue
            self.w3, self.router = w3, router
            logger.info("%s executor connected (RPC #%d)", self.chain, index + 1)
            return
        self.w3 = None
        raise ConnectionError(f"no usable {self.chain} RPC ({', '.join(errors) or 'none set'})")

    async def _ready(self) -> None:
        if self.w3 is None:
            await self.initialize()

    async def cleanup(self):
        self.w3 = None

    # ---- reads ----------------------------------------------------------

    def _token(self, address: str):
        return self.w3.eth.contract(address=Web3.to_checksum_address(address), abi=ERC20_ABI)

    async def _scale(self, address: str) -> int:
        """10**decimals. Raises when unknown: guessing 18 mis-sizes orders."""
        key = address.lower()
        if key not in self._decimals:
            self._decimals[key] = int(await asyncio.to_thread(
                self._token(address).functions.decimals().call))
        return 10 ** self._decimals[key]

    async def native_balance(self) -> float:
        await self._ready()
        return await asyncio.to_thread(self.w3.eth.get_balance, self.wallet_address) / 1e18

    async def token_balance(self, address: str) -> float:
        await self._ready()
        raw = await asyncio.to_thread(
            self._token(address).functions.balanceOf(self.wallet_address).call)
        return raw / await self._scale(address)

    async def _quote(self, amount_in: int, path: List[str]) -> int:
        amounts = await asyncio.to_thread(
            self.router.functions.getAmountsOut(amount_in, path).call)
        return int(amounts[-1])

    async def get_quote(self, order: TradeOrder) -> float:
        """Output of the order at the current pool price, in human units."""
        await self._ready()
        token = Web3.to_checksum_address(order.token_address)
        scale = await self._scale(token)
        if order.side == 'buy':
            return await self._quote(int(order.native_amount * 1e18), [self.weth, token]) / scale
        return await self._quote(int(order.token_amount * scale), [token, self.weth]) / 1e18

    # ---- execution ------------------------------------------------------

    def _gated(self, side: str) -> bool:
        # A module pause stops new buys. It must not strand an open position
        # without its stop-loss; the kill switch and DRY_RUN stop sells too.
        return should_skip_live(self.dry_run, module='dex' if side == 'buy' else '',
                                account=self.wallet_address)

    def validate_order(self, order: TradeOrder) -> bool:
        amount = order.native_amount if order.side == 'buy' else order.token_amount
        return (order.side in ('buy', 'sell') and Web3.is_address(order.token_address)
                and amount > 0 and 0 < order.slippage < 1)

    async def execute(self, order: TradeOrder,
                      on_broadcast: Optional[BroadcastHook] = None) -> ExecutionResult:
        """Send one swap and wait for it. `on_broadcast` is awaited before each
        transaction leaves, so that a crash cannot lose it: approvals (record
        kind 'approval'), the swap, and every replacement.
        """
        if self._gated(order.side):
            return ExecutionResult(skipped=True, error='live execution is switched off')
        if not self.validate_order(order):
            return ExecutionResult(error='invalid order')
        try:
            await self._ready()
            if order.side == 'buy':
                return await self._buy(order, on_broadcast)
            return await self._sell(order, on_broadcast)
        except (OSError, asyncio.TimeoutError) as e:
            self.w3 = None  # pick another RPC next time
            return ExecutionResult(error=f"RPC unavailable: {type(e).__name__}")
        except Exception as e:
            logger.warning("%s %s not sent: %s", self.chain, order.side, e)
            return ExecutionResult(error=f"{type(e).__name__}: {e}"[:300])

    async def execute_trade(self, order: TradeOrder, quote=None) -> ExecutionResult:
        return await self.execute(order)

    async def _buy(self, order: TradeOrder, hook) -> ExecutionResult:
        gas_price = await self._gas_price(order)
        if self.chain == 'ethereum' and gas_price > self.max_gas_price * 1e9:
            return ExecutionResult(error=f"gas {gas_price / 1e9:.1f} gwei above limit")
        token = Web3.to_checksum_address(order.token_address)
        path = [self.weth, token]
        amount_in = int(order.native_amount * 1e18)
        scale = await self._scale(token)
        quoted = await self._quote(amount_in, path)
        if order.token_amount and quoted < order.token_amount * (1 - order.slippage) * scale:
            return ExecutionResult(error='router quote is worse than the market price')
        # Far more tokens than the USD size buys: the native price behind
        # amount_in is wrong, and the order would spend too much.
        if order.token_amount and quoted > order.token_amount * MAX_QUOTE_SURPLUS * scale:
            return ExecutionResult(error='router quote is implausibly better than the market price')
        deadline = int(time.time()) + order.deadline
        call = self.router.functions.swapExactETHForTokensSupportingFeeOnTransferTokens(
            int(quoted * (1 - order.slippage)), path, self.wallet_address, deadline)
        return await self._send_swap(call, order, amount_in, gas_price, deadline, hook)

    async def _sell(self, order: TradeOrder, hook) -> ExecutionResult:
        gas_price = await self._gas_price(order)
        token = Web3.to_checksum_address(order.token_address)
        held = await asyncio.to_thread(
            self._token(token).functions.balanceOf(self.wallet_address).call)
        if held <= 0:
            return ExecutionResult(error='wallet holds none of this token')
        amount = int(order.token_amount * await self._scale(token))
        # Taxed or rebasing tokens can leave less than was booked, and float
        # rounding a few wei more: sell what is really there.
        if amount > held or held - amount < held // 1000:
            amount = held
        path = [token, self.weth]
        approval_gas = 0.0
        try:
            approval_gas = await self._approve(order, token, amount, gas_price, hook)
            if approval_gas:   # that took a while
                gas_price = await self._gas_price(order)
            quoted = await self._quote(amount, path)
            deadline = int(time.time()) + order.deadline
            call = self.router.functions.swapExactTokensForETHSupportingFeeOnTransferTokens(
                amount, int(quoted * (1 - order.slippage)), path, self.wallet_address, deadline)
            result = await self._send_swap(call, order, 0, gas_price, deadline, hook)
        except ApprovalPending as e:
            return ExecutionResult(error=str(e), approval_pending=True)
        except Exception as e:
            if not approval_gas:
                raise
            logger.warning("%s sell not sent after its approval: %s", self.chain, e)
            result = ExecutionResult(error=f"{type(e).__name__}: {e}"[:300])
        result.gas_native += approval_gas
        return result

    async def _gas_price(self, order: TradeOrder) -> int:
        return int(await asyncio.to_thread(lambda: self.w3.eth.gas_price)
                   * order.gas_price_multiplier)

    async def _approve(self, order: TradeOrder, token: str, amount: int, gas_price: int,
                       hook) -> float:
        """Allow the router to take exactly `amount`. Returns the gas spent."""
        contract = self._token(token)
        allowance = await asyncio.to_thread(
            contract.functions.allowance(self.wallet_address, self.router_address).call)
        if allowance >= amount:
            return 0.0
        spent = 0.0
        # USDT-style tokens only accept a change from zero.
        for value in ([0, amount] if allowance else [amount]):
            record = await self._broadcast(
                contract.functions.approve(self.router_address, value), order, 0, gas_price,
                int(time.time()) + order.deadline, hook, kind='approval')
            mined = await self._wait(record, hook)
            if mined is None:
                raise ApprovalPending("approval not mined yet")
            tx_hash, receipt = mined
            spent += self._gas_cost(receipt) if receipt else 0.0
            if not receipt or tx_hash in record['cancels'] or receipt['status'] != 1:
                raise RuntimeError("approval failed")
        return spent

    async def _build(self, call, value: int, gas_price: int) -> Dict:
        """Estimating gas doubles as a simulation: a swap that would revert
        raises here and costs nothing."""
        base = {'from': self.wallet_address, 'value': value}
        gas = await asyncio.to_thread(call.estimate_gas, base)
        nonce = await asyncio.to_thread(
            self.w3.eth.get_transaction_count, self.wallet_address, 'pending')
        return await asyncio.to_thread(call.build_transaction, {
            **base, 'gas': int(gas * 1.25), 'gasPrice': gas_price,
            'nonce': nonce, 'chainId': self.chain_id})

    async def _broadcast(self, call, order: TradeOrder, value: int, gas_price: int,
                         deadline: int, hook, kind: str = 'swap') -> Dict:
        """Send a new transaction. Returns its record, see BroadcastHook."""
        async with self._send_lock:
            built = await self._build(call, value, gas_price)
            record = {
                'kind': kind, 'side': order.side, 'value': value, 'deadline': deadline,
                'first_gas_price': gas_price, 'multiplier': order.gas_price_multiplier,
                'tx': {k: built[k] for k in ('to', 'data', 'value', 'gas', 'gasPrice',
                                             'nonce', 'chainId')},
                'sent_at': time.time(), 'hashes': [], 'cancels': []}
            tx_hash = await self._sign_and_send(record['tx'], order.side, hook, deadline, record)
        logger.info("%s %s %s sent: %s", self.chain, order.side, kind, tx_hash)
        return record

    async def _sign_and_send(self, tx: Dict, side: str, hook, deadline: int,
                             record: Optional[Dict] = None) -> str:
        signed = self.account.sign_transaction(tx)
        tx_hash = hex0x(signed.hash)
        if self._gated(side):
            raise RuntimeError("live execution was switched off")
        if record is not None:
            known = record['cancels' if tx['to'] == self.wallet_address else 'hashes']
            if tx_hash not in known:
                known.append(tx_hash)
        if hook is not None:
            await hook(tx_hash, deadline, record)
        try:
            await asyncio.to_thread(self.w3.eth.send_raw_transaction, raw_tx(signed))
        except Exception as e:
            if refused_by_node(e):
                raise
            # Timeout, garbled answer, "already known": the node may have it.
            logger.warning("broadcast answer lost for %s (%s), waiting for it",
                           tx_hash, type(e).__name__)
        return tx_hash

    async def _send_swap(self, call, order: TradeOrder, value: int, gas_price: int,
                         deadline: int, hook) -> ExecutionResult:
        record = await self._broadcast(call, order, value, gas_price, deadline, hook)
        mined = await self._wait(record, hook)
        if mined is None:
            return ExecutionResult(pending=True, tx_hash=record['hashes'][-1],
                                   deadline_ts=deadline, error='not mined yet')
        return await self._finish(order, record, mined)

    async def _finish(self, order: TradeOrder, record: Dict, mined: Tuple) -> ExecutionResult:
        tx_hash, receipt = mined
        if receipt is None:
            return ExecutionResult(tx_hash=tx_hash, error='its nonce went to another transaction')
        if tx_hash in record['cancels']:
            return ExecutionResult(tx_hash=tx_hash, gas_native=self._gas_cost(receipt),
                                   error='cancelled: it was not mined in time')
        return await self._decode(order, tx_hash, receipt, record['value'])

    async def _receipt(self, tx_hash: str):
        try:
            return await asyncio.to_thread(self.w3.eth.get_transaction_receipt, tx_hash)
        except TransactionNotFound:
            return None

    async def _wait(self, record: Dict, hook) -> Optional[Tuple]:
        end = time.monotonic() + self.RECEIPT_TIMEOUT_S
        while time.monotonic() < end:
            try:
                await self._ready()
                mined = await self._outcome(record, hook)
                if mined is not None:
                    return mined
            except Exception as e:  # the transaction is out; keep looking
                logger.debug("receipt poll failed: %s", type(e).__name__)
            await asyncio.sleep(self.POLL_S)
        return None

    async def _outcome(self, record: Dict, hook) -> Optional[Tuple]:
        """(hash, receipt) of whichever version was mined; a receipt of None
        means that the nonce went to a foreign transaction, so ours can never
        land. None while undecided, after replacing it when that is due."""
        for tx_hash in reversed(record['hashes'] + record['cancels']):
            receipt = await self._receipt(tx_hash)
            if receipt is not None:
                return tx_hash, receipt
        now, nonce = time.time(), record['tx']['nonce']
        if now - record['sent_at'] < self.replace_after_s:
            return None
        used = await asyncio.to_thread(
            self.w3.eth.get_transaction_count, self.wallet_address, 'latest')
        if used > nonce:
            # Mostly a node that is slow with its receipts. Writing off a buy
            # that did land would lose the tokens, so it gets longer.
            since = record.setdefault('nonce_used_at', now)
            if record['side'] == 'buy':
                since = max(since, record['deadline'])
            return (record['hashes'][-1], None) if now > since + self.DEADLINE_GRACE_S else None
        if self._gated('sell'):
            return None
        if used < nonce:
            logger.warning("%s %s waits behind nonce %d of the same wallet", self.chain,
                           record['hashes'][-1], used)
            record['sent_at'] = now
            return None
        await self._replace(record, hook, now)
        return None

    def _fee_ceiling(self, record: Dict) -> int:
        first, buy = record['first_gas_price'], record['side'] == 'buy'
        if self.chain == 'ethereum':
            gwei = self.max_gas_price if buy else self.max_exit_gas_price
            return max(first, int(gwei * 1e9))
        return int(first * (self.ENTRY_FEE_GROWTH if buy else self.max_exit_fee_growth))

    async def _replace(self, record: Dict, hook, now: float) -> None:
        """Same nonce, higher fee. Nodes want at least 12.5% more. A swap past
        its deadline, or a buy that is paused or at its fee ceiling, is replaced
        by an empty transfer to ourselves: the nonce has to be freed."""
        old, side = record['tx'], record['side']
        least = old['gasPrice'] * 9 // 8 + 1
        market = int(await asyncio.to_thread(lambda: self.w3.eth.gas_price)
                     * record['multiplier'])
        ceiling = self._fee_ceiling(record)
        cancelling = old['to'] == self.wallet_address
        if cancelling and old['gasPrice'] >= market:
            tx = old   # good enough; the node may have dropped it
        elif cancelling:
            tx = {**old, 'gasPrice': max(least, market)}
        elif now >= record['deadline'] or (
                side == 'buy' and (least > ceiling or self._gated('buy'))):
            tx = {'to': self.wallet_address, 'data': '0x', 'value': 0, 'nonce': old['nonce'],
                  'chainId': self.chain_id, 'gasPrice': max(least, market)}
            tx['gas'] = int(1.25 * await asyncio.to_thread(self.w3.eth.estimate_gas, {
                'from': self.wallet_address, 'to': self.wallet_address, 'value': 0}))
        elif least > ceiling:
            logger.critical("%s sale %s is stuck at the exit fee ceiling", self.chain,
                            record['hashes'][-1])
            record['sent_at'] = now
            return
        else:
            tx = {**old, 'gasPrice': min(max(least, market), ceiling)}
        record.update(tx=tx, sent_at=now)
        cancelling = tx['to'] == self.wallet_address
        try:
            tx_hash = await self._sign_and_send(
                tx, 'sell' if cancelling else side, hook, record['deadline'], record)
            logger.warning("%s: %s unmined, %s at %.3f gwei as %s", self.chain,
                           record['hashes'][0], 'cancelling' if cancelling else 'sent again',
                           tx['gasPrice'] / 1e9, tx_hash)
        except Exception as e:
            if 'underpriced' not in str(e).lower():
                record['tx'] = old   # not out: do not climb further on nothing
            logger.warning("%s: replacing %s failed: %s", self.chain, record['hashes'][0], e)

    async def settle_approval(self, record: Dict, hook=None) -> Optional[float]:
        """Gas spent once an earlier approval is decided, None until then."""
        await self._ready()
        mined = await self._outcome(record, hook)
        if mined is None:
            return None
        return self._gas_cost(mined[1]) if mined[1] else 0.0

    async def settle(self, side: str, token_address: str, tx_hash: str, deadline_ts: int,
                     record: Optional[Dict] = None, hook=None) -> ExecutionResult:
        """Outcome of an earlier broadcast. Still `pending` while undecided.
        Without a `record` (sent by an older version) it can only be watched."""
        try:
            await self._ready()
            if record:
                mined = await self._outcome(record, hook)
                if mined is None:
                    return ExecutionResult(pending=True, tx_hash=tx_hash, deadline_ts=deadline_ts,
                                           error='not mined yet')
                order = TradeOrder(token_address=token_address, side=side)
                return await self._finish(order, record, mined)
            receipt = await self._receipt(tx_hash)
            if receipt is not None:
                tx = await asyncio.to_thread(self.w3.eth.get_transaction, tx_hash)
                order = TradeOrder(token_address=token_address, side=side)
                return await self._decode(order, tx_hash, receipt, int(tx['value']))
        except Exception as e:
            self.w3 = None
            return ExecutionResult(pending=True, tx_hash=tx_hash, deadline_ts=deadline_ts,
                                   error=f"cannot check yet: {type(e).__name__}")
        if time.time() > deadline_ts + self.DEADLINE_GRACE_S:
            # Mined now, the router would reject it as expired.
            return ExecutionResult(tx_hash=tx_hash, error='transaction expired unmined')
        return ExecutionResult(pending=True, tx_hash=tx_hash, deadline_ts=deadline_ts,
                               error='not mined yet')

    @staticmethod
    def _gas_cost(receipt) -> float:
        # OP-stack chains bill the data fee separately, some RPCs as hex text.
        l1_fee = receipt.get('l1Fee') or 0
        l1_fee = int(l1_fee, 16) if isinstance(l1_fee, str) else int(l1_fee)
        return (int(receipt['gasUsed']) * int(receipt.get('effectiveGasPrice') or 0)
                + l1_fee) / 1e18

    async def _decode(self, order: TradeOrder, tx_hash: str, receipt,
                      value: int) -> ExecutionResult:
        gas = self._gas_cost(receipt)
        if receipt['status'] != 1:
            return ExecutionResult(tx_hash=tx_hash, gas_native=gas, error='transaction reverted')
        token, wallet = order.token_address.lower(), self.wallet_address.lower()
        moved = received_native = 0
        for log in receipt['logs']:
            topics = [hex0x(t) for t in log['topics']]
            address = log['address'].lower()
            amount = int.from_bytes(bytes(HexBytes(log['data'] or b'')), 'big')
            if topics and topics[0] == TRANSFER_TOPIC and address == token and len(topics) == 3:
                if '0x' + topics[2][-40:] == wallet:
                    moved += amount
                if '0x' + topics[1][-40:] == wallet:
                    moved -= amount
            elif address == self.weth.lower() and topics and (
                    topics[0] == WITHDRAWAL_TOPIC or (topics[0] == TRANSFER_TOPIC and len(topics) == 3
                                                      and int(topics[2], 16) == 0)):
                # Unwrapping: a Withdrawal, on Arbitrum only a burn. Tax tokens sell
                # their own fees through the router before our swap, so the last
                # one is ours and the earlier ones must not be added.
                received_native = amount
        tokens = abs(moved) / await self._scale(order.token_address)
        native = (value if order.side == 'buy' else received_native) / 1e18
        result = ExecutionResult(success=True, tx_hash=tx_hash, token_amount=tokens,
                                 native_amount=native, gas_native=gas)
        if tokens <= 0 or native <= 0:
            # Mined but unreadable: the caller must not book zeros as a fill.
            result.success, result.error = False, 'mined, but no fill found in the receipt'
        return result
