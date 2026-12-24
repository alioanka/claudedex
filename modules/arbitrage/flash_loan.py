"""Broadcasts one atomic round trip through the FlashLoanArbitrage contract.

The contract repays the loan and enforces minProfit in the same transaction, so
a trade that has gone stale reverts. What can be lost is gas, never the loan.
"""
from dataclasses import dataclass
from typing import Optional

from eth_abi import decode, encode
from eth_account import Account
from eth_utils import function_signature_to_4byte_selector, keccak, to_checksum_address

from core.evm_compat import hex0x, raw_tx
from modules.arbitrage.chain_config import ChainConfig
from modules.arbitrage.evm_rpc import CallReverted, EvmRpc
from modules.arbitrage.v2_quotes import Route

EXECUTE = function_signature_to_4byte_selector(
    'executeArbitrageWithMinProfit(address,uint256,address,address,address,uint256)')
EXECUTED_TOPIC = '0x' + keccak(
    text='ArbitrageExecuted(address,uint256,uint256,address,address)').hex()
GAS_MARGIN = 1.2          # profit must exceed the gas cost by this factor
GAS_LIMIT_MARGIN = 1.25


class Refused(Exception):
    """The trade was not sent; the message says why."""


@dataclass(frozen=True)
class PreparedTx:
    raw: str
    tx_hash: str
    nonce: int
    min_profit_wei: int
    gas_cost_wei: int     # expected


@dataclass(frozen=True)
class Outcome:
    success: bool
    profit_wei: int       # before gas, held by the contract
    gas_cost_wei: int


class FlashLoanExecutor:
    def __init__(self, rpc: EvmRpc, chain: ChainConfig, private_key: str, receiver: str):
        self.rpc = rpc
        self.chain = chain
        self.account = Account.from_key(private_key)
        self.address = self.account.address
        self.receiver = to_checksum_address(receiver)

    async def balance_wei(self) -> int:
        return int(await self.rpc.call('eth_getBalance', [self.address, 'latest']), 16)

    async def _nonce(self, tag: str) -> int:
        return int(await self.rpc.call('eth_getTransactionCount', [self.address, tag],
                                       priority='execution'), 16)

    async def _fees(self, max_tip_gwei: float) -> tuple:
        block = await self.rpc.call('eth_getBlockByNumber', ['latest', False], priority='execution')
        base = int((block or {}).get('baseFeePerGas') or '0x0', 16)
        if base <= 0:
            raise Refused("base fee unavailable")
        tip = int(await self.rpc.call('eth_maxPriorityFeePerGas', [], priority='execution'), 16)
        return base, min(tip, int(max_tip_gwei * 1e9))

    async def prepare(self, route: Route, max_gas_gwei: float, max_tip_gwei: float) -> PreparedTx:
        """Price, simulate and sign. Raises Refused when it is not worth sending."""
        base, tip = await self._fees(max_tip_gwei)
        price = base + tip
        if price > max_gas_gwei * 1e9:
            raise Refused(f"gas {price / 1e9:.2f} gwei is above max_gas_price {max_gas_gwei:g}")
        nonce = await self._nonce('latest')
        if await self._nonce('pending') != nonce:
            raise Refused("wallet has another transaction in flight")

        l1_fee = int(self.chain.l1_fee_eth * 1e18)

        def cost(gas: int) -> int:
            return gas * price + l1_fee

        def calldata(min_profit: int) -> str:
            tokens = self.chain.tokens
            return '0x' + (EXECUTE + encode(
                ['address', 'uint256', 'address', 'address', 'address', 'uint256'],
                [tokens['WETH'], route.amount, self.chain.routers[route.buy],
                 self.chain.routers[route.sell], tokens[route.token], min_profit])).hex()

        # The estimate runs the whole trade against current state: a revert here
        # means the opportunity is gone, or the receiver is not ours or too old.
        min_profit = int(cost(self.chain.gas_limit) * GAS_MARGIN)
        try:
            gas = int(await self.rpc.call('eth_estimateGas', [{
                'from': self.address, 'to': self.receiver, 'data': calldata(min_profit),
            }], priority='execution'), 16)
        except CallReverted as e:
            raise Refused(f"simulation reverted: {e}") from e
        gas_cost = cost(gas)
        min_profit = max(min_profit, int(gas_cost * GAS_MARGIN))
        expected = route.weth_returned - int(route.amount * (1 + self.chain.flash_fee_pct))
        if expected < min_profit:
            raise Refused("profit does not cover gas")

        gas_limit = int(gas * GAS_LIMIT_MARGIN)
        max_fee = 2 * base + tip
        if await self.balance_wei() < gas_limit * max_fee + l1_fee:
            raise Refused("wallet cannot pay the gas")
        signed = self.account.sign_transaction({
            'type': 2, 'chainId': self.chain.chain_id, 'nonce': nonce, 'to': self.receiver,
            'value': 0, 'data': calldata(min_profit), 'gas': gas_limit,
            'maxFeePerGas': max_fee, 'maxPriorityFeePerGas': tip,
        })
        return PreparedTx(hex0x(raw_tx(signed)), hex0x(signed.hash), nonce, min_profit, gas_cost)

    async def broadcast(self, tx: PreparedTx) -> None:
        if self.chain.private_relay:
            await self.rpc.send_private(self.chain.private_relay, tx.raw)
        else:
            await self.rpc.call('eth_sendRawTransaction', [tx.raw], priority='execution')

    async def outcome(self, tx_hash: str) -> Optional[Outcome]:
        """What the chain says happened; None while there is no receipt."""
        receipt = await self.rpc.call('eth_getTransactionReceipt', [tx_hash], priority='execution')
        if not receipt:
            return None
        gas_cost = (int(receipt['gasUsed'], 16) * int(receipt['effectiveGasPrice'], 16)
                    + int(receipt.get('l1Fee') or '0x0', 16))
        success = int(receipt['status'], 16) == 1
        profit = 0
        for log in receipt.get('logs') or []:
            if (log['address'].lower() == self.receiver.lower()
                    and log['topics'][:1] == [EXECUTED_TOPIC]):
                _, profit, _, _ = decode(['uint256', 'uint256', 'address', 'address'],
                                         bytes.fromhex(log['data'][2:]))
        return Outcome(success, profit if success else 0, gas_cost)

    async def nonce_used(self, nonce: int) -> bool:
        return await self._nonce('latest') > nonce

    async def is_known(self, tx_hash: str) -> bool:
        return bool(await self.rpc.call('eth_getTransactionByHash', [tx_hash]))
