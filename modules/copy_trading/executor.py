"""Buys and sells mirrored tokens, live or simulated.

Every order returns a Fill. A live fill is reported only after the transaction
is confirmed and is measured from it, never from the quote. A transaction whose
outcome is unknown comes back as ``pending`` with its hash, so the caller can
settle it later instead of sending a second one.
"""
import asyncio
import base64
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

import aiohttp

from config.jupiter_rate_limiter import SharedJupiterRateLimiter
from config.rpc_provider import RPCProvider
from core.dry_run import is_global_kill_switch, should_skip_live
from core.evm_compat import hex0x, raw_tx, refused_by_node
from modules.copy_trading.chains import EVM_DEX_ROUTING, WSOL_MINT, native_decimals
from modules.copy_trading.leader_tx import parse_solana_trades
from modules.copy_trading.pricing import PriceFetcher
from modules.copy_trading.solana_rpc import RpcError, SolanaRpc

logger = logging.getLogger("CopyTradeExecutor")

JUPITER_QUOTE_API = "https://lite-api.jup.ag/swap/v1/quote"
JUPITER_SWAP_API = "https://lite-api.jup.ag/swap/v1/swap"

# A buy that moves the pool this much is paying the exit cost up front.
MAX_BUY_IMPACT_PCT = 5.0
# Haircut on a simulated fill when only a mid price was available.
SIM_COST_PCT = 2.0
MAX_PRIORITY_FEE_LAMPORTS = 1_000_000
SOLANA_CONFIRM_S = 75          # a blockhash is dead after ~60-90 s
EVM_CONFIRM_S = 120
EVM_SWAP_GAS = 200_000         # typical V2 swap, for simulated gas only
FALLBACK_GAS_PRICE_WEI = {'ethereum': 5 * 10**9, 'bsc': 10**9, 'polygon': 50 * 10**9, 'base': 10**7}

ROUTER_ABI = json.loads("""[
 {"name":"swapExactETHForTokensSupportingFeeOnTransferTokens","type":"function","stateMutability":"payable","outputs":[],
  "inputs":[{"name":"amountOutMin","type":"uint256"},{"name":"path","type":"address[]"},{"name":"to","type":"address"},{"name":"deadline","type":"uint256"}]},
 {"name":"swapExactTokensForETHSupportingFeeOnTransferTokens","type":"function","stateMutability":"nonpayable","outputs":[],
  "inputs":[{"name":"amountIn","type":"uint256"},{"name":"amountOutMin","type":"uint256"},{"name":"path","type":"address[]"},{"name":"to","type":"address"},{"name":"deadline","type":"uint256"}]},
 {"name":"getAmountsOut","type":"function","stateMutability":"view","outputs":[{"name":"","type":"uint256[]"}],
  "inputs":[{"name":"amountIn","type":"uint256"},{"name":"path","type":"address[]"}]}]""")
ERC20_ABI = json.loads("""[
 {"name":"approve","type":"function","stateMutability":"nonpayable","outputs":[],
  "inputs":[{"name":"s","type":"address"},{"name":"a","type":"uint256"}]},
 {"name":"allowance","type":"function","stateMutability":"view","outputs":[{"name":"","type":"uint256"}],
  "inputs":[{"name":"o","type":"address"},{"name":"s","type":"address"}]},
 {"name":"balanceOf","type":"function","stateMutability":"view","outputs":[{"name":"","type":"uint256"}],
  "inputs":[{"name":"o","type":"address"}]},
 {"name":"decimals","type":"function","stateMutability":"view","outputs":[{"name":"","type":"uint8"}],"inputs":[]}]""")
SendHook = Callable[[str], Awaitable[None]]
TRANSFER_TOPIC = 'ddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef'
WITHDRAWAL_TOPIC = '7fcf532c15f0a6db0bd6d0e038bea71d30d808c7d98cb3bf7268a95bf5081b65'


@dataclass
class Fill:
    """Outcome of one order. ``value_usd`` includes every cost: for a buy it is
    what left the wallet, for a sell what came back."""
    success: bool
    simulated: bool
    tx_hash: Optional[str] = None
    tokens: float = 0.0
    native: float = 0.0
    fee_native: float = 0.0
    native_price: float = 0.0
    error: Optional[str] = None
    pending: bool = False
    no_market: bool = False
    source: str = ''

    @property
    def value_usd(self) -> float:
        return self.native * self.native_price

    @property
    def token_price(self) -> float:
        return self.value_usd / self.tokens if self.tokens > 0 else 0.0


def solana_slippage_ladder(start_bps: int, urgency: int) -> int:
    """Slippage for the n-th attempt at an exit: doubling, capped at 50%."""
    return min(5000, int(start_bps) * 2 ** max(0, urgency))


def evm_slippage_ladder(start_pct: float, urgency: int) -> float:
    return min(49.0, float(start_pct) + 10.0 * max(0, urgency))


def load_solana_keypair(secret: str):
    """Keypair from a JSON array, base58 or hex secret (64 or 32 bytes)."""
    import base58
    from solders.keypair import Keypair
    raw = None
    for decode in (lambda s: bytes(json.loads(s)), base58.b58decode, bytes.fromhex):
        try:
            raw = decode(secret)
        except Exception:
            continue
        if len(raw) in (32, 64):
            return Keypair.from_bytes(raw) if len(raw) == 64 else Keypair.from_seed(raw)
    raise ValueError('unrecognised Solana private key format')


def _mask(address: Optional[str]) -> str:
    return f"{address[:6]}...{address[-4:]}" if address and len(address) >= 10 else 'none'


class CopyTradeExecutor:
    def __init__(self, dry_run: bool = True, db_pool=None):
        self.dry_run = dry_run
        self.db_pool = db_pool
        self.price_fetcher = PriceFetcher()
        self.rpc = SolanaRpc()
        self.risk_manager = None
        self.session: Optional[aiohttp.ClientSession] = None
        self.solana_wallet: Optional[str] = None
        self.evm_wallet: Optional[str] = None
        self.stored_evm_wallet: Optional[str] = None
        self.wallet_address_secret_mismatch = False
        self._solana_keypair = None
        self._evm_private_key: Optional[str] = None
        self._jupiter = SharedJupiterRateLimiter('copy_trading')
        self._decimals: Dict[Tuple[str, str], int] = {}
        # One wallet, one nonce sequence, one balance: live orders are serial.
        self._live_lock = asyncio.Lock()
        self._risk_chain = 'solana'

    # ---- set-up ---------------------------------------------------------

    def set_risk_manager(self, risk_manager) -> None:
        self.risk_manager = risk_manager
        risk_manager.set_balance_provider(self.wallet_balance_usd)

    async def initialize(self) -> None:
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20))
        try:
            from config.pool_engine import PoolEngine
            pool = await PoolEngine.get_instance()
            if not pool.initialized:
                await pool.initialize(self.db_pool)
            RPCProvider.set_pool_engine(pool)
        except Exception as e:
            logger.warning("PoolEngine unavailable, RPC endpoints come from .env: %s", e)

        solana_key = await self._secret('SOLANA_MODULE_PRIVATE_KEY')
        stored_solana = await self._secret('SOLANA_MODULE_WALLET')
        if solana_key:
            try:
                self._solana_keypair = load_solana_keypair(solana_key)
            except Exception as e:
                logger.error("SOLANA_MODULE_PRIVATE_KEY is unusable: %s", type(e).__name__)
        self.solana_wallet = (str(self._solana_keypair.pubkey()) if self._solana_keypair
                              else stored_solana)
        if self._solana_keypair and stored_solana and stored_solana != self.solana_wallet:
            logger.warning("SOLANA_MODULE_WALLET (%s) does not belong to the private key; using %s",
                           _mask(stored_solana), _mask(self.solana_wallet))

        # The address is always derived from the key: a stale WALLET_ADDRESS
        # secret would otherwise tell the owner to fund a wallet we cannot use.
        self._evm_private_key = await self._secret('PRIVATE_KEY')
        self.stored_evm_wallet = await self._secret('WALLET_ADDRESS')
        if self._evm_private_key:
            try:
                from eth_account import Account
                self.evm_wallet = Account.from_key(self._evm_private_key).address
            except Exception as e:
                logger.error("PRIVATE_KEY is unusable: %s", type(e).__name__)
                self._evm_private_key = None
        if self.evm_wallet and self.stored_evm_wallet:
            self.wallet_address_secret_mismatch = (
                self.evm_wallet.lower() != self.stored_evm_wallet.lower())
            if self.wallet_address_secret_mismatch:
                logger.critical("WALLET_ADDRESS (%s) does not belong to PRIVATE_KEY; using %s. "
                                "Do not fund the stored address.",
                                _mask(self.stored_evm_wallet), _mask(self.evm_wallet))
        self.evm_wallet = self.evm_wallet or self.stored_evm_wallet
        logger.info("Copy executor ready (%s): solana=%s evm=%s",
                    'DRY RUN' if self.dry_run else 'LIVE',
                    _mask(self.solana_wallet), _mask(self.evm_wallet))

    async def _secret(self, name: str) -> Optional[str]:
        from security.secrets_manager import secrets
        if self.db_pool and (not secrets._initialized or secrets._db_pool is None
                             or secrets._bootstrap_mode):
            secrets.initialize(self.db_pool)
        value = None
        try:
            value = await secrets.get_async(name)
        except Exception as e:
            logger.debug("secret %s lookup failed: %s", name, type(e).__name__)
        value = value or os.getenv(name)
        if value and value.startswith('gAAAAAB'):
            logger.error("%s could not be decrypted (wrong or missing encryption key)", name)
            return None
        return value or None

    async def close(self) -> None:
        if self.session:
            await self.session.close()
            self.session = None
        await self.rpc.close()

    def _wallet(self, chain: str) -> Optional[str]:
        return self.solana_wallet if chain == 'solana' else self.evm_wallet

    def is_simulated(self, chain: str) -> bool:
        return should_skip_live(self.dry_run, module='copy_trading', account=self._wallet(chain))

    def _blocked(self, chain: str, is_buy: bool) -> bool:
        """Real sells stop for DRY_RUN and the kill switch, not for a pause."""
        return self.is_simulated(chain) if is_buy else self.dry_run or is_global_kill_switch()

    # ---- orders ---------------------------------------------------------

    async def buy(self, chain: str, token: str, usd: float, decimals: Optional[int],
                  slippage_bps: int, max_price: Optional[float] = None,
                  simulated: Optional[bool] = None, on_send: Optional[SendHook] = None) -> Fill:
        """Spend ``usd`` worth of native coin on ``token``, refusing a quote
        above ``max_price`` USD per token.

        ``simulated`` is what the caller already recorded. A live order that got
        blocked since then is refused, never turned into a paper fill.
        ``on_send`` gets the hash of the swap just before it is broadcast; if it
        fails, the buy is not sent.
        """
        if simulated is None:
            simulated = self.is_simulated(chain)
        native_price = await self.price_fetcher.native_usd(chain)
        if not native_price:
            return Fill(False, simulated, error='native price unknown')
        raw_in = int(usd / native_price * 10 ** native_decimals(chain))
        if raw_in <= 0:
            return Fill(False, simulated, error='size too small')
        if decimals is None:
            try:
                decimals = await self.token_decimals(chain, token)
            except Exception as e:
                return Fill(False, simulated, error=f'token decimals unknown: {_describe(e)}')
        if simulated:
            fill = await self._simulate(chain, token, raw_in, decimals, native_price, True)
            if fill.success and max_price and fill.token_price > max_price:
                return Fill(False, True, error='price ran away from the leader')
            return fill
        min_tokens = 0
        if max_price:
            min_tokens = int(usd / max_price * 10 ** decimals)
        refusal = await self._refuse_live_buy(chain, token, usd)
        if refusal:
            return Fill(False, False, error=refusal)
        async with self._live_lock:
            if chain == 'solana':
                return await self._live_solana(
                    WSOL_MINT, token, raw_in, slippage_bps, native_price, min_tokens, on_send)
            return await self._live_evm(
                chain, token, raw_in, True, slippage_bps / 100.0, native_price, min_tokens, on_send)

    async def sell(self, chain: str, token: str, tokens: float, decimals: Optional[int],
                   slippage_bps: int, simulated: bool,
                   on_send: Optional[SendHook] = None) -> Fill:
        """Sell ``tokens`` back to the native coin. Never gated by risk checks.

        ``simulated`` is the nature of the position, not of the engine: a paper
        position must not sell real coins, nor a real one be closed on paper.
        A failing ``on_send`` does not stop the sale.
        """
        if not simulated and self._blocked(chain, False):
            return Fill(False, False, error='live orders are blocked (dry run or kill switch)')
        # An exit never needs the price to go through; only the books do.
        native_price = await self.price_fetcher.native_usd(chain) or 0.0
        try:
            if decimals is None:
                decimals = await self.token_decimals(chain, token)
            raw_in = int(tokens * 10 ** decimals)
            if simulated:
                if not native_price:
                    return Fill(False, True, error='native price unknown')
                return await self._simulate(chain, token, raw_in, decimals, native_price, False)
            async with self._live_lock:
                held = await self.token_balance(chain, token)
                if held <= 0:
                    return Fill(False, False, error='no on-chain balance')
                # The wallet is shared with other modules and the owner, so only
                # a remainder within rounding of our quantity goes along.
                raw_in = held if held <= raw_in * 1.01 else raw_in
                if chain == 'solana':
                    return await self._live_solana(
                        token, WSOL_MINT, raw_in, slippage_bps, native_price, on_send=on_send)
                return await self._live_evm(
                    chain, token, raw_in, False, slippage_bps / 100.0, native_price,
                    on_send=on_send)
        except Exception as e:
            logger.error("Sell of %s on %s failed: %s", token[:12], chain, _describe(e))
            return Fill(False, simulated, error=_describe(e))

    async def _refuse_live_buy(self, chain: str, token: str, usd: float) -> Optional[str]:
        if not (self._solana_keypair if chain == 'solana' else self._evm_private_key):
            return 'wallet not configured'
        if self.risk_manager is None:
            return 'risk manager unavailable (live buy fail-closed)'
        self._risk_chain = chain
        allowed, reason = await self.risk_manager.validate_trade(token, usd, chain=chain)
        return None if allowed else f'risk gate rejected: {reason}'

    async def wallet_balance_usd(self) -> float:
        """Balance of the wallet about to pay, for the RiskManager's size cap."""
        chain = self._risk_chain
        price = await self.price_fetcher.native_usd(chain)
        if not price:
            return 0.0
        if chain == 'solana':
            result = await self.rpc.call('getBalance', [self.solana_wallet], priority='execution')
            return int(result['value']) / 1e9 * price

        def read(w3):
            return w3.eth.get_balance(w3.to_checksum_address(self.evm_wallet))
        return await self._evm(chain, read) / 1e18 * price

    # ---- simulation -----------------------------------------------------

    async def _simulate(self, chain: str, token: str, raw_in: int, decimals: int,
                        native_price: float, is_buy: bool) -> Fill:
        """Fill at the real quote for the real size; fall back to the mid price
        less a haircut. Without either there is no fill."""
        native_unit = 10 ** native_decimals(chain)
        fee = await self.network_fee(chain)
        source, raw_out, answered = 'quote', None, True
        try:
            if chain == 'solana':
                pair = (WSOL_MINT, token) if is_buy else (token, WSOL_MINT)
                quote = await self._jupiter_quote(*pair, raw_in, 100, urgent=not is_buy)
                raw_out = int(quote['outAmount'])
                if is_buy and float(quote.get('priceImpactPct') or 0) * 100 > MAX_BUY_IMPACT_PCT:
                    return Fill(False, True, error='price impact too high')
            else:
                raw_out = await self._evm_quote(chain, token, raw_in, is_buy)
        except NoRoute as e:
            if is_buy:
                return Fill(False, True, error=str(e), no_market=True)
        except Exception as e:
            logger.debug("quote for %s unavailable: %s", token[:12], _describe(e))
            answered = False

        if raw_out is None:
            prices, complete = await self.price_fetcher.token_markets(chain, [token])
            price = prices.get(token)
            if not price:
                return Fill(False, True, error='no price for token',
                            no_market=answered and complete)
            keep = 1 - SIM_COST_PCT / 100
            source = 'mid_price'
            if is_buy:
                raw_out = int(raw_in / native_unit * native_price * keep / price * 10 ** decimals)
            else:
                raw_out = int(raw_in / 10 ** decimals * price * keep / native_price * native_unit)
        if raw_out <= 0:
            return Fill(False, True, error='quote returned zero', no_market=not is_buy)
        raw_tokens = raw_out if is_buy else raw_in
        native = raw_in / native_unit + fee if is_buy else max(0.0, raw_out / native_unit - fee)
        return Fill(True, True, f"DRY_RUN_{uuid.uuid4().hex[:16]}", raw_tokens / 10 ** decimals,
                    native, fee, native_price, source=source)

    async def network_fee(self, chain: str) -> float:
        """Expected network fee of one swap, in native coin."""
        if chain == 'solana':
            return 0.0002
        try:
            gas_price = await self._evm(chain, lambda w3: w3.eth.gas_price)
        except Exception:
            gas_price = FALLBACK_GAS_PRICE_WEI.get(chain, 10**9)
        return gas_price * EVM_SWAP_GAS / 1e18

    # ---- Solana ---------------------------------------------------------

    async def _jupiter_quote(self, input_mint: str, output_mint: str, amount: int,
                             slippage_bps: int, urgent: bool = False) -> dict:
        await self._jupiter.acquire(urgent=urgent)
        params = {'inputMint': input_mint, 'outputMint': output_mint,
                  'amount': str(amount), 'slippageBps': str(slippage_bps)}
        async with self.session.get(JUPITER_QUOTE_API, params=params) as resp:
            if resp.status == 429:
                self._jupiter.record_429()
                raise RpcError('Jupiter rate limited')
            data = await resp.json(content_type=None)
            if resp.status == 400:
                raise NoRoute(str((data or {}).get('errorCode') or 'no Jupiter route'))
            if resp.status != 200 or int(data.get('outAmount') or 0) <= 0:
                raise RpcError(f'Jupiter quote HTTP {resp.status}')
        self._jupiter.record_success()
        return data

    async def _live_solana(self, input_mint: str, output_mint: str, amount: int,
                           slippage_bps: int, native_price: float,
                           min_expected: int = 0, on_send: Optional[SendHook] = None) -> Fill:
        is_buy = input_mint == WSOL_MINT
        token = output_mint if is_buy else input_mint
        try:
            quote = await self._jupiter_quote(input_mint, output_mint, amount, slippage_bps,
                                              urgent=not is_buy)
            if is_buy and float(quote.get('priceImpactPct') or 0) * 100 > MAX_BUY_IMPACT_PCT:
                return Fill(False, False, error='price impact too high')
            if int(quote['outAmount']) < min_expected:
                return Fill(False, False, error='price ran away from the leader')
            await self._jupiter.acquire(urgent=True)
            async with self.session.post(JUPITER_SWAP_API, json={
                    'quoteResponse': quote, 'userPublicKey': self.solana_wallet,
                    'wrapAndUnwrapSol': True, 'dynamicComputeUnitLimit': True,
                    'prioritizationFeeLamports': {'priorityLevelWithMaxLamports': {
                        'maxLamports': MAX_PRIORITY_FEE_LAMPORTS, 'priorityLevel': 'high'}}}) as resp:
                if resp.status != 200:
                    return Fill(False, False, error=f'Jupiter swap HTTP {resp.status}')
                encoded = (await resp.json(content_type=None)).get('swapTransaction')
            wire, signature = self.sign_solana(encoded)
        except NoRoute as e:
            return Fill(False, False, error=str(e), no_market=True)
        except Exception as e:
            return Fill(False, False, error=_describe(e))
        if self._blocked('solana', is_buy):
            return Fill(False, False, error='live orders were blocked before broadcast')
        if not await self._announce(on_send, signature, is_buy):
            return Fill(False, False, error='not sent: the order could not be recorded')

        state = await self._broadcast_solana(wire, signature)
        if state == 'rejected':
            return Fill(False, False, error='rejected in simulation, not sent')
        if state == 'failed':
            fill = await self.measure('solana', signature, token, is_buy, native_price)
            fill.success = fill.pending = False
            fill.error = 'transaction failed on chain'
            return fill
        if state == 'unknown':
            return Fill(False, False, signature, pending=True, error='confirmation timed out')
        return await self.measure('solana', signature, token, is_buy, native_price)

    @staticmethod
    async def _announce(on_send: Optional[SendHook], tx_hash: str, is_buy: bool) -> bool:
        """Have the hash stored before the broadcast. False: do not send."""
        if on_send is None:
            return True
        try:
            await asyncio.wait_for(on_send(tx_hash), 15)
        except Exception as e:
            logger.error("Hash of %s not stored before sending: %s", tx_hash[:16], _describe(e))
            return not is_buy  # an exit does not wait for the database
        return True

    def sign_solana(self, encoded: str) -> Tuple[str, str]:
        """(base64 wire transaction, signature) for an unsigned base64 one."""
        from solders.transaction import VersionedTransaction
        message = VersionedTransaction.from_bytes(base64.b64decode(encoded)).message
        if message.account_keys[0] != self._solana_keypair.pubkey():
            raise ValueError('transaction is not paid by our wallet')
        # Signing bytes(message) by hand omits the version prefix of a v0
        # message, and every node rejects the signature.
        signed = VersionedTransaction(message, [self._solana_keypair])
        return base64.b64encode(bytes(signed)).decode(), str(signed.signatures[0])

    async def _broadcast_solana(self, wire: str, signature: str) -> str:
        """Resend until confirmed or the blockhash is dead. The same signature
        can land only once, so resending is safe."""
        deadline = time.monotonic() + SOLANA_CONFIRM_S
        first = True
        while time.monotonic() < deadline:
            try:
                await self.rpc.call('sendTransaction', [wire, {
                    'encoding': 'base64', 'skipPreflight': not first, 'maxRetries': 0}],
                    priority='execution')
                first = False
            except RpcError as e:
                logger.warning("Solana broadcast: %s", e)
                reason = str(e).lower()
                if first and 'simulation failed' in reason and 'already' not in reason:
                    return 'rejected'  # by preflight: never entered the network
                first = False
            await asyncio.sleep(2.5)
            try:
                state = await self.rpc.signature_state(signature)
            except RpcError:
                continue
            if state != 'unknown':
                return state
        return 'unknown'

    # ---- EVM ------------------------------------------------------------

    async def _evm(self, chain: str, work, priority: Optional[str] = None) -> Any:
        """Run blocking web3 code in a thread against a pooled endpoint."""
        from web3 import Web3
        provider = EVM_DEX_ROUTING[chain]['rpc_key']
        url = await RPCProvider.get_rpc(provider, priority=priority)
        if not url:
            raise RpcError(f'no RPC endpoint for {chain}')

        def run():
            return work(Web3(Web3.HTTPProvider(url, request_kwargs={'timeout': 10})))
        from requests.exceptions import RequestException
        try:
            result = await asyncio.to_thread(run)
        except RequestException as e:
            if e.response is not None and e.response.status_code == 429:
                await RPCProvider.report_rate_limit(provider, url, 60)
            else:
                await RPCProvider.report_failure(provider, url, error_type=type(e).__name__)
            raise RpcError(f'{chain} RPC: {type(e).__name__}') from None
        await RPCProvider.report_success(provider, url)
        return result

    async def _evm_quote(self, chain: str, token: str, raw_in: int, is_buy: bool) -> int:
        from web3.exceptions import ContractLogicError

        def read(w3):
            router = w3.eth.contract(
                address=w3.to_checksum_address(EVM_DEX_ROUTING[chain]['router']), abi=ROUTER_ABI)
            return router.functions.getAmountsOut(
                raw_in, _path(w3, chain, token, is_buy)).call()[-1]
        try:
            return int(await self._evm(chain, read))
        except ContractLogicError:
            raise NoRoute('no V2 pool for token') from None

    async def token_balance(self, chain: str, token: str, owner: Optional[str] = None) -> int:
        owner = owner or self._wallet(chain)
        if chain == 'solana':
            return await self.rpc.token_balance(owner, token)

        def read(w3):
            contract = w3.eth.contract(address=w3.to_checksum_address(token), abi=ERC20_ABI)
            return contract.functions.balanceOf(w3.to_checksum_address(owner)).call()
        return int(await self._evm(chain, read, priority='execution'))

    async def token_decimals(self, chain: str, token: str) -> int:
        key = (chain, token)
        if key not in self._decimals:
            if chain == 'solana':
                supply = await self.rpc.call('getTokenSupply', [token])
                self._decimals[key] = int(supply['value']['decimals'])
            else:
                def read(w3):
                    return w3.eth.contract(
                        address=w3.to_checksum_address(token), abi=ERC20_ABI,
                    ).functions.decimals().call()
                self._decimals[key] = int(await self._evm(chain, read))
        return self._decimals[key]

    async def _live_evm(self, chain: str, token: str, raw_in: int, is_buy: bool,
                        slippage_pct: float, native_price: float,
                        min_expected: int = 0, on_send: Optional[SendHook] = None) -> Fill:
        try:
            expected = await self._evm_quote(chain, token, raw_in, is_buy)
        except NoRoute as e:
            return Fill(False, False, error=str(e), no_market=True)
        except Exception as e:
            return Fill(False, False, error=_describe(e))
        # Without a quote there is no order: a swap that accepts any output is a
        # gift to the first sandwich bot, for exits as much as for entries. The
        # caller retries exits with a wider limit.
        min_out = int(expected * (100 - slippage_pct) / 100)
        if min_out <= 0:
            return Fill(False, False, error='quote too small')
        if expected < min_expected:
            return Fill(False, False, error='price ran away from the leader')
        if is_buy:
            refusal = await self._thin_pool(chain, token, raw_in, expected, slippage_pct, native_price)
            if refusal:
                return Fill(False, False, error=refusal)

        sent: Dict[str, str] = {}
        loop = asyncio.get_running_loop()

        def about_to_send(tx_hash: str) -> None:
            announced = asyncio.run_coroutine_threadsafe(
                self._announce(on_send, tx_hash, is_buy), loop)
            if not announced.result(timeout=30):
                raise RuntimeError('not sent: the order could not be recorded')
            sent['hash'] = tx_hash

        def trade(w3):
            wallet = w3.to_checksum_address(self.evm_wallet)
            router_address = w3.to_checksum_address(EVM_DEX_ROUTING[chain]['router'])
            router = w3.eth.contract(address=router_address, abi=ROUTER_ABI)
            nonce = w3.eth.get_transaction_count(wallet, 'pending')
            if nonce != w3.eth.get_transaction_count(wallet, 'latest'):
                raise RuntimeError('an earlier transaction is still unmined')
            path = _path(w3, chain, token, is_buy)
            if is_buy:
                call = router.functions.swapExactETHForTokensSupportingFeeOnTransferTokens(
                    min_out, path, wallet, int(time.time()) + EVM_CONFIRM_S)
                options = {'from': wallet, 'nonce': nonce, 'value': raw_in}
            else:
                erc20 = w3.eth.contract(address=w3.to_checksum_address(token), abi=ERC20_ABI)
                if erc20.functions.allowance(wallet, router_address).call() < raw_in:
                    approval = erc20.functions.approve(router_address, raw_in).build_transaction(
                        {'from': wallet, 'nonce': nonce})
                    receipt = w3.eth.wait_for_transaction_receipt(
                        self._send_evm(w3, chain, approval, is_buy), timeout=EVM_CONFIRM_S)
                    if receipt['status'] != 1:
                        raise RuntimeError('approval reverted')
                    nonce += 1
                call = router.functions.swapExactTokensForETHSupportingFeeOnTransferTokens(
                    raw_in, min_out, path, wallet, int(time.time()) + EVM_CONFIRM_S)
                options = {'from': wallet, 'nonce': nonce}
            # Estimating runs the swap on the node: a revert costs nothing here.
            gas = int(call.estimate_gas(options) * 1.25)
            transaction = call.build_transaction({**options, 'gas': gas})
            try:
                self._send_evm(w3, chain, transaction, is_buy, about_to_send)
            except Exception as e:
                if refused_by_node(e):
                    sent.clear()
                raise
            w3.eth.wait_for_transaction_receipt(sent['hash'], timeout=EVM_CONFIRM_S)

        try:
            await self._evm(chain, trade, priority='execution')
        except Exception as e:
            if 'hash' not in sent:
                return Fill(False, False, error=_describe(e))
            return Fill(False, False, sent['hash'], pending=True, error='confirmation timed out')
        return await self.measure(chain, sent['hash'], token, is_buy, native_price)

    def _send_evm(self, w3, chain: str, transaction: dict, is_buy: bool, before_send=None):
        if self._blocked(chain, is_buy):
            raise RuntimeError('live orders were blocked before broadcast')
        signed = w3.eth.account.sign_transaction(transaction, self._evm_private_key)
        if before_send is not None:
            before_send(hex0x(signed.hash))
        return w3.eth.send_raw_transaction(raw_tx(signed))

    async def _thin_pool(self, chain: str, token: str, raw_in: int, raw_out: int,
                         slippage_pct: float, native_price: float) -> Optional[str]:
        """Refuse a V2 pool priced far above the token's main market (V3 tokens
        often leave a nearly empty V2 pool behind)."""
        market = (await self.price_fetcher.token_prices(chain, [token])).get(token)
        if not market:
            return 'no market price to check the pool against'
        tokens = raw_out / 10 ** await self.token_decimals(chain, token)
        ours = raw_in / 1e18 * native_price / tokens
        if ours > market * (1 + slippage_pct / 100):
            return f'V2 pool is {(ours / market - 1) * 100:.0f}% above market'
        return None

    # ---- settling -------------------------------------------------------

    async def transaction_state(self, chain: str, tx_hash: str) -> str:
        """'confirmed', 'failed' or 'unknown'."""
        if chain == 'solana':
            return await self.rpc.signature_state(tx_hash)
        from web3.exceptions import TransactionNotFound
        try:
            receipt = await self._evm(chain, lambda w3: w3.eth.get_transaction_receipt(tx_hash))
        except TransactionNotFound:
            return 'unknown'
        return 'confirmed' if receipt['status'] == 1 else 'failed'

    async def measure(self, chain: str, tx_hash: str, token: str, is_buy: bool,
                      native_price: Optional[float] = None) -> Fill:
        """Fill of a landed transaction, read from the chain."""
        if not native_price:
            native_price = await self.price_fetcher.native_usd(chain) or 0.0
        pending = Fill(False, False, tx_hash, pending=True, error='fill not readable yet')
        for _ in range(4):
            try:
                if chain == 'solana':
                    fill = await self._measure_solana(tx_hash, token, is_buy)
                else:
                    fill = await self._measure_evm(chain, tx_hash, token, is_buy)
            except Exception as e:
                logger.warning("Reading fill %s: %s", tx_hash[:16], _describe(e))
                fill = None
            if fill:
                fill.native_price = native_price
                return fill
            await asyncio.sleep(2)
        return pending

    async def _measure_solana(self, signature: str, token: str, is_buy: bool) -> Optional[Fill]:
        tx = await self.rpc.get_transaction(signature)
        if not tx:
            return None
        meta = tx.get('meta') or {}
        fee = int(meta.get('fee') or 0) / 1e9
        if meta.get('err') is not None:
            return Fill(False, False, signature, fee_native=fee, error='transaction failed on chain')
        for trade in parse_solana_trades(tx, self.solana_wallet):
            if trade.token == token and (trade.side == 'buy') == is_buy:
                native = trade.native_amount + fee if is_buy else trade.native_amount - fee
                return Fill(True, False, signature, trade.amount, max(0.0, native), fee,
                            source='chain')
        # Landed, but too small to classify: a sell for dust.
        return Fill(not is_buy, False, signature, fee_native=fee, source='chain',
                    error=None if not is_buy else 'bought nothing')

    async def _measure_evm(self, chain: str, tx_hash: str, token: str, is_buy: bool) -> Fill:
        def read(w3):
            return (w3.eth.get_transaction_receipt(tx_hash),
                    w3.eth.get_transaction(tx_hash)['value'])
        receipt, value = await self._evm(chain, read)
        l1_fee = receipt.get('l1Fee') or 0  # Base charges its data fee on top
        if isinstance(l1_fee, str):
            l1_fee = int(l1_fee, 16)
        gas = (receipt['gasUsed'] * receipt['effectiveGasPrice'] + l1_fee) / 1e18
        if receipt['status'] != 1:
            return Fill(False, False, tx_hash, fee_native=gas, error='transaction reverted')
        moved, unwrapped = evm_receipt_flows(
            receipt['logs'], token, EVM_DEX_ROUTING[chain]['wrapped_native'], self.evm_wallet)
        tokens = abs(moved) / 10 ** await self.token_decimals(chain, token)
        native = value / 1e18 + gas if is_buy else max(0.0, unwrapped / 1e18 - gas)
        return Fill(True, False, tx_hash, tokens, native, gas, source='chain')


class NoRoute(Exception):
    """The venue answered that the token cannot be traded there."""


def _describe(error: Exception) -> str:
    """Error text without URLs: endpoint URLs carry API keys."""
    text = str(error)
    if isinstance(error, aiohttp.ClientError) or '://' in text:
        return type(error).__name__
    return f'{type(error).__name__}: {text}'[:200] if text else type(error).__name__


def _path(w3, chain: str, token: str, is_buy: bool) -> list:
    native = w3.to_checksum_address(EVM_DEX_ROUTING[chain]['wrapped_native'])
    token = w3.to_checksum_address(token)
    return [native, token] if is_buy else [token, native]


def evm_receipt_flows(logs, token: str, wrapped_native: str, wallet: str) -> Tuple[int, int]:
    """(net raw tokens into ``wallet``, raw wrapped native unwrapped) in a receipt."""
    me = wallet.lower()[2:]
    moved = unwrapped = 0
    for log in logs:
        topics = [bytes(t).hex() for t in log['topics']]
        if not topics:
            continue
        address = str(log['address']).lower()
        amount = int.from_bytes(bytes(log['data'])[:32], 'big')
        if topics[0] == TRANSFER_TOPIC and address == token.lower() and len(topics) == 3:
            if topics[2][-40:] == me:
                moved += amount
            if topics[1][-40:] == me:
                moved -= amount
        elif topics[0] == WITHDRAWAL_TOPIC and address == wrapped_native.lower():
            unwrapped += amount
    return moved, unwrapped
