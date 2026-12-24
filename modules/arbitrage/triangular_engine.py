"""
Triangular Arbitrage Engine

Finds profitable cycles: A → B → C → A

Examples:
- ETH → USDC → DAI → ETH
- WBTC → WETH → USDT → WBTC

Features:
- Dynamic gas-aware profit thresholds
- Multi-DEX route optimization
- Curve Finance integration for stablecoin swaps
- Balancer integration for multi-token pools
"""
# NOTE: triangular execution is currently disabled at the entry guard
# pending an atomic-receiver contract (see MB-05 in
# docs/agents/MASTER_BACKLOG.md). The pre-signed 3-tx scaffolding below is
# kept as a reference implementation but does not run.
import asyncio
import logging
import os
import json
import aiohttp
from web3 import Web3
from typing import Dict, List, Optional, Tuple, Set
from datetime import datetime, timedelta
from itertools import permutations

from security.secrets_manager import secrets
from config.rpc_provider import RPCProvider
from core.evm_compat import hex0x, raw_tx

logger = logging.getLogger("TriangularArbitrageEngine")


class RPCRateLimiter:
    """Rate limiter for Ethereum RPC calls to prevent 429 errors"""

    def __init__(self, calls_per_second: float = 5.0):
        self.min_interval = 1.0 / calls_per_second
        self.last_call_time: Optional[datetime] = None
        self._lock = asyncio.Lock()
        self._consecutive_errors = 0
        self._backoff_until: Optional[datetime] = None

    async def acquire(self):
        async with self._lock:
            # Check backoff
            if self._backoff_until and datetime.now() < self._backoff_until:
                await asyncio.sleep((self._backoff_until - datetime.now()).total_seconds())
                self._backoff_until = None

            now = datetime.now()
            if self.last_call_time:
                elapsed = (now - self.last_call_time).total_seconds()
                if elapsed < self.min_interval:
                    await asyncio.sleep(self.min_interval - elapsed)
            self.last_call_time = datetime.now()

    def report_error(self, is_rate_limit: bool = False):
        """Report an error to trigger backoff"""
        if is_rate_limit:
            self._consecutive_errors += 1
            backoff_seconds = min(60, 2 ** self._consecutive_errors)
            self._backoff_until = datetime.now() + timedelta(seconds=backoff_seconds)
            logger.warning(f"⚠️ RPC rate limited - backing off {backoff_seconds}s")
        else:
            self._consecutive_errors = max(0, self._consecutive_errors - 1)

    def report_success(self):
        """Report success to reset error counter"""
        self._consecutive_errors = 0

# Expanded token list for triangular arb
TOKENS = {
    # Major
    'WETH': '0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2',
    'WBTC': '0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599',
    'USDC': '0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48',
    'USDT': '0xdAC17F958D2ee523a2206206994597C13D831ec7',
    'DAI': '0x6B175474E89094C44Da98b954EedeAC495271d0F',

    # DeFi
    'LINK': '0x514910771AF9Ca656af840dff83E8264EcF986CA',
    'UNI': '0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984',
    'AAVE': '0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9',
    'CRV': '0xD533a949740bb3306d119CC777fa900bA034cd52',
    'MKR': '0x9f8F72aA9304c8B593d555F12eF6589cC3A579A2',

    # Stablecoins (good for stablecoin triangular arb)
    'FRAX': '0x853d955aCEf822Db058eb8505911ED77F175b99e',
    'LUSD': '0x5f98805A4E8be255a32880FDeC7F6728C6568bA0',
    'GUSD': '0x056Fd409E1d7A124BD7017459dFEa2F387b6d5Cd',
    'USDD': '0x0C10bF8FcB7Bf5412187A595ab97a3609160b5c6',
    'crvUSD': '0xf939E0A03FB07F59A73314E73794Be0E57ac1b4E',

    # Liquid Staking
    'stETH': '0xae7ab96520DE3A18E5e111B5EaAb095312D7fE84',
    'rETH': '0xae78736Cd615f374D3085123A210448E74Fc6393',
    'cbETH': '0xBe9895146f7AF43049ca1c1AE358B0541Ea49704',
    'frxETH': '0x5E8422345238F34275888049021821E8E08CAa1f',
}

# Triangular arbitrage cycles to check
# Format: (TokenA, TokenB, TokenC) - will check A→B→C→A
TRIANGULAR_CYCLES = [
    # Stablecoin triangles (often have small but consistent opportunities)
    ('USDC', 'USDT', 'DAI'),
    ('USDC', 'DAI', 'FRAX'),
    ('USDC', 'USDT', 'FRAX'),
    ('DAI', 'USDT', 'LUSD'),
    ('USDC', 'DAI', 'crvUSD'),

    # ETH-based triangles
    ('WETH', 'USDC', 'USDT'),
    ('WETH', 'USDC', 'DAI'),
    ('WETH', 'USDT', 'DAI'),
    ('WETH', 'WBTC', 'USDC'),
    ('WETH', 'WBTC', 'USDT'),
    ('WETH', 'LINK', 'USDC'),
    ('WETH', 'UNI', 'USDC'),
    ('WETH', 'AAVE', 'USDC'),

    # Liquid staking triangles
    ('WETH', 'stETH', 'USDC'),
    ('WETH', 'rETH', 'USDC'),
    ('WETH', 'cbETH', 'USDC'),
    ('stETH', 'rETH', 'WETH'),
    ('stETH', 'frxETH', 'WETH'),

    # DeFi token triangles
    ('CRV', 'WETH', 'USDC'),
    ('MKR', 'WETH', 'DAI'),
    ('UNI', 'WETH', 'USDT'),
]

# DEX Router addresses
ROUTERS = {
    'uniswap_v2': '0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D',
    'sushiswap': '0xd9e1cE17f2641f24aE83637ab66a2cca9C378B9F',
    'uniswap_v3': '0xE592427A0AEce92De3Edee1F18E0157C05861564',
}

# Curve pools for stablecoin swaps
CURVE_POOLS = {
    '3pool': '0xbEbc44782C7dB0a1A60Cb6fe97d0b483032FF1C7',  # DAI/USDC/USDT
    'frax3crv': '0xd632f22692FaC7611d2AA1C0D552930D43CAEd3B',  # FRAX/DAI/USDC/USDT
    'lusd3crv': '0xEd279fDD11cA84bEef15AF5D39BB4d4bEE23F0cA',  # LUSD/DAI/USDC/USDT
    'crvusd_usdc': '0x4DEcE678ceceb27446b35C672dC7d61F30bAD69E',  # crvUSD/USDC
    'steth': '0xDC24316b9AE028F1497c275EB9192a3Ea0f67022',  # ETH/stETH
}

# Uniswap V2 Router ABI (includes both read and swap functions)
ROUTER_ABI = [
    {
        "inputs": [
            {"internalType": "uint256", "name": "amountIn", "type": "uint256"},
            {"internalType": "address[]", "name": "path", "type": "address[]"}
        ],
        "name": "getAmountsOut",
        "outputs": [{"internalType": "uint256[]", "name": "amounts", "type": "uint256[]"}],
        "stateMutability": "view",
        "type": "function"
    },
    {
        "inputs": [
            {"internalType": "uint256", "name": "amountIn", "type": "uint256"},
            {"internalType": "uint256", "name": "amountOutMin", "type": "uint256"},
            {"internalType": "address[]", "name": "path", "type": "address[]"},
            {"internalType": "address", "name": "to", "type": "address"},
            {"internalType": "uint256", "name": "deadline", "type": "uint256"}
        ],
        "name": "swapExactTokensForTokens",
        "outputs": [{"internalType": "uint256[]", "name": "amounts", "type": "uint256[]"}],
        "stateMutability": "nonpayable",
        "type": "function"
    },
    {
        "inputs": [
            {"internalType": "uint256", "name": "amountIn", "type": "uint256"},
            {"internalType": "uint256", "name": "amountOutMin", "type": "uint256"},
            {"internalType": "address[]", "name": "path", "type": "address[]"},
            {"internalType": "address", "name": "to", "type": "address"},
            {"internalType": "uint256", "name": "deadline", "type": "uint256"}
        ],
        "name": "swapExactTokensForTokensSupportingFeeOnTransferTokens",
        "outputs": [],
        "stateMutability": "nonpayable",
        "type": "function"
    }
]

# Curve pool ABI (for get_dy)
CURVE_POOL_ABI = [
    {
        "name": "get_dy",
        "outputs": [{"type": "uint256", "name": ""}],
        "inputs": [
            {"type": "int128", "name": "i"},
            {"type": "int128", "name": "j"},
            {"type": "uint256", "name": "dx"}
        ],
        "stateMutability": "view",
        "type": "function"
    },
    {
        "name": "coins",
        "outputs": [{"type": "address", "name": ""}],
        "inputs": [{"type": "uint256", "name": "i"}],
        "stateMutability": "view",
        "type": "function"
    }
]


class GasOracle:
    """Dynamic gas price oracle for profit calculations"""

    ETHERSCAN_GAS_API = "https://api.etherscan.io/api"

    def __init__(self):
        self.current_gas_gwei = 30  # Default
        self._last_update = None
        self._cache_ttl = 60  # 1 minute

    async def get_gas_price(self) -> int:
        """Get current gas price in gwei"""
        now = datetime.now()

        if self._last_update:
            elapsed = (now - self._last_update).total_seconds()
            if elapsed < self._cache_ttl:
                return self.current_gas_gwei

        try:
            # Get API key from secrets manager (database/Docker secrets), .env fallback
            api_key = secrets.get('ETHERSCAN_API_KEY', log_access=False) or os.getenv('ETHERSCAN_API_KEY', '')
            async with aiohttp.ClientSession() as session:
                params = {
                    'module': 'gastracker',
                    'action': 'gasoracle',
                    'apikey': api_key
                }
                async with session.get(self.ETHERSCAN_GAS_API, params=params) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if data.get('status') == '1':
                            # Use fast gas price for arb
                            self.current_gas_gwei = int(data['result']['FastGasPrice'])
                            self._last_update = now
        except Exception:
            pass

        return self.current_gas_gwei

    def calculate_gas_cost_usd(self, gas_used: int, eth_price: float) -> float:
        """Calculate gas cost in USD"""
        gas_cost_eth = (self.current_gas_gwei * 1e-9) * gas_used
        return gas_cost_eth * eth_price


class TriangularArbitrageEngine:
    """
    Triangular Arbitrage Engine with gas-aware execution.

    Finds and executes profitable triangular cycles:
    A → B → C → A

    Features:
    - Dynamic gas threshold adjustment
    - Multi-DEX routing per hop
    - Curve integration for stablecoin swaps
    """

    def __init__(self, config: Dict, db_pool):
        self.config = config
        self.db_pool = db_pool
        self.is_running = False
        self.w3 = None

        # Get RPC URL from config, PoolEngine, then .env fallback (sync ctor: get_rpc_sync)
        self.rpc_url = (
            config.get('rpc_url')
            or RPCProvider.get_rpc_sync('ETHEREUM_RPC')
            or os.getenv('ETHEREUM_RPC_URL')
            or os.getenv('WEB3_PROVIDER_URL')
        )

        self.private_key = None  # Loaded in initialize() from secrets manager
        # Get wallet address from secrets manager (database/Docker secrets), .env fallback
        # log_access=True: operator-visible identity is audit-worthy
        self.wallet_address = secrets.get('WALLET_ADDRESS', log_access=True) or os.getenv('WALLET_ADDRESS')

        # dry_run: Priority is database config > environment variable
        # This allows dashboard settings to override .env
        db_dry_run = config.get('dry_run')
        if db_dry_run is not None:
            self.dry_run = db_dry_run if isinstance(db_dry_run, bool) else str(db_dry_run).lower() in ('true', '1', 'yes')
        else:
            self.dry_run = os.getenv('DRY_RUN', 'true').lower() in ('true', '1', 'yes')

        self.router_contracts = {}
        self.curve_contracts = {}

        # Gas oracle
        self.gas_oracle = GasOracle()

        # Settings from config (loaded from DB via settings page)
        # Threshold is stored as percentage (0.1 = 0.1%), convert to decimal (0.001)
        self.base_profit_threshold = config.get('tri_base_threshold', 0.1) / 100.0
        self.gas_buffer_multiplier = config.get('tri_gas_buffer', 1.1)
        self.trade_amount_eth = config.get('eth_trade_amount', 1.0)

        # Verbose logging (configurable via settings page)
        self.verbose_logging = config.get('tri_verbose_log', False)

        # RPC rate limiter from config
        rpc_rate = config.get('eth_rpc_calls_per_sec', 5)
        self.rpc_rate_limiter = RPCRateLimiter(float(rpc_rate))

        # Rate limiting - cooldown from config
        self._last_opportunity_time: Dict[str, datetime] = {}
        self._opportunity_cooldown = config.get('tri_cooldown', 45)  # 45s default (was 300s=5min, too aggressive)
        self._cycle_execution_count: Dict[str, int] = {}
        self._execution_date: str = ""
        self._max_executions_per_cycle_per_day = 5

        # ETH price cache
        self._eth_price = 2000.0
        self._eth_price_updated = None

        self._stats = {
            'scans': 0,
            'opportunities_found': 0,
            'opportunities_executed': 0,
            'last_stats_log': datetime.now()
        }

        # Telegram alerts - initialized in initialize() method
        self.telegram_alerts = None

        # P2#5: injected by orchestrator; consulted by P1-06 follow-up (validate_trade calls)
        self.risk_manager = None

    def set_risk_manager(self, risk_manager) -> None:
        """Inject a core.risk_manager.RiskManager. P1-06 will add validate_trade calls."""
        self.risk_manager = risk_manager

    async def _get_decrypted_key(self, key_name: str) -> Optional[str]:
        """
        Get decrypted private key from secrets manager or environment.

        Always checks if value is still encrypted and decrypts if needed.
        """
        try:
            value = None

            # Try secrets manager first
            try:
                from security.secrets_manager import secrets
                # Always re-initialize with db_pool if secrets was in bootstrap mode
                if self.db_pool and (not secrets._initialized or secrets._db_pool is None or secrets._bootstrap_mode):
                    secrets.initialize(self.db_pool)
                value = await secrets.get_async(key_name)
            except Exception as e:
                logger.debug(f"Failed to get {key_name} from secrets manager: {e}")

            # Fallback to environment
            if not value:
                value = os.getenv(key_name)

            if not value:
                return None

            # Check if still encrypted (Fernet tokens start with gAAAAAB)
            if value.startswith('gAAAAAB'):
                from pathlib import Path
                encryption_key = None
                key_file = Path('.encryption_key')
                if key_file.exists():
                    encryption_key = key_file.read_text().strip()
                if not encryption_key:
                    encryption_key = os.getenv('ENCRYPTION_KEY')

                if encryption_key:
                    try:
                        from cryptography.fernet import Fernet
                        f = Fernet(encryption_key.encode() if isinstance(encryption_key, str) else encryption_key)
                        return f.decrypt(value.encode()).decode()
                    except Exception as e:
                        logger.error(f"Failed to decrypt {key_name}: {e}")
                        return None
                else:
                    logger.error(f"Cannot decrypt {key_name}: no encryption key found")
                    return None

            return value
        except Exception as e:
            logger.debug(f"Error getting {key_name}: {e}")
            return None

    async def initialize(self):
        logger.info("🔺 Initializing Triangular Arbitrage Engine...")

        # Load private key from secrets manager
        self.private_key = await self._get_decrypted_key('PRIVATE_KEY')

        # Derive wallet address from private key (like ArbitrageEngine does)
        if self.private_key:
            try:
                from eth_account import Account
                pk = self.private_key if self.private_key.startswith('0x') else f'0x{self.private_key}'
                account = Account.from_key(pk)
                self.wallet_address = account.address
                masked_addr = self.wallet_address[:8] + "..." + self.wallet_address[-6:]
                logger.info(f"✅ Loaded EVM credentials from database (wallet: {masked_addr})")
            except Exception as e:
                logger.error(f"❌ Failed to derive wallet from private key: {e}")
                self.wallet_address = None
        else:
            logger.warning(f"⚠️ Missing PRIVATE_KEY in database - store via Arbitrage settings page")
            self.wallet_address = None

        if self.rpc_url:
            self.w3 = Web3(Web3.HTTPProvider(self.rpc_url.split(',')[0]))
            if self.w3.is_connected():
                logger.info("✅ Connected to RPC")

                # Initialize DEX routers
                for name, address in ROUTERS.items():
                    try:
                        self.router_contracts[name] = self.w3.eth.contract(
                            address=Web3.to_checksum_address(address),
                            abi=ROUTER_ABI
                        )
                    except Exception as e:
                        logger.debug(f"Router init error {name}: {e}")

                # Initialize Curve pools
                for name, address in CURVE_POOLS.items():
                    try:
                        self.curve_contracts[name] = self.w3.eth.contract(
                            address=Web3.to_checksum_address(address),
                            abi=CURVE_POOL_ABI
                        )
                    except Exception as e:
                        logger.debug(f"Curve pool init error {name}: {e}")

                # Get initial gas price
                gas_price = await self.gas_oracle.get_gas_price()
                logger.info(f"   Current gas: {gas_price} gwei")

                # Initialize Flashbots executor for atomic bundle execution
                self.flashbots_executor = None
                if self.private_key and not self.dry_run:
                    try:
                        from .arbitrage_engine import FlashbotsExecutor
                        self.flashbots_executor = FlashbotsExecutor(
                            self.w3,
                            self.private_key
                        )
                        await self.flashbots_executor.initialize()
                        logger.info("⚡ Flashbots executor initialized for atomic triangular arb")
                    except Exception as e:
                        logger.warning(f"Flashbots initialization failed: {e}")
                        self.flashbots_executor = None

            else:
                logger.warning("⚠️ Failed to connect to RPC")
        else:
            logger.error("❌ No RPC URL configured")

        logger.info(f"   Mode: {'DRY_RUN' if self.dry_run else 'LIVE'}")
        logger.info(f"   Cycles: {len(TRIANGULAR_CYCLES)} triangular routes")
        logger.info(f"   DEXs: {len(self.router_contracts)} routers")
        logger.info(f"   Curve: {len(self.curve_contracts)} pools")
        logger.info(f"   Threshold: {self.base_profit_threshold:.2%} base + gas buffer {self.gas_buffer_multiplier:.1f}x")
        logger.info(f"   Cooldown: {self._opportunity_cooldown}s | Verbose: {self.verbose_logging}")

        # Initialize Telegram alerts for triangular arbitrage notifications
        try:
            from .arbitrage_alerts import ArbitrageTelegramAlerts
            self.telegram_alerts = ArbitrageTelegramAlerts()
            if self.telegram_alerts.enabled:
                logger.info(f"📱 Telegram alerts enabled for Triangular arbitrage")
        except Exception as e:
            logger.warning(f"Telegram alerts not available: {e}")
            self.telegram_alerts = None

    async def run(self):
        self.is_running = True
        logger.info("🔺 Triangular Arbitrage Engine Started")

        if not self.w3:
            logger.error("RPC not connected, triangular arb disabled")
            return

        cycle_index = 0

        while self.is_running:
            try:
                self._stats['scans'] += 1

                # Update ETH price periodically
                await self._update_eth_price()

                # Update gas price
                await self.gas_oracle.get_gas_price()

                # Get current cycle
                token_a, token_b, token_c = TRIANGULAR_CYCLES[cycle_index]

                await self._check_triangular_opportunity(token_a, token_b, token_c)

                # Move to next cycle
                cycle_index = (cycle_index + 1) % len(TRIANGULAR_CYCLES)

                # Log stats
                await self._log_stats_if_needed()

                # Sleep between scans
                await asyncio.sleep(3)

            except Exception as e:
                logger.error(f"Triangular loop error: {e}")
                await asyncio.sleep(5)

    async def _update_eth_price(self):
        """Update ETH price cache"""
        now = datetime.now()
        if self._eth_price_updated:
            elapsed = (now - self._eth_price_updated).total_seconds()
            if elapsed < 60:  # 1 minute cache
                return

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    'https://api.coingecko.com/api/v3/simple/price',
                    params={'ids': 'ethereum', 'vs_currencies': 'usd'}
                ) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        self._eth_price = float(data['ethereum']['usd'])
                        self._eth_price_updated = now
        except Exception:
            pass

    async def _log_stats_if_needed(self):
        now = datetime.now()
        elapsed = (now - self._stats['last_stats_log']).total_seconds()

        if elapsed >= 300:
            gas = self.gas_oracle.current_gas_gwei
            logger.info(f"📊 TRIANGULAR ARB STATS: "
                       f"Scans: {self._stats['scans']} | "
                       f"Opportunities: {self._stats['opportunities_found']} | "
                       f"Executed: {self._stats['opportunities_executed']} | "
                       f"Gas: {gas} gwei")

            self._stats = {
                'scans': 0,
                'opportunities_found': 0,
                'opportunities_executed': 0,
                'last_stats_log': now
            }

    def _calculate_dynamic_threshold(self, gas_used: int = 500000) -> float:
        """
        Calculate dynamic profit threshold based on gas costs.

        Formula: threshold = base_threshold + (gas_cost / trade_value) * buffer

        IMPORTANT: When trade amounts are small (e.g., 0.05 ETH), gas costs can
        dominate the threshold calculation (e.g., 30%+ threshold). This makes
        triangular arbitrage impractical for small trades without flash loans.

        This method caps the gas-based threshold to prevent unreasonable values.
        """
        gas_cost_usd = self.gas_oracle.calculate_gas_cost_usd(gas_used, self._eth_price)

        # Use flash loan amount if configured, otherwise use trade amount
        # Flash loans allow larger trades without capital, making gas costs negligible
        flash_loan_amount = self.config.get('flash_loan_amount', 0)
        use_flash_loans = self.config.get('use_flash_loans', False)

        if use_flash_loans and flash_loan_amount > 0:
            effective_trade_amount = float(flash_loan_amount)
        else:
            effective_trade_amount = self.trade_amount_eth

        trade_value_usd = effective_trade_amount * self._eth_price

        # Gas cost as percentage of trade
        gas_pct = gas_cost_usd / trade_value_usd

        # Dynamic threshold = base + gas buffer
        raw_threshold = self.base_profit_threshold + (gas_pct * self.gas_buffer_multiplier)

        # CAP the maximum threshold to 5% - anything higher is impractical
        # and indicates the trade size is too small for gas costs
        MAX_THRESHOLD = 0.05  # 5%
        threshold = min(raw_threshold, MAX_THRESHOLD)

        # Log if threshold was capped (indicates trade size too small)
        if raw_threshold > MAX_THRESHOLD and self.verbose_logging:
            logger.warning(f"⚠️ Threshold capped: {raw_threshold:.1%} → {MAX_THRESHOLD:.0%} "
                          f"(trade: {effective_trade_amount} ETH, gas: ${gas_cost_usd:.2f})")

        return threshold

    async def _check_triangular_opportunity(
        self,
        token_a_symbol: str,
        token_b_symbol: str,
        token_c_symbol: str
    ) -> bool:
        """Check for profitable triangular arbitrage"""
        try:
            token_a = TOKENS.get(token_a_symbol)
            token_b = TOKENS.get(token_b_symbol)
            token_c = TOKENS.get(token_c_symbol)

            if not all([token_a, token_b, token_c]):
                return False

            # Determine trade amount based on first token
            # CRITICAL: Use realistic amounts that match what we'd actually trade.
            # Using tiny amounts (1 token) on thin liquidity pools gives misleading
            # spreads that don't exist at flash loan scale.
            flash_loan_eth = self.config.get('flash_loan_amount', 10)
            use_flash = self.config.get('use_flash_loans', False)
            effective_eth = float(flash_loan_eth) if use_flash else self.trade_amount_eth

            if token_a_symbol in ['USDC', 'USDT', 'DAI', 'FRAX', 'LUSD']:
                # Stablecoin - use realistic USD equivalent of our flash loan
                usd_amount = effective_eth * self._eth_price
                amount_in = int(usd_amount * 1e6) if token_a_symbol in ['USDC', 'USDT'] else int(usd_amount * 1e18)
            elif token_a_symbol == 'WETH':
                amount_in = int(effective_eth * 1e18)
            elif token_a_symbol == 'WBTC':
                # Scale WBTC amount based on ETH trade size
                btc_equiv = effective_eth * self._eth_price / 60000  # Approximate BTC price
                amount_in = int(max(0.01, btc_equiv) * 1e8)
            else:
                # For other tokens (CRV, UNI, LINK, etc.), convert ETH amount to token amount
                # Use a realistic amount based on token price
                # Default to ETH-equivalent value to avoid thin liquidity phantom spreads
                amount_in = int(effective_eth * 1e18)

            # Find best route for each hop
            cycle_key = f"{token_a_symbol}→{token_b_symbol}→{token_c_symbol}"

            # Hop 1: A → B
            best_hop1_out = 0
            best_hop1_dex = None
            hop1_errors = 0
            for dex_name, contract in self.router_contracts.items():
                try:
                    await self.rpc_rate_limiter.acquire()
                    amounts = contract.functions.getAmountsOut(
                        amount_in, [token_a, token_b]
                    ).call()
                    self.rpc_rate_limiter.report_success()
                    if amounts[1] > best_hop1_out:
                        best_hop1_out = amounts[1]
                        best_hop1_dex = dex_name
                except Exception as e:
                    hop1_errors += 1
                    # Check if it's a rate limit error
                    is_rate_limit = '429' in str(e) or 'rate' in str(e).lower()
                    self.rpc_rate_limiter.report_error(is_rate_limit)
                    if self.verbose_logging:
                        logger.debug(f"  {dex_name} {token_a_symbol}→{token_b_symbol}: {e}")

            if best_hop1_out == 0:
                if self.verbose_logging:
                    logger.warning(f"🔺 {cycle_key}: No quotes for hop1 ({hop1_errors} DEX errors)")
                return False

            # Hop 2: B → C
            best_hop2_out = 0
            best_hop2_dex = None
            hop2_errors = 0
            for dex_name, contract in self.router_contracts.items():
                try:
                    await self.rpc_rate_limiter.acquire()
                    amounts = contract.functions.getAmountsOut(
                        best_hop1_out, [token_b, token_c]
                    ).call()
                    self.rpc_rate_limiter.report_success()
                    if amounts[1] > best_hop2_out:
                        best_hop2_out = amounts[1]
                        best_hop2_dex = dex_name
                except Exception as e:
                    hop2_errors += 1
                    is_rate_limit = '429' in str(e) or 'rate' in str(e).lower()
                    self.rpc_rate_limiter.report_error(is_rate_limit)
                    if self.verbose_logging:
                        logger.debug(f"  {dex_name} {token_b_symbol}→{token_c_symbol}: {e}")

            if best_hop2_out == 0:
                if self.verbose_logging:
                    logger.warning(f"🔺 {cycle_key}: No quotes for hop2 ({hop2_errors} DEX errors)")
                return False

            # Hop 3: C → A
            best_hop3_out = 0
            best_hop3_dex = None
            hop3_errors = 0
            for dex_name, contract in self.router_contracts.items():
                try:
                    await self.rpc_rate_limiter.acquire()
                    amounts = contract.functions.getAmountsOut(
                        best_hop2_out, [token_c, token_a]
                    ).call()
                    self.rpc_rate_limiter.report_success()
                    if amounts[1] > best_hop3_out:
                        best_hop3_out = amounts[1]
                        best_hop3_dex = dex_name
                except Exception as e:
                    hop3_errors += 1
                    is_rate_limit = '429' in str(e) or 'rate' in str(e).lower()
                    self.rpc_rate_limiter.report_error(is_rate_limit)
                    if self.verbose_logging:
                        logger.debug(f"  {dex_name} {token_c_symbol}→{token_a_symbol}: {e}")

            if best_hop3_out == 0:
                if self.verbose_logging:
                    logger.warning(f"🔺 {cycle_key}: No quotes for hop3 ({hop3_errors} DEX errors)")
                return False

            # Calculate profit
            profit_pct = (best_hop3_out - amount_in) / amount_in

            # SANITY CHECK: Reject unrealistically high spreads (>10%)
            # Spreads this large typically indicate thin liquidity in V2 pools
            # where getAmountsOut returns optimistic quotes that can't actually execute.
            # Real triangular arb opportunities on major DEXs are typically <2%.
            MAX_REALISTIC_SPREAD = 0.10  # 10%
            if profit_pct > MAX_REALISTIC_SPREAD:
                if self.verbose_logging:
                    route = f"{token_a_symbol}→{token_b_symbol}→{token_c_symbol}"
                    logger.debug(
                        f"🔺 REJECTED phantom opportunity: {route} "
                        f"spread {profit_pct:.2%} > {MAX_REALISTIC_SPREAD:.0%} max "
                        f"(likely thin liquidity in V2 pool)"
                    )
                return False

            # Calculate dynamic threshold
            threshold = self._calculate_dynamic_threshold()

            # Log price check result (always log if verbose, or log good spreads)
            if self.verbose_logging or profit_pct > 0.0005:  # Log if > 0.05%
                route = f"{token_a_symbol}({best_hop1_dex})→{token_b_symbol}({best_hop2_dex})→{token_c_symbol}({best_hop3_dex})→{token_a_symbol}"
                status = "✅ OPPORTUNITY" if profit_pct > threshold else "📊 Below threshold"
                logger.info(f"🔺 {status}: {route} | Spread: {profit_pct:.3%} | Threshold: {threshold:.3%}")

            if profit_pct > threshold:
                self._stats['opportunities_found'] += 1

                cycle_key = f"{token_a_symbol}_{token_b_symbol}_{token_c_symbol}"
                now = datetime.now()
                today = now.strftime("%Y-%m-%d")

                # Reset daily counters
                if self._execution_date != today:
                    self._cycle_execution_count = {}
                    self._execution_date = today

                # Check limits
                current_count = self._cycle_execution_count.get(cycle_key, 0)
                if current_count >= self._max_executions_per_cycle_per_day:
                    return True

                # Check cooldown
                last_time = self._last_opportunity_time.get(cycle_key)
                if last_time:
                    elapsed = (now - last_time).total_seconds()
                    if elapsed < self._opportunity_cooldown:
                        remaining = self._opportunity_cooldown - elapsed
                        logger.debug(f"⏳ Cooldown active for {cycle_key}: {remaining:.0f}s remaining (spread: {profit_pct:.2%})")
                        return True

                # Execute
                self._last_opportunity_time[cycle_key] = now
                self._cycle_execution_count[cycle_key] = current_count + 1

                route = f"{token_a_symbol}→{token_b_symbol}({best_hop1_dex})→{token_c_symbol}({best_hop2_dex})→{token_a_symbol}({best_hop3_dex})"

                logger.info(f"🔺 TRIANGULAR ARB: {route} | Profit: {profit_pct:.2%} (threshold: {threshold:.2%})")
                self._stats['opportunities_executed'] += 1

                await self._execute_triangular(
                    cycle_key, route,
                    token_a, token_b, token_c,
                    token_a_symbol, token_b_symbol, token_c_symbol,
                    amount_in, best_hop3_out, profit_pct,
                    [best_hop1_dex, best_hop2_dex, best_hop3_dex]
                )
                return True

            return False

        except Exception as e:
            logger.error(f"Triangular check error: {e}")
            return False

    async def _execute_triangular(
        self,
        cycle_key: str,
        route: str,
        token_a: str,
        token_b: str,
        token_c: str,
        symbol_a: str,
        symbol_b: str,
        symbol_c: str,
        amount_in: int,
        amount_out: int,
        profit_pct: float,
        dexes: List[str]
    ):
        """Execute triangular arbitrage"""
        logger.info(f"⚡ Executing Triangular Arb: {route}")

        if self.dry_run:
            await asyncio.sleep(0.5)
            logger.info(f"✅ Triangular Arb Executed (DRY RUN): {cycle_key}")
            await self._log_trade(
                cycle_key, route, token_a,
                amount_in, profit_pct, "DRY_RUN",
                dexes, symbol_a, symbol_b, symbol_c
            )
            return

        # P1-06: pre-execute risk gate (live path only).
        if self.risk_manager is not None:
            try:
                allowed, reason = await self.risk_manager.validate_trade(token_a, amount_in)
            except Exception as e:
                logger.warning(f"validate_trade raised: {e}; refusing execute")
                return
            if not allowed:
                logger.warning(f"⛔ Risk manager rejected triangular arb {symbol_a}->{symbol_b}->{symbol_c}: {reason}")
                return

        # Live execution of triangular arbitrage
        try:
            if not self.private_key or not self.wallet_address:
                logger.error("Private key or wallet address not available for live trading")
                return

            tx_hash = await self._execute_triangular_swap(
                token_a, token_b, token_c,
                amount_in, dexes, profit_pct
            )

            if tx_hash:
                logger.info(f"✅ Triangular Arb Executed: {tx_hash}")
                await self._log_trade(
                    cycle_key, route, token_a,
                    amount_in, profit_pct, tx_hash,
                    dexes, symbol_a, symbol_b, symbol_c
                )
            else:
                logger.error(f"❌ Triangular Arb Failed: {cycle_key}")
                # Send error alert for failed execution
                await self._send_error_alert(
                    error_type="Execution Failed",
                    details=f"Triangular swap failed\nRoute: {route}\nAmount: {amount_in/1e18:.4f} ETH",
                    cycle_key=cycle_key
                )

        except Exception as e:
            logger.error(f"Triangular arb execution error: {e}")
            # Send error alert for exception
            await self._send_error_alert(
                error_type="Execution Error",
                details=f"Exception: {str(e)[:200]}",
                cycle_key=cycle_key
            )

    async def _execute_triangular_swap(
        self,
        token_a: str,
        token_b: str,
        token_c: str,
        amount_in: int,
        dexes: List[str],
        profit_pct: float = 0.0
    ) -> Optional[str]:
        """
        Execute 3-hop triangular swap via Flashbots for atomic execution.

        Path: A → B → C → A
        Uses Flashbots bundle to ensure atomicity (all succeed or all fail).
        """
        # MB-05: pre-signed sequential txs use placeholder amountIn=1 for tx2/tx3
        # (see lines below) - they cannot reference the previous leg's actual
        # output. Even the Flashbots-bundle path therefore reverts in simulation.
        # A proper fix requires an on-chain atomic receiver contract similar to
        # the spot-arb flash-loan receiver (FLASH_LOAN_RECEIVER_CONTRACT_*).
        # Until that contract is wired, refuse to execute.
        logger.warning(
            "Triangular arbitrage execution path is disabled (MB-05): pre-signed "
            "tx2/tx3 use placeholder amountIn=1 and cannot atomically chain leg "
            "outputs. Requires an atomic-receiver contract to ship."
        )
        return None

        try:
            if len(dexes) != 3:
                logger.error("Triangular arb requires exactly 3 DEXes")
                return None

            dex1, dex2, dex3 = dexes
            router1 = self.router_contracts.get(dex1)
            router2 = self.router_contracts.get(dex2)
            router3 = self.router_contracts.get(dex3)

            if not all([router1, router2, router3]):
                logger.error("Not all router contracts available")
                return None

            wallet = Web3.to_checksum_address(self.wallet_address)
            deadline = int(datetime.now().timestamp()) + 120
            base_nonce = self.w3.eth.get_transaction_count(wallet)

            # Use EIP-1559 gas pricing to avoid "max fee per gas less than block base fee" errors
            try:
                latest_block = self.w3.eth.get_block('latest')
                base_fee = latest_block.get('baseFeePerGas', self.w3.eth.gas_price)
                # Set max fee to 2x base fee + priority fee for safety margin
                priority_fee = self.w3.to_wei(3, 'gwei')  # 3 gwei priority
                max_fee = base_fee * 2 + priority_fee
            except Exception:
                # Fallback to legacy gas pricing
                max_fee = self.w3.eth.gas_price * 2
                priority_fee = self.w3.to_wei(3, 'gwei')

            gas_params = {
                'maxFeePerGas': max_fee,
                'maxPriorityFeePerGas': priority_fee,
                'type': 2,  # EIP-1559
            }

            # Build swap 1: A → B
            tx1 = router1.functions.swapExactTokensForTokens(
                amount_in,
                1,  # Min output (will rely on Flashbots simulation)
                [Web3.to_checksum_address(token_a), Web3.to_checksum_address(token_b)],
                wallet,
                deadline
            ).build_transaction({
                'from': wallet,
                'gas': 250000,
                'nonce': base_nonce,
                'chainId': self.w3.eth.chain_id,
                **gas_params
            })

            # Build swap 2: B → C
            tx2 = router2.functions.swapExactTokensForTokens(
                1,  # Will be filled by actual output from tx1
                1,
                [Web3.to_checksum_address(token_b), Web3.to_checksum_address(token_c)],
                wallet,
                deadline
            ).build_transaction({
                'from': wallet,
                'gas': 250000,
                'nonce': base_nonce + 1,
                'chainId': self.w3.eth.chain_id,
                **gas_params
            })

            # Build swap 3: C → A
            tx3 = router3.functions.swapExactTokensForTokens(
                1,  # Will be filled by actual output from tx2
                int(amount_in * 1.001),  # Min output: at least original + 0.1% profit
                [Web3.to_checksum_address(token_c), Web3.to_checksum_address(token_a)],
                wallet,
                deadline
            ).build_transaction({
                'from': wallet,
                'gas': 250000,
                'nonce': base_nonce + 2,
                'chainId': self.w3.eth.chain_id,
                **gas_params
            })

            # Sign all transactions
            signed_tx1 = self.w3.eth.account.sign_transaction(tx1, self.private_key)
            signed_tx2 = self.w3.eth.account.sign_transaction(tx2, self.private_key)
            signed_tx3 = self.w3.eth.account.sign_transaction(tx3, self.private_key)

            # Try Flashbots bundle for atomic execution
            if hasattr(self, 'flashbots_executor') and self.flashbots_executor:
                current_block = self.w3.eth.block_number
                target_block = current_block + 1

                bundle = [
                    hex0x(raw_tx(signed_tx1)),
                    hex0x(raw_tx(signed_tx2)),
                    hex0x(raw_tx(signed_tx3))
                ]

                # Simulate bundle first
                sim_result = await self.flashbots_executor.simulate_bundle(bundle, target_block)

                if sim_result and 'error' not in sim_result:
                    logger.info(f"Flashbots simulation passed for triangular arb")

                    # Send bundle
                    bundle_result = await self.flashbots_executor.send_bundle(bundle, target_block)

                    if bundle_result:
                        bundle_hash = bundle_result.get('bundleHash', '')

                        if not bundle_hash:
                            logger.warning("Flashbots bundle sent but no bundleHash returned - treating as unconfirmed")
                            return None

                        logger.info(f"Flashbots bundle sent: {bundle_hash}")

                        # Wait for the target block and verify bundle inclusion
                        # Check the first tx hash to confirm it was mined
                        tx1_hash_bytes = self.w3.keccak(hexstr=hex0x(raw_tx(signed_tx1)))
                        bundle_confirmed = False

                        for wait_attempt in range(5):
                            await asyncio.sleep(3)  # Wait for block to be mined
                            try:
                                current = self.w3.eth.block_number
                                if current >= target_block:
                                    # Check if our first transaction was included
                                    try:
                                        receipt = self.w3.eth.get_transaction_receipt(tx1_hash_bytes)
                                        if receipt and receipt.status == 1:
                                            bundle_confirmed = True
                                            logger.info(f"✅ Bundle confirmed in block {receipt.blockNumber}")
                                            # Return actual tx hash for verification
                                            return receipt.transactionHash.hex()
                                        elif receipt and receipt.status == 0:
                                            logger.warning(f"❌ Bundle tx reverted in block {receipt.blockNumber}")
                                            return None
                                    except Exception:
                                        # Transaction not found - bundle was not included
                                        pass

                                    if current >= target_block + 2:
                                        # Bundle missed the window
                                        break
                            except Exception as e:
                                logger.debug(f"Bundle check attempt {wait_attempt}: {e}")

                        if not bundle_confirmed:
                            logger.warning(
                                f"⚠️ Bundle {bundle_hash[:16]}... NOT confirmed after "
                                f"{target_block} - bundle was likely not included by builders"
                            )
                            return None
                    else:
                        logger.warning("Flashbots bundle rejected by relay")
                else:
                    logger.warning(f"Flashbots simulation failed: {sim_result}")

            # MB-04: refuse non-atomic sequential fallback. Three sequential
            # tx broadcasts have no atomicity guarantee - any intermediate revert
            # strands token_b or token_c in the wallet. If Flashbots bundling is
            # unavailable, skip the opportunity.
            logger.warning(
                "Triangular Flashbots path unavailable - refusing sequential fallback "
                "to avoid inventory stranding"
            )
            return None

        except Exception as e:
            logger.error(f"Triangular swap execution error: {e}")
            return None

    async def _log_trade(
        self,
        cycle_key: str,
        route: str,
        token_a: str,
        amount_in: int,
        profit_pct: float,
        tx_hash: str,
        dexes: List[str],
        symbol_a: str,
        symbol_b: str,
        symbol_c: str
    ):
        """Log triangular arb trade to database"""
        if not self.db_pool:
            return

        try:
            import uuid

            # Calculate values
            amount_eth = amount_in / 1e18 if symbol_a not in ['USDC', 'USDT'] else amount_in / 1e6 / self._eth_price
            entry_usd = amount_eth * self._eth_price
            gross_profit_usd = entry_usd * profit_pct

            # Wave-F6 PnL honesty (docs/agents/wave-f6/02_arbitrage_audit.md):
            # 1) NEVER book gross quote-time spread as clean profit — subtract
            #    the same 500k-gas estimate the dynamic threshold already uses.
            #    Flash fee / MEV / revert risk are NOT modelled, so even this
            #    net number is optimistic.
            # 2) For non-WETH/stable token_a, `amount_in/1e18` is 1 TOKEN (e.g.
            #    1 CRV ~ $0.75) mislabeled as 1 "ETH" (~$1,778) — a ~2,400x
            #    notional inflation. Flag it so consumers can discount it.
            # 3) DRY_RUN triangular fills simulate a path that CANNOT execute
            #    live (MB-05 atomic-receiver guard) — tag them excluded=true
            #    (mirrors the Solana mig-140A pattern) so dashboard PnL
            #    aggregates skip them while the rows stay auditable.
            try:
                est_gas_usd = self.gas_oracle.calculate_gas_cost_usd(500_000, self._eth_price)
            except Exception:
                est_gas_usd = 0.0
            profit_usd = gross_profit_usd - est_gas_usd
            notional_unit_suspect = symbol_a not in ('WETH', 'USDC', 'USDT')

            trade_meta = {
                'type': 'triangular',
                'cycle': cycle_key,
                'route': route,
                'symbols': [symbol_a, symbol_b, symbol_c],
                'dexes': dexes,
                'gas_price': self.gas_oracle.current_gas_gwei,
                'dry_run': self.dry_run,
                'gross_profit_usd': round(gross_profit_usd, 6),
                'est_gas_usd': round(est_gas_usd, 6),
                'net_profit_usd': round(profit_usd, 6),
                'notional_unit_suspect': notional_unit_suspect,
            }
            if self.dry_run:
                trade_meta['excluded'] = True
                trade_meta['exclusion_reason'] = 'tri_dry_unexecutable_mb05_simulated_no_cost'

            logger.info(
                f"💰 Triangular [{cycle_key}]: ${entry_usd:.2f} | "
                f"Gross: ${gross_profit_usd:.2f} | Est gas: ${est_gas_usd:.2f} | "
                f"Net: ${profit_usd:.2f}"
                + (" | SIMULATED/EXCLUDED (MB-05 path cannot execute live)" if self.dry_run else "")
            )

            trade_id = f"tri_arb_{uuid.uuid4().hex[:12]}"

            async with self.db_pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO arbitrage_trades (
                        trade_id, token_address, chain, buy_dex, sell_dex,
                        side, entry_price, exit_price, amount, amount_eth,
                        entry_usd, exit_usd, profit_loss, profit_loss_pct, spread_pct,
                        status, is_simulated, entry_timestamp, exit_timestamp,
                        tx_hash, eth_price_at_trade, metadata
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21, $22)
                """,
                    trade_id,
                    token_a,
                    'ethereum',
                    dexes[0],  # First DEX
                    dexes[2],  # Last DEX
                    'triangular',
                    self._eth_price,
                    self._eth_price * (1 + profit_pct),
                    amount_eth,
                    amount_eth,
                    entry_usd,
                    entry_usd + profit_usd,
                    profit_usd,
                    (profit_usd / entry_usd * 100) if entry_usd else 0.0,
                    profit_pct * 100,
                    'closed',
                    self.dry_run,
                    datetime.now(),
                    datetime.now(),
                    tx_hash,
                    self._eth_price,
                    json.dumps(trade_meta)
                )
            logger.debug(f"💾 Logged triangular arb: {trade_id}")

            # Send Telegram alert for successful triangular arb trade
            if self.telegram_alerts and self.telegram_alerts.enabled:
                try:
                    from .arbitrage_alerts import ArbitrageTradeAlert, ArbitrageChain

                    alert = ArbitrageTradeAlert(
                        chain=ArbitrageChain.TRIANGULAR,
                        token_symbol=f"{symbol_a}→{symbol_b}→{symbol_c}",
                        buy_dex=dexes[0],
                        sell_dex=dexes[2],
                        amount=amount_eth,
                        amount_usd=entry_usd,
                        profit_pct=profit_pct * 100,
                        profit_amount=profit_usd / self._eth_price if self._eth_price > 0 else 0,
                        profit_usd=profit_usd,
                        tx_hash=tx_hash,
                        is_simulated=self.dry_run,
                        intermediate_token=symbol_b,
                    )
                    await self.telegram_alerts.send_trade_alert(alert)
                except Exception as tg_err:
                    logger.debug(f"Telegram alert failed: {tg_err}")

        except Exception as e:
            logger.error(f"Error logging triangular trade: {e}")

    async def _send_error_alert(self, error_type: str, details: str, cycle_key: str = None):
        """Send Telegram error alert for triangular arbitrage"""
        if not self.telegram_alerts or not self.telegram_alerts.enabled:
            return

        try:
            from .arbitrage_alerts import ArbitrageErrorAlert, ArbitrageChain

            alert = ArbitrageErrorAlert(
                chain=ArbitrageChain.TRIANGULAR,
                error_type=error_type,
                details=details,
                token_symbol=cycle_key
            )
            await self.telegram_alerts.send_error_alert(alert)
        except Exception as e:
            logger.debug(f"Failed to send triangular error alert: {e}")

    async def stop(self):
        self.is_running = False
        logger.info("🛑 Triangular Arbitrage Engine Stopped")
