"""
System-wide Constants for ClaudeDex Trading Bot
Centralized configuration for chains, DEXes, tokens, and trading parameters
"""

from decimal import Decimal
from enum import Enum, IntEnum

# ============= Chain Configuration =============

class Chain(IntEnum):
    """Blockchain chain IDs"""
    ETHEREUM = 1
    BSC = 56
    POLYGON = 137
    ARBITRUM = 42161
    BASE = 8453
    OPTIMISM = 10
    AVALANCHE = 43114
    # New chains (added 2025)
    FANTOM = 250
    CRONOS = 25
    PULSECHAIN = 369
    MONAD = 143


# Static fallback RPC URLs (used when Pool Engine is not available)
# Using free public RPCs that don't require API keys
_STATIC_CHAIN_RPC_URLS = {
    Chain.ETHEREUM: [
        "https://eth.llamarpc.com",
        "https://ethereum.publicnode.com",
        "https://1rpc.io/eth",
        "https://rpc.mevblocker.io",
        "https://eth.drpc.org"
    ],
    Chain.BSC: [
        "https://bsc-dataseed1.binance.org",
        "https://bsc-dataseed2.binance.org",
        "https://bsc-dataseed3.binance.org",
        "https://bsc.publicnode.com",
        "https://bsc.drpc.org"
    ],
    Chain.POLYGON: [
        "https://polygon-rpc.com",
        "https://polygon.llamarpc.com",
        "https://polygon.publicnode.com",
        "https://1rpc.io/matic",
        "https://polygon.drpc.org"
    ],
    Chain.ARBITRUM: [
        "https://arb1.arbitrum.io/rpc",
        "https://arbitrum-one.publicnode.com",
        "https://arbitrum.llamarpc.com",
        "https://1rpc.io/arb",
        "https://arbitrum.drpc.org"
    ],
    Chain.BASE: [
        "https://mainnet.base.org",
        "https://base.publicnode.com",
        "https://base.llamarpc.com",
        "https://1rpc.io/base",
        "https://base.drpc.org"
    ],
    # New chains (added 2025)
    Chain.AVALANCHE: [
        "https://api.avax.network/ext/bc/C/rpc",
        "https://avalanche.publicnode.com",
        "https://avalanche.drpc.org",
        "https://1rpc.io/avax/c"
    ],
    Chain.FANTOM: [
        "https://rpc.fantom.network",
        "https://fantom.publicnode.com",
        "https://rpc.ftm.tools",
        "https://fantom-mainnet.public.blastapi.io",
        "https://fantom.drpc.org"
    ],
    Chain.CRONOS: [
        "https://evm.cronos.org",
        "https://cronos-evm.publicnode.com",
        "https://cronos.drpc.org"
    ],
    Chain.PULSECHAIN: [
        "https://rpc.pulsechain.com",
        "https://pulsechain.publicnode.com",
        "https://rpc-pulsechain.g4mm4.io"
    ],
    Chain.MONAD: [
        "https://monad.publicnode.com",
        "https://rpc.monad.xyz"
    ]
}

# Backwards compatibility alias
CHAIN_RPC_URLS = _STATIC_CHAIN_RPC_URLS

# Chain to provider type mapping
_CHAIN_TO_PROVIDER = {
    Chain.ETHEREUM: 'ETHEREUM_RPC',
    Chain.BSC: 'BSC_RPC',
    Chain.POLYGON: 'POLYGON_RPC',
    Chain.ARBITRUM: 'ARBITRUM_RPC',
    Chain.BASE: 'BASE_RPC',
    Chain.AVALANCHE: 'AVALANCHE_RPC',
    Chain.FANTOM: 'FANTOM_RPC',
    Chain.CRONOS: 'CRONOS_RPC',
    Chain.PULSECHAIN: 'PULSECHAIN_RPC',
    Chain.MONAD: 'MONAD_RPC',
}


def get_chain_rpc_urls(chain: Chain, max_count: int = 5) -> list:
    """
    Get RPC URLs for a chain from the Pool Engine

    This function should be preferred over direct CHAIN_RPC_URLS access
    as it provides intelligent load balancing and rate limit handling.

    Args:
        chain: The blockchain chain
        max_count: Maximum number of URLs to return

    Returns:
        list: List of RPC URLs

    Example:
        from utils.constants import Chain, get_chain_rpc_urls
        eth_rpcs = get_chain_rpc_urls(Chain.ETHEREUM)
    """
    try:
        from config.rpc_provider import RPCProvider
        provider_type = _CHAIN_TO_PROVIDER.get(chain)
        if provider_type:
            urls = RPCProvider.get_rpcs_sync(provider_type, max_count)
            if urls:
                return urls
    except Exception:
        pass

    # Fallback to static URLs
    return _STATIC_CHAIN_RPC_URLS.get(chain, [])[:max_count]


def get_chain_rpc_url(chain: Chain) -> str:
    """
    Get a single RPC URL for a chain

    Args:
        chain: The blockchain chain

    Returns:
        str: Best available RPC URL
    """
    urls = get_chain_rpc_urls(chain, max_count=1)
    return urls[0] if urls else None


# ============= DEX Configuration =============

class DEX(Enum):
    """Supported decentralized exchanges"""
    UNISWAP_V2 = "uniswap_v2"
    UNISWAP_V3 = "uniswap_v3"
    PANCAKESWAP = "pancakeswap"
    SUSHISWAP = "sushiswap"
    QUICKSWAP = "quickswap"
    TRADER_JOE = "trader_joe"
    TOXISOL = "toxisol"

DEX_ROUTERS = {
    DEX.UNISWAP_V2: {
        Chain.ETHEREUM: "0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D"
    },
    DEX.UNISWAP_V3: {
        Chain.ETHEREUM: "0xE592427A0AEce92De3Edee1F18E0157C05861564",
        Chain.POLYGON: "0xE592427A0AEce92De3Edee1F18E0157C05861564",
        Chain.ARBITRUM: "0xE592427A0AEce92De3Edee1F18E0157C05861564"
    },
    DEX.PANCAKESWAP: {
        Chain.BSC: "0x10ED43C718714eb63d5aA57B78B54704E256024E"
    },
    DEX.SUSHISWAP: {
        Chain.ETHEREUM: "0xd9e1cE17f2641f24aE83637ab66a2cca9C378B9F",
        Chain.POLYGON: "0x1b02dA8Cb0d097eB8D57A175b88c7D8b47997506"
    }
}


# ============= Trading Parameters =============

class TradingMode(Enum):
    """Trading modes"""
    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"
    CUSTOM = "custom"

# Risk Management Defaults
RISK_PARAMETERS = {
    TradingMode.CONSERVATIVE: {
        "max_position_size": Decimal("0.02"),  # 2% of portfolio
        "stop_loss": Decimal("0.03"),  # 3%
        "take_profit": Decimal("0.05"),  # 5%
        "max_slippage": Decimal("0.01"),  # 1%
        "max_gas_price": 50,  # gwei
        "min_liquidity": 100000,  # USD
        "max_positions": 3
    },
    TradingMode.BALANCED: {
        "max_position_size": Decimal("0.05"),  # 5% of portfolio
        "stop_loss": Decimal("0.05"),  # 5%
        "take_profit": Decimal("0.10"),  # 10%
        "max_slippage": Decimal("0.02"),  # 2%
        "max_gas_price": 100,  # gwei
        "min_liquidity": 50000,  # USD
        "max_positions": 5
    },
    TradingMode.AGGRESSIVE: {
        "max_position_size": Decimal("0.10"),  # 10% of portfolio
        "stop_loss": Decimal("0.10"),  # 10%
        "take_profit": Decimal("0.25"),  # 25%
        "max_slippage": Decimal("0.03"),  # 3%
        "max_gas_price": 200,  # gwei
        "min_liquidity": 25000,  # USD
        "max_positions": 10
    }
}

# Position Limits
MAX_POSITION_SIZE_PERCENT = Decimal("0.10")  # 10% max per position

# Stop Loss & Take Profit
DEFAULT_STOP_LOSS = Decimal("0.05")  # 5%

# Slippage & Gas
DEFAULT_SLIPPAGE = Decimal("0.02")  # 2%
MAX_SLIPPAGE = Decimal("0.05")  # 5%

# ============= Trading Signals =============

class SignalStrength(Enum):
    """Trading signal strength levels"""
    VERY_WEAK = 1
    WEAK = 2
    NEUTRAL = 3
    STRONG = 4
    VERY_STRONG = 5

SIGNAL_THRESHOLDS = {
    SignalStrength.VERY_WEAK: 0.2,
    SignalStrength.WEAK: 0.4,
    SignalStrength.NEUTRAL: 0.6,
    SignalStrength.STRONG: 0.8,
    SignalStrength.VERY_STRONG: 0.9
}

# ============= Order Types =============

class OrderType(Enum):
    """Order types"""
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TRAILING_STOP = "trailing_stop"
    TWAP = "twap"  # Time-weighted average price
    VWAP = "vwap"  # Volume-weighted average price

class OrderStatus(Enum):
    """Order status states"""
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    FAILED = "failed"
    EXPIRED = "expired"
