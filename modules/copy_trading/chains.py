"""Chain and token constants shared by the copy-trading files."""
from typing import Dict, FrozenSet

WSOL_MINT = "So11111111111111111111111111111111111111112"

SOLANA_USD_MINTS = frozenset({
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",  # USDT
    "USDH1SM1ojwWUga67PGrgFWUHibbjqMvuMaDkRJTgkX",   # USDH
    "2b1kV6DkPAnxd5ixfnxCpjxmKwqjjaYmCZfHsFu24GXo",  # PYUSD
})
# Quote-side mints: receiving one of these is the proceeds of a sell, never
# the token being bought.
STABLECOIN_MINTS = SOLANA_USD_MINTS | {WSOL_MINT}

DEFAULT_EVM_CHAIN = 'ethereum'

EVM_CHAINS: Dict[str, Dict] = {
    'ethereum': {'chain_id': 1, 'name': 'Ethereum', 'symbol': 'ETH', 'aliases': ['eth', 'mainnet']},
    'base': {'chain_id': 8453, 'name': 'Base', 'symbol': 'ETH', 'aliases': ['base']},
    'arbitrum': {'chain_id': 42161, 'name': 'Arbitrum One', 'symbol': 'ETH', 'aliases': ['arb', 'arbitrum-one']},
    'bsc': {'chain_id': 56, 'name': 'BNB Smart Chain', 'symbol': 'BNB', 'aliases': ['bnb', 'binance']},
    'polygon': {'chain_id': 137, 'name': 'Polygon', 'symbol': 'POL', 'aliases': ['matic', 'poly']},
    'optimism': {'chain_id': 10, 'name': 'Optimism', 'symbol': 'ETH', 'aliases': ['op']},
    'avalanche': {'chain_id': 43114, 'name': 'Avalanche C-Chain', 'symbol': 'AVAX', 'aliases': ['avax']},
}

WRAPPED_NATIVE: Dict[str, str] = {
    'ethereum': '0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2',
    'base': '0x4200000000000000000000000000000000000006',
    'optimism': '0x4200000000000000000000000000000000000006',
    'arbitrum': '0x82aF49447D8a07e3bd95BD0d56f35241523fBab1',
    'bsc': '0xbb4CdB9CBd36B01bD1cBaEBF2De08d9173bc095c',
    'polygon': '0x0d500B1d8E8eF31E21C99d1Db9A6444d3ADf1270',
}

EVM_USD_TOKENS: Dict[str, FrozenSet[str]] = {
    chain: frozenset(a.lower() for a in addrs) for chain, addrs in {
        'ethereum': (
            '0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48',  # USDC
            '0xdAC17F958D2ee523a2206206994597C13D831ec7',  # USDT
            '0x6B175474E89094C44Da98b954EedeAC495271d0F',  # DAI
        ),
        'base': (
            '0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913',  # USDC
        ),
        'arbitrum': (
            '0xaf88d065e77c8cC2239327C5EDb3A432268e5831',  # USDC
        ),
        'bsc': (
            '0x55d398326f99059fF775485246999027B3197955',  # USDT
            '0x8AC76a51cc950d9822D68b83fE1Ad97B32Cd580d',  # USDC
            '0xe9e7CEA3DedcA5984780Bafc599bD69ADd087D56',  # BUSD
        ),
        'polygon': (
            '0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359',  # USDC
            '0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174',  # USDC.e
            '0xc2132D05D31c914a87C6611C10748AEb04B58e8F',  # USDT
        ),
    }.items()
}
EVM_STABLECOIN_ADDRESSES = frozenset(
    {a for group in EVM_USD_TOKENS.values() for a in group}
    | {a.lower() for a in WRAPPED_NATIVE.values()}
)

# Execution venues: Uniswap-V2-compatible routers only. Chains without an entry
# are monitored but never copied.
EVM_DEX_ROUTING: Dict[str, Dict[str, str]] = {
    'ethereum': {
        'router': '0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D',  # Uniswap V2
        'wrapped_native': WRAPPED_NATIVE['ethereum'],
        'rpc_key': 'ETHEREUM_RPC',
    },
    'bsc': {
        'router': '0x10ED43C718714eb63d5aA57B78B54704E256024E',  # PancakeSwap V2
        'wrapped_native': WRAPPED_NATIVE['bsc'],
        'rpc_key': 'BSC_RPC',
    },
    'polygon': {
        'router': '0xa5E0829CaCEd8fFDD4De3c43696c57F7D7A678ff',  # QuickSwap V2
        'wrapped_native': WRAPPED_NATIVE['polygon'],
        'rpc_key': 'POLYGON_RPC',
    },
    'base': {
        'router': '0x4752ba5DBc23f44D87826276BF6Fd6b1C372aD24',  # Uniswap V2
        'wrapped_native': WRAPPED_NATIVE['base'],
        'rpc_key': 'BASE_RPC',
    },
}


def native_decimals(chain: str) -> int:
    return 9 if chain == 'solana' else 18


def native_symbol(chain: str) -> str:
    return 'SOL' if chain == 'solana' else EVM_CHAINS.get(chain, {}).get('symbol', 'ETH')
