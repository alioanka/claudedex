"""Addresses and cost assumptions per chain."""
from dataclasses import dataclass
from typing import Dict, Tuple

UNISWAP_V2_L2_ROUTER = '0x4752ba5dbc23f44d87826276bf6fd6b1c372ad24'

TOKEN_DECIMALS = {
    'WETH': 18, 'USDC': 6, 'USDC.e': 6, 'USDbC': 6, 'USDT': 6, 'DAI': 18, 'WBTC': 8,
    'LINK': 18, 'UNI': 18, 'AAVE': 18, 'SUSHI': 18, 'CRV': 18, 'ARB': 18, 'GMX': 18,
    'cbETH': 18, 'AERO': 18, 'DEGEN': 18,
}
STABLES = ('USDC', 'USDC.e', 'USDbC', 'USDT', 'DAI')


@dataclass(frozen=True)
class ChainConfig:
    name: str
    chain_id: int
    # Every token is arbitraged against WETH, the asset borrowed from Aave.
    tokens: Dict[str, str]
    # A venue must be a plain V2 pair factory: the receiver contract can only
    # swap through V2 routers, and prices are read from V2 reserves.
    routers: Dict[str, str]
    factories: Dict[str, str]
    # Dashboard switch per venue; a venue without one is always on.
    venue_flags: Dict[str, str]
    receiver_keys: Tuple[str, ...]
    rpc_provider: str
    rpc_env_keys: Tuple[str, ...]
    gas_limit: int                 # expected use of one flash-loan round trip
    fallback_gas_gwei: float       # only while eth_gasPrice is unavailable
    min_scan_interval_s: float
    l1_fee_eth: float = 0.0        # rollup data fee charged on top of gas
    private_relay: str = ''        # keeps broadcasts out of the public mempool
    slippage_pct: float = 0.005    # reserve drift between quote and inclusion
    flash_fee_pct: float = 0.0005  # Aave V3 premium


CHAINS = {
    'ethereum': ChainConfig(
        name='ethereum', chain_id=1,
        tokens={
            'WETH': '0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2',
            'USDC': '0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48',
            'USDT': '0xdAC17F958D2ee523a2206206994597C13D831ec7',
            'DAI': '0x6B175474E89094C44Da98b954EedeAC495271d0F',
            'WBTC': '0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599',
            'LINK': '0x514910771AF9Ca656af840dff83E8264EcF986CA',
            'UNI': '0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984',
            'AAVE': '0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9',
            'SUSHI': '0x6B3595068778DD592e39A122f4f5a5cF09C90fE2',
            'CRV': '0xD533a949740bb3306d119CC777fa900bA034cd52',
        },
        routers={
            'uniswap_v2': '0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D',
            'sushiswap': '0xd9e1cE17f2641f24aE83637ab66a2cca9C378B9F',
        },
        factories={
            'uniswap_v2': '0x5C69bEe701ef814a2B6a3EDD4B1652CB9cc5aA6f',
            'sushiswap': '0xC0AEe478e3658e2610c5F7A4A2E1777cE9e4f2Ac',
        },
        venue_flags={'uniswap_v2': 'dex_uniswap_v2', 'sushiswap': 'dex_sushiswap'},
        receiver_keys=('FLASH_LOAN_RECEIVER_CONTRACT_ETH', 'FLASH_LOAN_RECEIVER_CONTRACT'),
        rpc_provider='ETHEREUM_RPC',
        rpc_env_keys=('ETHEREUM_RPC_URL', 'WEB3_PROVIDER_URL'),
        gas_limit=450_000, fallback_gas_gwei=30, min_scan_interval_s=12, slippage_pct=0.004,
        private_relay='https://rpc.flashbots.net/fast',
    ),
    'arbitrum': ChainConfig(
        name='arbitrum', chain_id=42161,
        tokens={
            'WETH': '0x82aF49447D8a07e3bd95BD0d56f35241523fBab1',
            'USDC': '0xaf88d065e77c8cC2239327C5EDb3A432268e5831',
            'USDC.e': '0xFF970A61A04b1cA14834A43f5dE4533eBDDB5CC8',
            'USDT': '0xFd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9',
            'DAI': '0xDA10009cBd5D07dd0CeCc66161FC93D7c9000da1',
            'WBTC': '0x2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f',
            'ARB': '0x912CE59144191C1204E64559FE8253a0e49E6548',
            'GMX': '0xfc5A1A6EB076a2C7aD06eD22C90d7E710E35ad0a',
            'LINK': '0xf97f4df75117a78c1A5a0DBb814Af92458539FB4',
        },
        routers={
            'uniswap_v2': UNISWAP_V2_L2_ROUTER,
            'sushiswap': '0x1b02dA8Cb0d097eB8D57A175b88c7D8b47997506',
        },
        factories={
            'uniswap_v2': '0xf1D7CC64Fb4452F05c498126312eBE29f30Fbcf9',
            'sushiswap': '0xc35DADB65012eC5796536bD9864eD8773aBc74C4',
        },
        venue_flags={'sushiswap': 'arb_dex_sushiswap'},
        receiver_keys=('FLASH_LOAN_RECEIVER_CONTRACT_ARB',),
        rpc_provider='ARBITRUM_RPC', rpc_env_keys=('ARBITRUM_RPC_URL',),
        gas_limit=1_200_000, fallback_gas_gwei=0.1, min_scan_interval_s=5,
    ),
    'base': ChainConfig(
        name='base', chain_id=8453,
        tokens={
            'WETH': '0x4200000000000000000000000000000000000006',
            'USDC': '0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913',
            'USDbC': '0xd9aAEc86B65D86f6A7B5B1b0c42FFA531710b6CA',
            'DAI': '0x50c5725949A6F0c72E6C4a641F24049A917DB0Cb',
            'cbETH': '0x2Ae3F1Ec7F1F5012CFEab0185bfc7aa3cf0DEc22',
            'AERO': '0x940181a94A35A4569E4529A3CDfB74e38FD98631',
            'DEGEN': '0x4ed4E862860beD51a9570b96d89aF5E1B0Efefed',
        },
        routers={
            'uniswap_v2': UNISWAP_V2_L2_ROUTER,
            'sushiswap': '0x6BDED42c6DA8FBf0d2bA55B2fa120C5e0c8D7891',
            'baseswap': '0x327Df1E6de05895d2ab08513aaDD9313Fe505d86',
        },
        factories={
            'uniswap_v2': '0x8909Dc15e40173Ff4699343b6eB8132c65e18eC6',
            'sushiswap': '0x71524B4f93c58fcbF659783284E38825f0622859',
            'baseswap': '0xFDa619b6d20975be80A10332cD39b9a4b0FAa8BB',
        },
        venue_flags={'sushiswap': 'base_dex_sushiswap', 'baseswap': 'base_dex_baseswap'},
        receiver_keys=('FLASH_LOAN_RECEIVER_CONTRACT_BASE',),
        rpc_provider='BASE_RPC', rpc_env_keys=('BASE_RPC_URL',),
        gas_limit=800_000, fallback_gas_gwei=0.05, min_scan_interval_s=5, l1_fee_eth=0.00002,
    ),
}
