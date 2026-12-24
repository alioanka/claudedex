#!/usr/bin/env python3
"""Send native coin (ETH, BNB, ...) from the bot's EVM wallet to a safe wallet.

    python scripts/withdraw_funds.py --to 0x... --amount 0.5|all [--rpc URL] [--confirm]

Without --confirm nothing is sent. Uses ETH_RPC_URL unless --rpc is given.
"""
import argparse
import asyncio
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eth_account import Account
from dotenv import load_dotenv
from web3 import Web3

from core.evm_compat import hex0x, raw_tx

GAS_LIMIT = 21_000


def plan_transfer(balance: int, gas_price: int, amount: str) -> int:
    """Wei to send. Raises ValueError when the balance cannot cover it plus gas."""
    fee = GAS_LIMIT * gas_price
    if amount.lower() == "all":
        value = balance - fee
    else:
        try:
            value = int(Decimal(amount) * 10**18)
        except InvalidOperation:
            raise ValueError(f"invalid amount: {amount}") from None
    if value <= 0:
        raise ValueError("nothing to send after gas")
    if value + fee > balance:
        raise ValueError("balance does not cover amount plus gas")
    return value


async def load_private_key() -> str:
    """Same lookup as the trading modules: encrypted DB row, then environment."""
    import asyncpg

    from core.db_maintenance import db_connect_kwargs
    from security.secrets_manager import secrets
    pool = None
    try:
        pool = await asyncpg.create_pool(**db_connect_kwargs(), min_size=1, max_size=2, timeout=10)
        secrets.initialize(pool)
        for name in ("EVM_PRIVATE_KEY", "PRIVATE_KEY"):
            key = await secrets.get_async(name)
            if key:
                return key
    except (OSError, asyncpg.PostgresError, asyncio.TimeoutError) as e:
        print(f"Database unavailable ({type(e).__name__}), trying the environment", file=sys.stderr)
    finally:
        if pool is not None:
            await pool.close()
    return os.getenv("WALLET_PRIVATE_KEY") or os.getenv("PRIVATE_KEY") or ""


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--to", required=True, help="destination address")
    parser.add_argument("--amount", required=True, help="amount in native coin, or 'all'")
    parser.add_argument("--rpc", default=os.getenv("ETH_RPC_URL"))
    parser.add_argument("--confirm", action="store_true", help="actually send")
    args = parser.parse_args()

    if not Web3.is_address(args.to):
        parser.error("invalid destination address")
    if not args.rpc:
        parser.error("no RPC: set ETH_RPC_URL or pass --rpc")
    to_address = Web3.to_checksum_address(args.to)

    w3 = Web3(Web3.HTTPProvider(args.rpc, request_kwargs={"timeout": 20}))
    if not w3.is_connected():
        print("Cannot connect to the RPC", file=sys.stderr)
        return 1
    key = asyncio.run(load_private_key())
    if not key:
        print("No wallet key found", file=sys.stderr)
        return 1
    account = Account.from_key(key)

    balance = w3.eth.get_balance(account.address)
    # A legacy price at 1.2x the current one still confirms if the base fee moves up a block.
    gas_price = w3.eth.gas_price * 12 // 10
    try:
        value = plan_transfer(balance, gas_price, args.amount)
    except ValueError as e:
        print(f"Error: {e} (balance {Web3.from_wei(balance, 'ether')})", file=sys.stderr)
        return 1

    print(f"Chain ID: {w3.eth.chain_id}")
    print(f"From:     {account.address}")
    print(f"To:       {to_address}")
    print(f"Amount:   {Web3.from_wei(value, 'ether')}")
    print(f"Max gas:  {Web3.from_wei(GAS_LIMIT * gas_price, 'ether')}")
    if not args.confirm:
        print("Nothing sent. Add --confirm to send.")
        return 0

    signed = account.sign_transaction({
        "nonce": w3.eth.get_transaction_count(account.address),
        "to": to_address,
        "value": value,
        "gas": GAS_LIMIT,
        "gasPrice": gas_price,
        "chainId": w3.eth.chain_id,
    })
    tx_hash = w3.eth.send_raw_transaction(raw_tx(signed))
    print(f"Sent: {hex0x(tx_hash)}")
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash, timeout=300)
    print("Confirmed" if receipt["status"] == 1 else "REVERTED", f"in block {receipt['blockNumber']}")
    return 0 if receipt["status"] == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
