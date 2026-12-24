"""eth-account / hexbytes version compatibility for signed transactions.

The image installs web3 6.x first (eth-account 0.10, hexbytes 0.3) and then
py-clob-client, which pulls in eth-account >= 0.13 and hexbytes >= 1. Two
things changed across that boundary:

* ``SignedTransaction.rawTransaction`` was renamed ``raw_transaction``. The old
  spelling raises AttributeError, i.e. every live EVM broadcast fails at the
  very last step (after an approval may already have been sent).
* ``HexBytes.hex()`` no longer includes the ``0x`` prefix, so bundle payloads
  are rejected by relays and stored tx hashes cannot be looked up.

Use these helpers instead of touching either attribute directly.
"""
from typing import Any


def raw_tx(signed: Any) -> bytes:
    """Return the raw signed transaction bytes for any eth-account version."""
    raw = getattr(signed, "raw_transaction", None)
    if raw is None:
        raw = getattr(signed, "rawTransaction", None)
    if raw is None:
        raise TypeError(f"{type(signed).__name__} carries no raw transaction")
    return raw


def hex0x(value: Any) -> str:
    """Return ``value`` as a hex string that always carries the 0x prefix."""
    text = value if isinstance(value, str) else bytes(value).hex()
    return text if text.startswith("0x") else "0x" + text


def refused_by_node(error: Exception) -> bool:
    """True only when a node answered a broadcast with a refusal. After a
    timeout, a garbled answer or "already known" the transaction may be out."""
    response = getattr(error, "response", None)
    if response is not None and 400 <= getattr(response, "status_code", 0) < 500:
        return True
    # web3 7 raises Web3RPCError(rpc_response=...), web3 6 ValueError({...}).
    answered = bool(getattr(error, "rpc_response", None)) or (
        type(error) is ValueError and bool(error.args) and isinstance(error.args[0], (dict, str)))
    return answered and "already known" not in str(error).lower()
