"""Signed-tx helpers must work across eth-account / hexbytes majors."""
from types import SimpleNamespace

import pytest
from eth_account import Account

from core.evm_compat import hex0x, raw_tx

TX = dict(to="0x" + "11" * 20, value=1, gas=21000, gasPrice=1, nonce=0, chainId=1)


def test_installed_eth_account_roundtrip():
    acct = Account.create()
    signed = acct.sign_transaction(TX)
    encoded = hex0x(raw_tx(signed))
    assert encoded.startswith("0x") and not encoded.startswith("0x0x")
    assert Account.recover_transaction(encoded) == acct.address


@pytest.mark.parametrize("attr", ["raw_transaction", "rawTransaction"])
def test_both_attribute_spellings(attr):
    assert raw_tx(SimpleNamespace(**{attr: b"\x01"})) == b"\x01"


def test_missing_raw_transaction_is_an_error():
    with pytest.raises(TypeError):
        raw_tx(SimpleNamespace())


def test_hex0x_is_idempotent():
    assert hex0x(b"\xab") == hex0x("ab") == hex0x("0xab") == "0xab"
