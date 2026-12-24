"""Capital checks every LIVE entry passes before it is broadcast."""
from decimal import Decimal

import pytest

from core.risk_manager import RiskManager, RiskScore, TradingOpportunity


def manager(balance=1000.0, **config):
    return RiskManager({"max_position_size_pct": 10, "max_position_size_usd": 80, **config},
                       balance_provider=lambda: balance)


@pytest.mark.parametrize("amount", [0, -5, float("nan"), float("inf")])
async def test_nonsense_sizes_are_rejected(amount):
    ok, _ = await manager().validate_capital(amount)
    assert not ok


async def test_size_cap_and_unknown_balance_fail_closed():
    assert (await manager().validate_capital(50))[0]
    assert not (await manager().validate_capital(101))[0]
    assert not (await manager(balance=0).validate_capital(1))[0]

    def broken():
        raise RuntimeError("rpc down")

    rm = manager()
    rm.set_balance_provider(broken)
    assert not (await rm.validate_capital(1))[0]


async def test_allocation_guard_can_veto():
    class Guard:
        async def check(self, module, amount):
            return False, "budget used"

    rm = manager()
    rm.set_allocation_guard(Guard(), "dex")
    ok, reason = await rm.validate_capital(10)
    assert not ok and "budget used" in reason


def token(risk):
    return TradingOpportunity(
        token_address="0x" + "1" * 40, chain="ethereum", price=1.0, liquidity=1e5,
        risk_score=RiskScore(*[risk] * 8, liquidity_locked=True))


async def test_position_size_never_exceeds_a_cap():
    assert await manager(balance=10_000.0).calculate_position_size(token(0.1)) == Decimal("80")
    assert await manager(balance=100.0).calculate_position_size(token(0.1)) == Decimal("10")
    assert await manager(balance=0).calculate_position_size(token(0.1)) == 0
    assert await manager().calculate_position_size(token(1.0)) == 0
