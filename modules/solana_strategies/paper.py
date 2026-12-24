"""Paper swaps priced by real Jupiter quotes.

A quote already contains pool fees, routing fees and price impact for our exact
size. Added on top: the delay between deciding and landing (the quote used is
taken after it), network and priority fees, the average cost of transactions
that fail, and token-account rent on the first buy of a mint.
"""
import asyncio
import uuid
from dataclasses import dataclass

from modules.solana_strategies.jupiter_helper import JupiterHelper, SwapResult
from modules.solana_strategies.solana_rpc import BASE_FEE_LAMPORTS, SOL_MINT, TOKEN_ACCOUNT_RENT_LAMPORTS


@dataclass
class PaperCosts:
    priority_fee_lamports: int = 200_000
    failed_tx_rate: float = 0.15
    latency_s: float = 2.0

    @property
    def network_lamports(self) -> int:
        """Expected fees per landed swap, including the failed attempts before it."""
        per_tx = BASE_FEE_LAMPORTS + max(0, int(self.priority_fee_lamports))
        return int(per_tx / (1.0 - min(max(self.failed_tx_rate, 0.0), 0.9)))


async def paper_swap(
    jupiter: JupiterHelper,
    input_mint: str,
    output_mint: str,
    amount: int,
    slippage_bps: int,
    costs: PaperCosts,
    *,
    new_token_account: bool = False,
    urgent: bool = False,
) -> SwapResult:
    await asyncio.sleep(max(0.0, costs.latency_s))
    quote = await jupiter.get_quote(input_mint, output_mint, amount, slippage_bps, urgent=urgent)
    if not quote:
        return SwapResult("failed", error=jupiter.last_quote_error or "no quote")
    out = int(quote["outAmount"])
    fee = costs.network_lamports
    rent = TOKEN_ACCOUNT_RENT_LAMPORTS if new_token_account else 0
    return SwapResult(
        "confirmed",
        signature=f"DRY_RUN_{uuid.uuid4().hex[:16]}",
        out_amount=out,
        in_amount=amount,
        fee_lamports=fee,
        sol_delta_lamports=(-(amount + fee + rent) if input_mint == SOL_MINT else out - fee),
        quote=quote,
    )


@dataclass
class RoundTrip:
    """What buying and selling straight back would cost, from two real quotes."""
    error: str = ""
    tokens: int = 0
    cost_pct: float = 0.0


async def round_trip(jupiter: JupiterHelper, mint: str, lamports: int, slippage_bps: int,
                     costs: PaperCosts) -> RoundTrip:
    """Catches tokens that cannot be sold and pools whose costs eat any edge."""
    buy = await jupiter.get_quote(SOL_MINT, mint, lamports, slippage_bps)
    if not buy:
        return RoundTrip(f"buy quote: {jupiter.last_quote_error}")
    tokens = int(buy["outAmount"])
    back = await jupiter.get_quote(mint, SOL_MINT, tokens, slippage_bps)
    if not back:
        return RoundTrip(f"cannot be sold back: {jupiter.last_quote_error}")
    lost = lamports - int(back["outAmount"]) + 2 * costs.network_lamports
    return RoundTrip("", tokens, 100 * lost / lamports)
