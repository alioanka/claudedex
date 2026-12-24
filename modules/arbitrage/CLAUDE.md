# Arbitrage

Spatial arbitrage between Uniswap-V2 style pools, one engine per chain
(ethereum on, arbitrum / base / solana off by default). Paper by default.

**Expected edge: about zero.** Two V2 swaps cost ~60 bps in LP fees, plus 5 bps
Aave premium, gas and slippage. Production measured a median of about -97 bps on
Ethereum. Judge it by the hourly `SPREAD DISTRIBUTION` log line and by
`best_margin_bps` in `arbitrage_runtime_stats`, not by paper trades, which assume
that nobody else takes the gap first.

## Files
- `main_arbitrage.py`: supervisor. Reloads settings every 60 s, starts, stops and
  restarts engines, `/health` + `/status` on `ARBITRAGE_HEALTH_PORT` (8084).
- `arbitrage_engine.py`: scan, costing, paper records, live journal and settlement.
- `v2_quotes.py`: all reserves in one Multicall3 `eth_call`; exact maths; optimal size.
- `flash_loan.py`: sends `executeArbitrageWithMinProfit` on `contracts/FlashLoanArbitrage.sol`.
- `evm_rpc.py`: async JSON-RPC over the endpoint pool. `chain_config.py`: addresses.
- `solana_engine.py`: observes Jupiter round trips. No live path.

Triangular arbitrage was removed: the receiver contract cannot execute a
three-leg route, so it only ever produced paper profit.

## Scanning
- A venue is used only if `router.factory()` is the factory its prices come from.
- Pools under `min_pool_tvl_usd_<chain>` are ignored; gaps over
  `upper_spread_cap_bps_<chain>` are treated as broken pools.
- ETH price comes from the deepest stablecoin pool in the same read.
- Every block or `scan_interval`; once a minute after 30 min far from break-even.
- One paper trade per gap, however long it stays open.

## Going live
Needs all of: `dry_run=false`, `shadow_mode=false`, `live_execution_enabled=true`,
`use_flash_loans` not false, no kill switch or pause, `PRIVATE_KEY`, a receiver
(`FLASH_LOAN_RECEIVER_CONTRACT_{ETH,ARB,BASE}`) deployed from the CURRENT contract,
RiskManager approval, `gas_budget_usd_per_hour`, `max_daily_trades`, `max_gas_price`.
- The money at risk is gas: the contract reverts below a minimum profit of 1.2x gas.
- `eth_estimateGas` runs the full trade first; a revert means nothing is sent.
- Ethereum goes through a private relay only.
- The row is written `pending` before the broadcast and settled from the receipt:
  `closed` (event profit minus gas), `failed` (gas lost), `dropped`. A pending row
  blocks the next trade and is picked up after a restart.
- Profit stays in the contract until `withdrawToken`.

Slippage per route is learned from live fills only (`arb_realized_slippage`).
Logs: `logs/arbitrage/`. Pause: `logs/.pause_arbitrage`.
