# Copy trading

Mirrors swaps of approved leader wallets on Solana and EVM. Entry point
`main_copy.py`; `/health` (503 when the loop stalls) and `/status` on
`COPYTRADING_HEALTH_PORT` (8088). Real orders need `DRY_RUN` (or `COPY_TRADING_DRY_RUN`)
= false AND `copytrading_config.dry_run` = false; both are read at start.

No evidence of edge yet: production copied nothing for months (dead leaders, one
exhausted Helius account, and defects that stopped every live copy). Shadow
simulation and paper copies now produce the numbers to judge it by.

## Files
| File | Role |
|---|---|
| `copy_engine.py` | Loop: poll leaders, mirror, settle, exits, housekeeping jobs |
| `leader_tx.py` | What a leader's transaction bought or sold, from balance changes |
| `executor.py` | Quotes and sends (Jupiter, Uniswap V2 routers); the only signing code |
| `positions.py` | `copytrading_trades` store |
| `copy_settings.py` | Every setting with default and bounds |
| `pricing.py`, `solana_rpc.py`, `chains.py` | Prices, RPC, addresses |
| `discovery_v3.py`, `wallet_discovery.py` | Candidate leaders |
| `shadow_simulator.py` | Paper equity per candidate |
| `leader_scorer.py`, `slippage_tracker.py`, `exposure_aggregator.py` | Score and sizing, slippage, cross-module exposure |

## Entries
Leaders come from `target_wallets`. Solana is polled by `getSignaturesForAddress`,
EVM through Etherscan V2; idle leaders every 10 minutes. A buy is copied only if it
is fresh (`copy_max_signal_age_s`, never below one poll cycle), was not seen before,
and passes cooldown, position caps, leader probation, exposure cap, entry premium
(`copy_max_entry_premium_pct`) and, live, token safety and `RiskManager.validate_trade`.
An unknown price skips the entry; nothing is guessed.

## Exits
No gate, pause or cap blocks an exit. Only `DRY_RUN` and the kill switch stop a real
sell: the position then stays open and waits, it is never closed on paper.
- Triggers: leader sells (same fraction), leader no longer holds the token
  (`copy_reconcile_minutes`), `copy_stop_loss_pct` (two readings), `copy_max_hold_hours`,
  dashboard close.
- The intent is stored in `metadata.exit` and retried with backoff until filled.
- Minimum output is always above zero. Slippage widens per attempt: Solana 3% to 50%,
  EVM up to 49%.
- Only the quantity bought is sold; the wallet may hold more of the same token.
- A transaction unseen for 3 minutes (Solana) or 30 minutes (EVM) is dead and the exit is
  sent again. A full leader sell also closes a buy that is still `pending`.
- Every minute an open real position stores `unrealized_usd` and `marked_at` in its metadata;
  capital_guard needs them.
- The hash of every order is stored before the broadcast. A buy whose hash cannot be stored is
  not sent; a sale is sent anyway. An order whose answer was lost is looked up, not repeated.
- Positions are read from the database, so no exit runs while it is down.
- Gas of reverted attempts is charged to the position. Partial sells split the row.

## Rows
`status`: `pending` (written before the broadcast), `open`, `closed`, `failed`.
Rows with `metadata.excluded=true` are kept for audit and never scored.

## Leaders
- Score shrinks towards neutral (0.40) for small samples; Kelly uses the leader's own
  shrunk payoff ratio. Failing leaders go on probation.
- Discovery runs on a schedule kept in the database and needs operator approval to
  promote a wallet unless auto-promotion is switched on. Auto-promotion counts only
  shadow results after the wallet was first seen.

Settings: `config_type='copytrading_config'`. Pause: `logs/.pause_copy_trading`.
Logs: `logs/copy_trading/`. Keys: `HELIUS_API_KEY*`, `ETHERSCAN_API_KEY*`.
