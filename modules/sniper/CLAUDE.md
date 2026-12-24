# SNIPER Module
Buys freshly listed Solana tokens that pass the safety gates, and manages the exits. Solana only; the EVM path was removed (off by default, fabricated paper fills, no working live sell).

## Files
- `main_sniper.py` - entry point (`SNIPER_MODULE_ENABLED=true`). LIVE needs `DRY_RUN`/`SNIPER_DRY_RUN` = false AND `sniper_config.dry_run` = false AND `sniper_live_enabled` = true. Refuses LIVE with `safety_check_enabled=false` or `test_mode=true`.
- `core/solana_listener.py` - polls the low-traffic account every pool creation touches (`SNIPER_POLL_INTERVAL`, default 20 s) and decodes the creating instruction. `SNIPER_AMM_SOURCES`: `pump_fun` (graduation to PumpSwap), `raydium_v4`, `raydium_cpmm`. No websocket: entries wait for `sniper_min_token_age_seconds` anyway.
- `core/token_safety.py` - pure gates over DexScreener, the mint account and RugCheck.
- `core/sniper_engine.py` - watchlist, entries, exits, persistence. `DEFAULTS` lists every setting it reads; settings reload every 60 s.
- Shared: `modules/solana_strategies/` (RPC, Jupiter, paper fills, RugCheck), `solana_trading/core/{market_data,safety_engine}.py`.

## Rules
- A token is screened from age 180 s, again after 1, 2, 4, 8, 15 minutes, and dropped after an hour. Contract problems are final. Missing safety data rejects (counter `safety_unavailable`).
- Entry needs a buy quote, a sell-back quote, total round trip <= `sniper_max_round_trip_pct`, and a fill within 15 % of the market price. One attempt per token.
- LIVE entries also need a known wallet balance, `core.live_gate.entries_allowed` (capital_guard running, no freeze, no negative edge verdict) and `RiskManager.validate_trade` (USD). Any error rejects.
- Exits: time stop, liquidity below 40 % of entry, take profit, one partial take then trailing stop, stop loss. Every price exit is confirmed with a sell quote first, so a price spike sells nothing.
- Failed exits retry with backoff and rising slippage. A swap with unknown fate is stored in `metadata.pending` and resolved by signature; it is never sent twice.
- A REAL position is never closed on paper. DRY_RUN and the kill switch block real sells (position stays open, WARN every 5 min); a pause blocks entries only.
- Dashboard close: `logs/.close_sniper_<trade_id>` flag, removed when taken.

## Accounting
Cost and proceeds are SOL flows: pool fees, impact, network and priority fees, token-account rent (0.002 SOL, 4 % of a 0.05 SOL position; it is not reclaimed). Paper fills are Jupiter quotes taken `sniper_paper_latency_s` after the decision plus the expected cost of failed transactions. `profit_loss` is USD, `metadata.pnl_sol` is SOL. A partial sale adds a closed `snipe_pt_*` row and shrinks the open row. Rows from before quote-based fills are closed as `VOIDED` with `metadata.excluded`.

## Settings without effect
`max_buy_tax`, `max_sell_tax` (any transfer fee rejects), `chain`, `evm_*`, `sniper_evm_enabled`, `sniper_use_dex_risk_manager`, `sniper_phantom_price_threshold`, `sniper_confirm_timeout_secs`, `sniper_fail_closed_missing_bsr`, `sniper_reconcile_on_start`, `daily_loss_breaker_pct`.

## Observability
`logs/sniper/{sniper,sniper_errors}.log`; one summary line every 5 min with rejection counts and the median buy/sell ratio seen. `sniper_runtime_stats` refreshed every 60 s (counters are totals since start; `listener_status`, `entries_blocked_by`). No health server.

## Edge
None shown. Production 2026-07-07..09: about 89k "pools" (nearly all swaps), 0 passed, 0 trades. Judge by fresh DRY_RUN rows only.
