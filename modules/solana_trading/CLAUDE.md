# SOLANA Module
Solana spot trading through Jupiter: 15-minute momentum on listed tokens (`jupiter`) and newly promoted pump.fun tokens (`pumpfun`). Drift was removed (protocol halted after the April 2026 exploit; the strategy never opened a trade).

## Files
- `main_solana.py` - entry point (`SOLANA_MODULE_ENABLED=true`), health/control server on `SOLANA_HEALTH_PORT` (8082). It binds to 127.0.0.1 because it can sell positions and has no authentication; `SOLANA_HEALTH_HOST` overrides.
- `core/solana_engine.py` - loops, entries, exits, persistence. `core/exits.py` - exit rules. `core/market_data.py` - prices, pump.fun candidates. `core/safety_engine.py` - exit slippage, retry pacing, entry breaker. `core/price_validator.py` - rejects unconfirmed price jumps.
- `config/solana_config_manager.py` - settings and defaults, reloaded every 60 s. For a key stored under several config types, the owning type wins.
- `modules/solana_strategies/` - shared RPC client, Jupiter client, paper fills, RugCheck.

## Rules
- LIVE entries need `DRY_RUN`/`SOLANA_DRY_RUN` = false AND `solana_config.dry_run` = false (both read at start) AND `<strategy>_live_enabled=true` (default false), a known wallet balance, `core.live_gate.entries_allowed` (capital_guard running, no freeze, no negative edge verdict) and `RiskManager.validate_trade` (USD). Any error rejects.
- Every entry needs a buy quote and a sell-back quote: rejected above `<strategy>_max_round_trip_pct` or half the take profit, or when the fill is over 15 % from the market price.
- pump.fun tokens with a freeze authority, transfer fee or hook, or permanent delegate, or with RugCheck danger flags, are refused.
- Positions are checked every `solana_monitor_interval_s` (5 s) with one batched price request, in a loop separate from scanning.
- Failed exits retry with backoff and rising slippage. The signature of a real swap is stored before it is sent (`metadata.pending`) and an unknown fate is resolved, never re-sent.
- A REAL position is never closed on paper. DRY_RUN and the kill switch block real sells (it stays open, WARN every 5 min); a pause blocks entries only. `/close-*` answers 409 when a sale did not happen.
- A restart keeps positions; they are restored from `solana_positions`.
- Daily limit is the smaller of `daily_loss_limit` and `solana_max_drawdown_pct` of `capital`.

## Accounting
PnL is SOL out minus SOL in: pool fees, impact, network and priority fees, rent. Paper fills are Jupiter quotes for the exact size taken `solana_paper_latency_s` after the decision, plus the expected cost of failed transactions. Win/loss counts positions, not partial sales.

## Wallet
Key: `SOLANA_MODULE_PRIVATE_KEY` (JSON array, base58 or hex). In DRY_RUN it is only used to show the public address. Jupiter: `JUPITER_API_KEY` selects `api.jup.ag`, otherwise `lite-api.jup.ag`; the client switches host when one is retired.

## Settings without effect
`pumpfun_max_age`, `solana_late_confirm_window_s`, everything under `solana_drift`. `pumpfun_partial_exit_pct` applies to tiers 3 and 4 only.

## Logs
`logs/solana_trading/`: `solana_trading.log`, `solana_errors.log`, `solana_trades.log` (JSON lines).

## Edge
None shown. Production paper trading 2026-07-07..09 (754 closes, booked WITHOUT fees): jupiter 194 trades, -1.20 SOL, average win +1.3 %, average loss -9.5 %; pumpfun 560 rows, -0.09 SOL gross with about 2.5 % round-trip fees still to subtract. Judge by rows with `metadata.accounting = 'sol_flows'`.
