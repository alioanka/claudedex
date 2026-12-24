# ORCHESTRATOR_AI Module

## What it does
Reads each trading module's recent DRY_RUN performance + market state,
computes a per-module score, and writes recommendations to the
`orchestrator_recommendations` DB table. The dashboard surfaces pending
recommendations; the operator approves each one explicitly. Approval
flips the corresponding `config_settings.<module>_config.dry_run` row
(or `_MODULE_ENABLED` env).

## Entry point
`modules/orchestrator_ai/main_orchestrator_ai.py`. Health server on port 8106
(`ORCHESTRATOR_AI_HEALTH_PORT`). Engine: `core/orchestrator_engine.py`. Scoring:
`core/performance_scorer.py`. Market state: `core/market_state.py` (BTC and ETH
24h change from CoinGecko, cached for 5 minutes).

## Settings (environment, read at startup)
- `ORCHESTRATOR_TICK_INTERVAL` — seconds between ticks (300)
- `ORCHESTRATOR_LOOKBACK_HOURS` — window for the displayed trade counts (24)
- `ORCHESTRATOR_MIN_TRADES_FOR_SCORE` — fewer closed trades than this gives a
  `hold` with the reason, not silence (5)
- `ORCHESTRATOR_REC_TTL_MINUTES` — older pending recommendations are superseded (60)

## One tick (`orchestrator_engine.run_tick`)
1. Circuit breaker (below). It also runs while this module is paused or the kill switch is set.
2. Expire pending recommendations older than the TTL.
3. For each module in `_MODULE_QUERIES`: read its trades, score, and write
   exactly one current recommendation. Too little data gives `hold` with a reason.

`_MODULE_QUERIES`, `trade_filter`, `daily_pnls` and `EXCLUDED_ROW_FILTER` are the
shared schema API of all meta layers. Windows use EXIT time, and rows tagged
`metadata.excluded` never count.

Evidence rules (`core/performance_scorer.py`):
- `to_live` needs 100+ paper trades over 14+ active days and a daily-P&L
  t-statistic of 2.5 or more. The bar is above 2 because seven modules are
  tested on every tick. It is still paper evidence, and the reason says so.
- `to_dry` is decided from LIVE P&L only.

## Circuit breaker (`core/circuit_breaker.py`)
Realised LIVE loss over 24h past `daily_loss_breaker_pct` (default 5% of the
approved allocation, or of $1000) writes `logs/.pause_<module>` and a
`circuit_breaker_events` row. It pauses rather than switching to DRY_RUN,
because a module restarted in DRY_RUN stops managing its open live positions.
An existing pause is never overwritten. After a trip the loss counter restarts,
so a resumed module gets a fresh allowance. **The breaker only runs while
`ORCHESTRATOR_AI_MODULE_ENABLED=true` (default false): enable it before going live.**

It holds no positions, places no trades and has no wallet: there is nothing to close.

## Kill switch
- Global: `logs/.killswitch` (written by `scripts/emergency_stop.py` or
  `/api/bot/emergency-exit`).
- Per-module: `logs/.pause_orchestrator_ai`.
- Effect: poller stops emitting new recommendations; existing rows
  remain in the table for operator audit.

## Logs
`logs/orchestrator_ai/` — main, errors (rotating handler).

## See also
- `docs/PHASE3_LIVE_READINESS.md` — roadmap doc
- `migrations/018_orchestrator_recommendations.sql` — table schema
