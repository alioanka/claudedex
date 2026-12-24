# PORTFOLIO_ALLOCATOR Module

## What it does
Computes per-module capital allocation as a percentage of total book,
based on each module's rolling risk-adjusted return. Writes proposals
to `portfolio_allocations` table; operator approves via dashboard.
Never trades.

## Entry point
`modules/portfolio_allocator/main_portfolio_allocator.py` — subprocess
launched by `main.py` when `PORTFOLIO_ALLOCATOR_MODULE_ENABLED=true`. Health server on port 8107
(`PORTFOLIO_ALLOCATOR_HEALTH_PORT`).

## Key config (env, will move to DB in follow-up)
- `PORTFOLIO_ALLOCATOR_TICK_INTERVAL` — proposal cadence in seconds
  (default 3600 = hourly)
- `PORTFOLIO_ALLOCATOR_LOOKBACK_HOURS` — performance window for the
  Sharpe input (default 720 = 30 days; under 14 days nothing can be proven)
- `PORTFOLIO_TOTAL_BOOK_USD` — total capital under management
  (default 1000 — operator should set this in .env)

## Allocation method (`core/allocator.py`, pure)
1. Daily P&L per module, idle days counted as zero, annualised with sqrt(365).
2. `sharpe` = the estimate minus one standard error (Lo 2002).
3. `pct = clamp(sharpe / 2, 0, 1) * 90`, clipped to 5-40%.
4. A module without 14 days of evidence gets the 5% floor; one with a proven
   loss gets 0%.
5. Weights are absolute. Unearned capital stays in reserve (10% or more), so with
   no data at all the proposal is 7 x 5% and 65% reserve.

## Regime annotation (advisory cross-link)
Each proposal's `metrics` is annotated with `market_regime` — the latest
fresh (< 3h) `regime_snapshots` row written by the REGIME_ALLOCATOR module
(migration 118). Purely informational: the Kelly math is untouched; the
operator sees the performance lens (this module) and the regime lens
(regime_allocator) side-by-side. Fail-soft when the table is absent.

## Kill switch
- Global: `logs/.killswitch` (writes paused)
- Per-module: `logs/.pause_portfolio_allocator`

## Logs
`logs/portfolio_allocator/`

## Live-trade readiness
N/A — never trades. Proposals are advisory until approved.

## See also
- `docs/archive/PHASE4_BACKTEST_ALLOCATION_BREAKER.md`
- `migrations/020_portfolio_allocations.sql`
