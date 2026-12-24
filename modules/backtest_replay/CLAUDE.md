# BACKTEST_REPLAY Module

## What it does
Replays historical trades + orchestrator recommendations under a
chosen "what if I'd done X" strategy, returns counterfactual P&L per
module. Pure compute — never broadcasts, never modifies live state.

## Entry point
**No subprocess.** The replay engine is invoked synchronously via
the dashboard's `POST /api/backtest/replay` handler, which calls
`core.replay_engine.run_replay()`.

## Key inputs
- `start_ts` / `end_ts` — date range to replay (default: last 30 days)
- `strategy` — `approve_all` / `approve_on_confidence` / `never_approve`
- `confidence_threshold` — only used when strategy=approve_on_confidence
- `modules` — optional filter (default: all enabled modules)
- `strategy_params.live_haircut_usd_per_trade` — flat live-cost estimate (default
  0.5 USD) taken off PAPER trades that fall inside a simulated live interval.
  Trades that were really live already paid their costs. Set 0 for no haircut.

An unknown module name raises `ValueError`.

## Key outputs
Per module:
- `counterfactual_pnl_usd` — what would have happened with the strategy
- `actual_pnl_usd` — what actually happened (DRY_RUN sim or live, whichever)
- `n_recs_seen` — how many recommendations the orchestrator emitted
- `n_recs_approved` — how many the strategy would have approved
- `max_drawdown_usd` / `max_drawdown_pct` — worst peak-to-trough fall
- `sharpe` — per-trade Sharpe over the window

Not modelled: latency, partial fills, market impact, walk-forward splits. The
replay shows what the recorded trades would have done, not what a strategy will earn.

## Kill switch
N/A — this module never writes anything destructive. The endpoint is
read-only over `*_trades` + `orchestrator_recommendations`.

## Logs
Inline via the dashboard logger. No separate log dir.

## Live-trade readiness
N/A — never trades.

## See also
- `docs/archive/PHASE4_BACKTEST_ALLOCATION_BREAKER.md`
