# POLYMARKET Module

## What it does
Prediction markets on Polymarket (Polygon). Every `poll_interval_s` it reads the
busiest markets from the keyless Gamma API and:
1. **YES+NO pair arb** (`risk_free_arb`): both sides at live CLOB asks
   (`POST /books`), walking depth, taker fees included, for less than $1. The
   two books mirror each other, so an edge exists only for moments.
2. **Neg-risk baskets** (`neg_risk_no_basket`, `neg_risk_yes_basket`): in an
   event where at most one outcome wins, k NO shares pay at least k - 1. YES
   baskets only when the event is explicitly not augmented. Record-only, never live.
3. **Momentum / new market**: advice only, never traded.

Each cycle logs `arb scan: N books, best pair edge X bps, best basket edge Y bps,
need Z` so "no trades" can be told apart from "not working".

Trades are recorded once per open mispricing (`is_simulated=true`) and settled
hourly from Gamma resolutions into `realized_pnl_usd` / `settled_at` (mig 163);
shares of a lone leg that were sold back count at their sale price.

**Signal scorecard** (`polymarket_signal_outcomes`): 1h/6h/24h marks taken only
from a price inside 15 minutes after the horizon, or the payout if the market
resolved; otherwise NULL. `fwd_return_*` is mid to mid. Judge edge by
`net_return_*` (ask in, bid out, fees).

Fees: `shares * rate * (p*(1-p))^exponent`, from the market's `feeSchedule`. A
fee-charging market without a schedule is charged the highest published rate.

## Entry point
`modules/polymarket/main_polymarket.py` — launched as a subprocess by `main.py`
when `POLYMARKET_MODULE_ENABLED=true` (default **false**). Health server on port
8089 (env override: `POLYMARKET_HEALTH_PORT`).

## Dashboard
`/polymarket/dashboard` (gate-chain card + tiles + signals/hour + sim-PnL),
`/polymarket/markets` (snapshot catalog + per-market YES/NO history chart),
`/polymarket/signals` (stream + outcome columns + edge-over-time),
`/polymarket/positions` (net live exposure, honest shadow banner),
`/polymarket/performance` (expected-PnL curve + outcome-horizon scorecard),
plus the existing `/config/polymarket_config` editor. JSON under
`/api/polymarket/*` in `monitoring/enhanced_dashboard.py` — all read-only and
fail-soft. Operator guide: `docs/POLYMARKET_GUIDE.md`.

## LIVE-execution gate (all required before any real CLOB order)
`module_dry_run` is false only when both the environment (`POLYMARKET_DRY_RUN` or
`DRY_RUN`) and `polymarket_config.dry_run`, if that row exists, say so.
```
shadow_mode == false
AND live_execution_enabled == true
AND not core.dry_run.should_skip_live(module_dry_run, module='polymarket')
AND the built-in Polymarket risk gate passes
AND core.live_gate and core.allocation_guard allow it
AND the intent could be stored as a `live_pending` row
```
The risk gate: per-market notional cap (`max_market_exposure_usd`), total
exposure cap (`max_total_exposure_usd`), max open markets
(`max_open_markets`) — all fail-closed. Any gate failing → the trade is
recorded simulated with a `skip_reason`; no order is placed.

## Live path (executor.py)
- YES then NO, FOK, equal shares, limit = worst ask the sizing used, rounded to
  the market tick. A POST that times out counts as possibly filled.
- The pair is stored as `live_pending` before the first order and that row is removed once the
  outcome is recorded. One left by a crash counts as exposure and is reported at every start:
  check the wallet, then delete it.
- Second leg fails: record `live_leg2_failed`, sell leg 1 back (FAK, down to 90%
  of the best bid): `live_unwound` or `live_unwind_failed` (operator action).
  The loss is booked at the reported fills, else at the worst price the order allowed.
- Second leg unknown (timeout): keep leg 1, sell nothing; a `live_pending` row with both legs
  reserves the full cost until the operator has checked the wallet.
- Client: `py-clob-client-v2` (the V1 client cannot trade since the 2026-04 CLOB
  upgrade), run in threads. Missing package or key: `clob_client_unavailable`.
- Startup: lists resting orders, rebuilds exposure from unsettled ledger rows.
- Redeeming resolved positions on-chain is manual.

## Key config (DB-backed, config_type='polymarket_config'; migs 101 + 137)
| Key | Default | What it does |
|---|---|---|
| `shadow_mode` | true | Record-only; never reach the live order path |
| `live_execution_enabled` | false | Explicit LIVE opt-in (fail-safe off) |
| `gamma_base_url` | https://gamma-api.polymarket.com | Read-only market data (no key) |
| `gamma_max_requests_per_minute` | 30 | Client-side Gamma rate cap |
| `clob_base_url` | https://clob.polymarket.com | Live order API (py-clob-client-v2) |
| `chain_id` | 137 | Polygon PoS |
| `usdc_address` / `ctf_address` / `ctf_exchange_address` | (Polygon) | Operator-verifiable contracts |
| `poll_interval_s` | 60 | Cycle cadence |
| `max_markets_per_poll` | 200 | Markets pulled per cycle |
| `category_filter` | (empty) | Optional category allowlist |
| `max_position_size_usd` | 50 | Per-trade notional cap |
| `min_arb_edge_bps` | 100 | Risk-free arb floor (after buffer) |
| `fee_gas_buffer_bps` | 100 | Safety haircut on top of the explicit taker fees |
| `neg_risk_scan_events` | 50 | Multi-outcome events scanned per cycle, 0 = off (mig 163) |
| `arb_min_liquidity_usd` | 1000 | Arb book-honesty liquidity floor (mig 137) |
| `arb_max_edge_bps` | 500 | Stale-book cap: gross edge above = rejected (mig 137) |
| `momentum_min_liquidity_usd` | 10000 | Momentum liquidity floor |
| `momentum_min_volume_24h_usd` | 5000 | Momentum 24h-volume floor (seeded mig 137) |
| `momentum_min_move_frac` | 0.05 | Min YES-move to signal |
| `momentum_min_score` | 0.3 | Min momentum score to publish |
| `momentum_exclude_categories` | (empty) | Category denylist, e.g. `Sports` (mig 137) |
| `momentum_flip_cooldown_minutes` | 30 | Opposite-direction suppression window (mig 137) |
| `new_market_max_age_hours` | 24 | Max Gamma age for a `new_market` label (mig 137) |
| `shadow_record_interval_s` | 300 | Per (signal,market) record throttle |
| `max_market_exposure_usd` | 100 | Live risk gate: per-market notional cap (mig 137) |
| `max_total_exposure_usd` | 500 | Live risk gate: total exposure cap (mig 137) |
| `max_open_markets` | 10 | Live risk gate: distinct markets cap (mig 137) |
| `order_fill_timeout_s` | 30 | Live order poll window before cancel (mig 137) |
| `signature_type` / `funder_address` | (empty) | Proxy-wallet support (mig 137) |
| `snapshot_top_n_markets` | 50 | Markets snapshotted per cycle (mig 137) |
| `snapshot_retention_days` | 14 | Snapshot prune horizon (mig 137) |

## Secrets (only needed for LIVE, which is off by default)
`POLYMARKET_PRIVATE_KEY` (required for live) and optional
`POLYMARKET_API_KEY` / `POLYMARKET_API_SECRET` / `POLYMARKET_API_PASSPHRASE` —
all resolved via `security/secrets_manager` (encrypted DB) → `os.getenv`
fallback, fail-closed when missing. Never required in shadow mode.

## Kill switch
- **Global**: `logs/.killswitch` — polled via `core.dry_run.start_killswitch_poller`.
- **Per-module**: `logs/.pause_polymarket` — written by dashboard pause/resume.
- **Effect**: no cycle runs; the loop re-checks every 5 s.

## Logs
`logs/polymarket/` — `polymarket.log` (all), `polymarket_errors.log` (ERROR+).
Sub-loggers propagate to the parent handlers.

## DB tables (migrations 101 + 137)
- `polymarket_trades` — simulated (and, when enabled, live) trade ledger; `is_simulated` default TRUE.
- `polymarket_signals` — advice/signal stream (always simulated).
- `polymarket_price_snapshots` — per-cycle top-N market snapshots (mig 137).
- `polymarket_signal_outcomes` — LATE 1h/6h/24h forward marks per signal (mig 137).

## Data-source matrix
| Path | Source | Free? | Key |
|---|---|---|---|
| Market data (signals/arb) | Gamma API REST | YES (no key) | None |
| Live orders (gated off) | CLOB API via py-clob-client-v2 | order fees | `POLYMARKET_PRIVATE_KEY` |

## Dependencies
Live orders need `py-clob-client-v2` (in `requirements.txt`); reading markets
needs only `aiohttp`. Self-tests (offline, fixture-backed):
`python -m modules.polymarket.strategies` and
`python -m modules.polymarket.gamma_client`.

## Isolation
Does NOT import or modify any trading module's engine/executor. Reuses
read-only: `core/dry_run.py` (killswitch/pause/dry-run) and
`security/secrets_manager.py` (own keys). Risk gating is built into
`modules/polymarket/executor.py`. Config: `polymarket_config` rows only.

## Known limitations
- No proven edge. Production before mig 163 compared mid prices only.
- No collateral balance/allowance check before an order: see
  `docs/POLYMARKET_GUIDE.md` for the manual approvals.
- `POST /books`, `/events` and the V2 order client are tested with fakes only.
