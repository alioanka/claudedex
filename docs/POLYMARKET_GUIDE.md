# Polymarket guide

How to run the module on paper, how to judge it, and what live trading would take. Code and all settings:
`modules/polymarket/CLAUDE.md`.

## 1. What it does

Every minute it reads the busiest markets from the public Gamma API and

- compares the **real order books** of YES and NO. If both sides can be bought for less than $1 after taker fees,
  that is a pair arbitrage;
- looks at events where at most one outcome can win, and prices a **basket** of NO or YES shares. Recorded only,
  never traded;
- reports **momentum** and **new markets** as advice. Never traded.

Everything is recorded with `is_simulated=true` unless all live gates are open. `skip_reason` says which gate was
closed.

No edge is proven. Production recorded 1,708 momentum signals and no arbitrage. The outcome marks of that time
compared mid prices without spread or fees, and late marks were biased, so they are no evidence for the signals.

## 2. On paper

1. `.env`: `POLYMARKET_MODULE_ENABLED=true`, then `docker compose restart trading-bot`.
2. Check: `docker compose exec trading-bot curl -s http://127.0.0.1:8089/status`.
3. The log line `arb scan: N books, best pair edge X bps, best basket edge Y bps, need Z` shows that it works, also
   when there is nothing to trade.
4. Pages: `/polymarket/dashboard`, `markets`, `signals`, `positions`, `performance`. Settings:
   `/config/polymarket_config`.

Resolved markets are settled hourly from Gamma into `realized_pnl_usd`. That is bookkeeping: redeeming real shares
on-chain is still done by hand.

## 3. Settings (`/config/polymarket_config`)

### Signal quality
| Key | Default | Effect |
|---|---|---|
| `min_arb_edge_bps` | 100 | Net arb floor after the fee buffer |
| `fee_gas_buffer_bps` | 100 | Safety margin on top of the exact taker fees |
| `neg_risk_scan_events` | 50 | Multi-outcome events scanned per cycle, 0 = off |
| `arb_min_liquidity_usd` | 1000 | Markets below this liquidity never arb-signal |
| `arb_max_edge_bps` | 500 | Gross edge above this = stale/dead book, rejected |
| `momentum_min_liquidity_usd` | 10000 | Momentum liquidity floor |
| `momentum_min_volume_24h_usd` | 5000 | Momentum 24h-volume floor |
| `momentum_min_move_frac` | 0.05 | Min YES move per poll window to signal |
| `momentum_min_score` | 0.3 | Publication floor for the [0,1) score |
| `momentum_exclude_categories` | (empty) | Comma denylist — set `Sports` to drop in-play game noise |
| `momentum_flip_cooldown_minutes` | 30 | Suppress opposite-direction re-signals per market |
| `new_market_max_age_hours` | 24 | `new_market` requires Gamma created_at younger than this |
| `category_filter` | (empty) | Hard allowlist applied at fetch time (empty = all) |
| `max_markets_per_poll` | 200 | Universe size per cycle |
| `shadow_record_interval_s` | 300 | Per (signal, market) row throttle |

Running games dominate the busiest markets and change direction within minutes. `momentum_exclude_categories=Sports`
removes them.

### Outcome tracking / dashboard data
| Key | Default | Effect |
|---|---|---|
| `snapshot_top_n_markets` | 50 | Markets snapshotted per cycle (feeds charts + marks) |
| `snapshot_retention_days` | 14 | Snapshot prune horizon (hourly prune) |

### Live-path safety (only consulted after the flag gates open)
| Key | Default | Effect |
|---|---|---|
| `max_position_size_usd` | 50 | Per-trade notional cap (both legs of a pair) |
| `max_market_exposure_usd` | 100 | Risk gate: max live notional per market |
| `max_total_exposure_usd` | 500 | Risk gate: max total live notional |
| `max_open_markets` | 10 | Risk gate: max distinct markets with exposure |
| `order_fill_timeout_s` | 30 | Poll window before an unfilled order is cancelled |
| `signature_type` | (empty) | Empty/0 = EOA wallet; 1/2 = Polymarket proxy wallet |
| `funder_address` | (empty) | Proxy (funder) address for signature_type 1/2 |
| `clob_base_url`, `chain_id` | clob.polymarket.com, 137 | Live endpoints |

## 4. Judging it

Read the outcome scorecard on `/polymarket/performance` (table `polymarket_signal_outcomes`). Use `net_return_*`:
buy at the ask, sell at the bid, fees paid. `fwd_return_*` compares mid prices and looks better than reality. A mark
is taken only within 15 minutes after its horizon; otherwise it stays empty.

- **Arbitrage**: over at least 30 days, detections that still show a profit after fees, and few false ones. No
  detection at all is a normal result: other bots close these gaps in moments.
- **Momentum**: at least 200 marked signals with a positive average `net_return`, over many markets and weeks. Even
  then there is no live path for it.
- One category or a few markets that dominate the signals mean noise from one event.

Change a setting, and the count starts again.

## 5. Going live

Pair arbitrage only. First read `docs/PHASE3_LIVE_READINESS.md`; its gates apply here too.

1. A Polygon wallet used for nothing else. If the money is in an account made on the Polymarket site, set
   `signature_type` (1 = e-mail login, 2 = browser wallet) and `funder_address` to that account's address. For a plain
   wallet leave both empty.
2. A small amount of POL for gas and of the collateral token. Polymarket changed its exchange contracts in 2026:
   take the current collateral token and contract addresses from Polymarket's own documentation, not from this
   repository. The `usdc_address`, `ctf_address` and `ctf_exchange_address` settings are not used by the order code.
3. The token approvals Polymarket asks for. A plain wallet has to give them by hand; the bot neither gives nor checks
   them, and the first order fails without them.
4. `POLYMARKET_PRIVATE_KEY` on the `/credentials` page. The API key triple is derived from it if absent.
5. Small limits for the first weeks: `max_position_size_usd=10`, `max_market_exposure_usd=20`,
   `max_total_exposure_usd=50`, `max_open_markets=2`.
6. `shadow_mode=false`, then `live_execution_enabled=true`, `POLYMARKET_DRY_RUN=false` in `.env`, and restart.
7. The start-up log must list open orders (expect none) and the rebuilt exposure.
8. Follow the first trade on `/polymarket/positions` and on the Polymarket site.

No real order has been sent with the current code. The client was tested against fakes only.

## 6. Order results

YES first, then NO, each fill-or-kill, equal shares, at a limit no worse than the price the size was computed with.

| Status | Meaning | Do |
|---|---|---|
| `live_filled` | Both sides bought | Nothing; redeem after resolution |
| `live_failed` | First side not bought | Nothing |
| `live_pending` | Outcome of an order is unknown; the full cost stays reserved | Check the wallet for YES and NO shares, sell a lone side, then delete the row |
| `live_leg2_failed` + `live_unwound` | Second side failed, first was sold back | Look at the loss |
| `live_leg2_failed` + `live_unwind_failed` | You hold one side without a hedge | Sell it on the site, or hold it knowingly |

A request that times out counts as possibly filled. After a crash, check the open orders on the site: do not assume
there are none.

## 7. Stopping

| Goal | Action |
|---|---|
| Stop this module | Pause on `/modules`, or `touch logs/.pause_polymarket` |
| No live orders, keep recording | `live_execution_enabled=false` |
| Stop everything | Kill switch (`docs/runbook.md`) |

A decimal comma in a setting stops the cycles until it is corrected: write `0.05`.

## 8. Limits

- A resolved market can still be disputed.
- All money is on one platform and one chain.
- Balance and approvals are not checked before an order.
