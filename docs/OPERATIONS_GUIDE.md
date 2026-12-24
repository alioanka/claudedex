# Operations guide

Daily use of a running bot. Setup: `docs/DEPLOYMENT_GUIDE.md`. Incidents: `docs/runbook.md`. Page map:
`docs/dashboards.md`.

## 1. Pages

| Page | Use |
|---|---|
| `/control-center` | Home. State and mode of each module, results, decisions |
| `/modules` | Pause, resume, restart, paper or live, per module |
| `/<module>/dashboard`, `positions`, `trades`, `performance`, `settings` | One module (`dex`, `futures`, `solana`, `sniper`, `arbitrage`, `copytrading`, `ai`, `polymarket`, `advisor`; not every module has every page) |
| `/module/<key>` | Panels of the other modules, e.g. `/module/capital_guard` |
| `/proposals` | Everything that waits for your approval |
| `/config`, `/config/<type>` | All settings, with description and history |
| `/analytics` | Results across modules |
| `/settings/rpc-api` | RPC endpoints, usage and rate limits |
| `/credentials`, `/users`, `/test-runner` | Admin only |
| `/logs` | Tail of the log files |

The top bar shows DRY RUN, LIVE or MODE UNKNOWN. Paper and live results are never added together. A page
shows live results once a module has a live trade; before that, paper.

## 2. Each day

1. Top bar: mode, number of running engines, banners. A frozen or paused state is shown there.
2. `/module/capital_guard`: last good check, today's result, drawdown, edge verdicts.
3. `/control-center`: any module that is offline or keeps restarting.
4. Alerts drawer, or Telegram.
5. With live positions: compare `/<module>/positions` with the exchange or wallet.

Each week: read the errors in `logs/<module>/`, check that the backup exists, and look at the rate limits on
`/settings/rpc-api`.

## 3. Reading paper results

- Paper fills include modelled fees, slippage, price impact and gas. Real fills are usually worse.
- Fewer than about 50 closed trades say very little. The edge verdict (PROVEN, INCONCLUSIVE, NEGATIVE) in
  `capital_guard` uses a confidence interval and says which data it used.
- Rows tagged `metadata.excluded` are known to be wrong (fabricated or corrupt) and count nowhere.
- Look for one trade that carries the whole result. Without it, is there still a profit?

## 4. Proposals and autopilots

Nothing acts on a proposal without you.

| Source | Approve on |
|---|---|
| orchestrator_ai, portfolio_allocator, regime_allocator, param_tuner | `/proposals` |
| meta_controller, sentinel | read only: `/module/meta_controller`, `/module/sentinel` |
| advisor | nothing to approve: you trade by hand |

Approving `to_live` sets the module's `dry_run` row. It does not open the other live gates, and
`.env` must allow live too.

Three switches let software act alone; all are off, and only an admin can turn them on:
`meta_config.meta_autopilot_enabled` and `sentinel.sentinel_autopilot_enabled` (can only pause modules
and lift their own pauses), and `param_tuner.auto_apply_enabled` (can change listed non-risk settings).

## 5. Ways to stop, weakest first

| Action | Effect | Undo |
|---|---|---|
| Pause a module (`/modules`, or `touch logs/.pause_<key>`) | No new entries. Stops and exits go on | Resume, or delete the file |
| Freeze (`touch logs/.entries_frozen`) | No LIVE entry in any module. Exits go on, paper goes on | Delete the file |
| Kill switch (top bar, type STOP) | Asks futures, Solana, DEX, sniper and copy trading to close (up to 20 s), sets `logs/.killswitch`, pauses all, lists real positions that are still open | Delete `logs/.killswitch` and the pause files, then restart the bot |
| `python scripts/emergency_stop.py` | Sets the kill switch without the dashboard. `--close` first asks the same modules to close (run it in the container) | as above |
| `docker compose stop trading-bot` | The bot is gone. Real positions stay open without their software stops | `docker compose start trading-bot` |

While the kill switch is set, dex, solana, sniper and copy trading do not sell real positions either.
Futures and AI may still send reduce-only closes. AI and Polymarket positions are only listed, not closed. Whatever is still open has to be closed by hand in the
wallet or on the exchange. If you only want no more risk, pause or freeze; do not use the kill switch.

capital_guard freezes entries by itself after a loss limit. Such a freeze ends at the next UTC day. A file
you made by hand stays until you delete it.

## 6. Restart and settings

- One module: the restart button on `/modules`, or `touch logs/.restart_<key>`.
- After an `.env` change: `docker compose restart trading-bot`.
- Settings pages save to the database. Each change is stored in `config_history` with the user.
- Decimal point, not comma.

## 7. Telegram

Setup: `docs/TELEGRAM_SETUP.md`. Bot commands work only for the user ids in `TELEGRAM_ADMIN_IDS`, and for the
owner of a private notification chat.

## 8. Things that surprise people

- Budgets of 0 in `allocation_guard_config` mean no limit, not "off". Futures, sniper and arbitrage start at 0.
- A module that is enabled but shows no trades is usually rejecting on purpose. The reasons are in its log and
  on its page.
- Sniper and AI have no health port; their state comes from the database.
- Three modules are not worth running today: `stat_arb` (loses in research), `intent_solver` (its data source
  refuses us), `market_data_warehouse` (nothing reads it, unless you want the history).
