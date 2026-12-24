# ClaudeDex Trading Bot
Multi-strategy crypto bot. `main.py` runs every enabled module as its own subprocess;
modules share one Postgres database and signal each other through flag files in `logs/`.
Everything trades on paper until the steps under "Going LIVE" are done.

No strategy here has proven that it makes money. The table says what the data shows.

## Modules
Enable flag: `<MODULE>_MODULE_ENABLED` in `.env`; `main.py` is the authoritative list.
On by default: DASHBOARD, CAPITAL_GUARD, and DEX when run in Docker. Each
`modules/<dir>/CLAUDE.md` has the details. Entry point: `modules/<dir>/main_<name>.py`.

### Trading
| Module | Dir | What it does | Evidence and limits |
|---|---|---|---|
| DEX | `dex_trading` | Young tokens on EVM DEXes, engine in `core/engine.py` | 58 paper closes up to 2026-07-09 averaged -0.07% before costs: no edge shown. LIVE only on V2-style pools quoted in the native coin |
| FUTURES | `futures_trading` | Daily trend plus funding carry on USDT perps (Binance or Bybit) | Best candidate, unproven. Replay out of sample: 144 trades, PF 1.78, Sharpe 1.54, but about 70% of the profit comes from five trades, the symbols are survivors, and that period was looked at repeatedly. The older engine lost on paper (691 trades, PF 0.55) |
| SOLANA | `solana_trading` | Momentum on Jupiter tokens, new pump.fun tokens | The older engine lost: 754 closes, PF 0.65. The rewritten one has no results yet |
| SNIPER | `sniper` | Fresh Solana pools with safety gates; no EVM | No trade yet |
| ARBITRAGE | `arbitrage` | V2-pool arbitrage with a flash-loan receiver contract | Expected edge about zero or negative (median about -97 bps on Ethereum). Solana only observes |
| COPY_TRADING | `copy_trading` | Mirrors approved leader wallets, EVM and Solana | No copies in production yet, so no evidence |
| AI | `ai_analysis` | News sentiment through an LLM, traded on perps | 2 closed paper trades |
| POLYMARKET | `polymarket` | Pair arbitrage from real order books; momentum is advice only | 1,708 momentum signals, 0 arbitrages; the old outcome marks ignored costs |
| OPTIONS_VOL | `options_vol` | Deribit BTC/ETH hedge advice | Costs premium by design. No order code |

Paper or simulation only, whatever the flags say:
| Module | Dir | Evidence |
|---|---|---|
| TREND_DESK | `trend_desk` | Daily trend, momentum and carry book. Sharpe 0.98 out of sample, but chosen after seeing that data; deflated Sharpe 0.30 to 0.72, flat in 2026 |
| STAT_ARB | `stat_arb` | Parked. Loses to its costs in five years of data (`research/RESULTS.md`) |
| BASIS_DESK | `basis_desk` | Funding and basis carry advice, live legs not built |
| CLMM_LP | `clmm_lp` | Simulated liquidity ranges against a HODL benchmark, no mint code |
| YIELD_TREASURY | `yield_treasury` | Idle-capital advice, deposit path not built |
| INTENT_SOLVER | `intent_solver` | Parked scaffold. The CoW API answered 403 to every production call: leave it off |

### Safety, advice and data (no orders)
| Module | Dir | Role |
|---|---|---|
| DASHBOARD | `dashboard` | Web UI and API, Telegram commands |
| CAPITAL_GUARD | `capital_guard` | Loss breaker over all modules, edge verdict per module. Without it no LIVE entry passes |
| ORCHESTRATOR_AI | `orchestrator_ai` | Paper-to-live advice, and the per-module daily loss breaker |
| PORTFOLIO_ALLOCATOR, REGIME_ALLOCATOR | same names | Capital-split proposals, approved by hand |
| META_CONTROLLER, SENTINEL | same names | Performance scores and anomaly alerts. Autopilots (off) can only pause modules |
| PARAM_TUNER | `param_tuner` | Setting proposals; auto-apply off, risk and live keys excluded |
| ADVISOR | `advisor` | Advice on crypto, US, BIST, FX and Turkish funds |
| EXECUTION_QUALITY | `execution_quality` | Trade cost analysis |
| TREASURY | `treasury` | Wallet and gas balances, never signs |
| MARKET_DATA_WAREHOUSE | `market_data_warehouse` | Candle archive; nothing reads it yet |
| CATALYST_CALENDAR | `catalyst_calendar` | Unlocks, listings, macro dates; the static macro list ends 2027-12-31 |
| EXECUTION_GATEWAY | `execution_gateway` | EVM send-policy library, no caller yet |
| SMART_MONEY | `smart_money` | Wallet flow scores, EVM only |

`modules/backtest_replay` has no process; the dashboard calls it.

## Ports
`/health` and `/status` on each port (futures and solana: `/health` and `/stats`). Compose publishes only 8080, on 127.0.0.1. Probe
the rest inside the container. Override with `<MODULE>_HEALTH_PORT` (dashboard:
`DASHBOARD_PORT`, copy trading: `COPYTRADING_HEALTH_PORT`).

| Port | Module | Port | Module | Port | Module |
|---|---|---|---|---|---|
| 8080 | dashboard | 8090 | meta_controller | 8100 | clmm_lp |
| 8081 | futures | 8091 | regime_allocator | 8101 | param_tuner |
| 8082 | solana | 8092 | execution_quality | 8102 | intent_solver |
| 8083 | sniper (no server) | 8093 | treasury | 8103 | basis_desk |
| 8084 | arbitrage | 8094 | sentinel | 8104 | stat_arb |
| 8085 | dex | 8095 | market_data_warehouse | 8105 | smart_money |
| 8086 | advisor | 8096 | catalyst_calendar | 8106 | orchestrator_ai |
| 8087 | ai (no server) | 8097 | options_vol | 8107 | portfolio_allocator |
| 8088 | copy_trading | 8098 | yield_treasury | 8108 | trend_desk |
| 8089 | polymarket | 8099 | execution_gateway | 8109 | capital_guard |

Sniper and AI report through heartbeat rows in the database. The dex, futures and solana
ports can close positions and have no login: keep them on loopback.

## Running it
- Docker: `docker compose up -d --build`. First start and updates: `docs/DEPLOYMENT_GUIDE.md`.
- Without Docker: `python scripts/migrate_database.py`, then `python main.py`.
- Tests: `python -m pytest tests -q`. Those marked `requires_db` skip without a Postgres server.
- `main.py` restarts a dead module after 5, 15, 60, 300 and 900 seconds, then keeps trying, and
  restarts one whose event loop hangs for `ORCHESTRATOR_HANG_SECONDS` (900).
- `touch logs/.restart_<key>` restarts one module. The key is the `module_key` in `main.py`.
- Logs: `logs/<module>/`, plus `logs/orchestrator.log`.
- Settings live in the table `config_settings`, edited on the dashboard. `.env` holds enable
  flags, ports and the paper/live switch. Credentials are stored encrypted in `secure_credentials`.

## Safety primitives
- **Paper or live** (`core/dry_run.py`): a module trades live only if the environment
  (`<MODULE>_DRY_RUN`, else `DRY_RUN`, default true) and the database row
  `<module>_config.dry_run` both say false. Copy trading's row is in `copytrading_config`;
  polymarket has no row by default, then `.env` alone decides. Read at start-up: restart after a change.
- **Kill switch** `logs/.killswitch`: blocks every live broadcast at once. Clearing it means
  deleting the file and restarting. It also stops real sells in dex, solana, sniper and
  copy trading; futures and AI may still send reduce-only closes. The dashboard's Kill switch button
  first asks futures, solana, dex, sniper and copy trading to close.
- **Pause** `logs/.pause_<key>`: no new entries, exits go on. Keys: dex, futures, solana,
  sniper, arbitrage, copy_trading, ai, polymarket, stat_arb, options_vol.
- **Live gate** (`core/live_gate.py`): refuses LIVE entries while `logs/.entries_frozen` exists,
  when the last good capital_guard check is older than 15 minutes, when the module's edge verdict
  is NEGATIVE, or when the edge is unproven and `live_gate_config.allow_unproven_<module>` is not
  true. An unreadable database refuses.
- **Capital guard**: writes `logs/.entries_frozen` on a daily loss of 5%, a 7-day drawdown of 10%,
  or 8 losses in a row, measured against `capital_guard.capital_base_usd`. The freeze ends at the
  next UTC day; deleting the file releases it early; a file made by hand is never removed.
- **Allocation guard** (`core/allocation_guard.py`): budget per module, per wallet group and in
  total, for LIVE entries. 0 means no limit, and futures, sniper and arbitrage ship with 0.
- **RiskManager** (`core/risk_manager.py`): `validate_trade(token, usd)` runs breakers, balance, the
  gates above and token safety. Futures has `futures_risk_manager.py`; Polymarket has its own caps.
- **RPC** (`config/pool_engine.py`, `config/rpc_governor.py`): the only source of endpoints and
  rotating provider keys; slows a module that causes rate limits.
- **LLM spend**: `core/llm_budget.py` caps calls per day across all modules.

## Going LIVE
One module at a time, smallest size first. Checklist: `docs/PHASE3_LIVE_READINESS.md`.
1. Collect paper results until capital_guard gives a verdict (PROVEN needs 50 trades over 14 days
   and a confidence interval above zero). NEGATIVE cannot be overridden.
2. Set `capital_guard.capital_base_usd` to the money really at risk, and budgets in
   `allocation_guard_config`. Set `ORCHESTRATOR_AI_MODULE_ENABLED=true` for the per-module breaker.
3. Use a dedicated wallet or exchange sub-account with a small balance, and store its key on the
   `/credentials` page.
4. Set `<MODULE>_DRY_RUN=false` in `.env`, and `dry_run=false` on the module's settings page.
5. Turn on the module's own switch: futures `entries_suppressed=false`; solana
   `<strategy>_live_enabled`; sniper `sniper_live_enabled` with `safety_check_enabled`; arbitrage
   `shadow_mode=false` and `live_execution_enabled=true` plus a receiver contract; AI
   `direct_trading`; copy trading an approved leader; polymarket `shadow_mode=false` and
   `live_execution_enabled=true`.
6. If the edge is unproven and you accept that, set `live_gate_config.allow_unproven_<module>=true`.
7. Restart, and check the LIVE badge and the first fills against the exchange or chain.

Back out: pause the module, close its positions, then set `dry_run=true`. A module restarted on
paper no longer manages its real positions.

## Dashboard and security
- Port 8080 listens on 127.0.0.1. Use `ssh -L 8080:127.0.0.1:8080 <server>`, a VPN or a TLS proxy
  (then set `DASHBOARD_TRUSTED_PROXIES`). Setting `DASHBOARD_BIND=0.0.0.0` has no TLS.
- Roles: a viewer only reads. An operator closes positions and edits ordinary settings. An admin alone
  pauses, starts, stops, changes live or dry-run switches, guard settings, credentials and users.
- Every state change needs the CSRF header. New mutating routes need `require_operator` or
  `require_admin`. Settings go through `_write_setting`, which audits them.
- Secrets: read them with `security/secrets_manager.py`; never log, commit or return them.
- Numbers on pages are USD from `monitoring/module_stats.py`. Paper and live are never added
  together, and rows tagged `metadata.excluded` never count. UI conventions: `docs/dashboards.md`.

## Invariants for code changes
- No default, migration or script turns on live trading, an autopilot or auto-apply.
- An entry gate that cannot decide refuses. No gate may block the exit of a real position.
- A real position is never closed on paper. Fills are booked from receipts or exchange answers.
- Every live send calls `should_skip_live` right before it.
- P&L includes fees, slippage, gas and funding. Unknown values stay null; nothing is invented.
- Migrations are forward-only and safe to run twice. Never edit or renumber an applied one; the next
  number is one above the highest file in `migrations/`.
- `requirements.txt` is a hash lock compiled from `requirements.in`. Edit the `.in` file, then recompile.
- Each behaviour fix gets a regression test in `tests/unit/`.

## Pitfalls
- `docker compose down -v` deletes the database. Use `docker compose stop` or `down`.
- Column names differ per trade table. Reuse `monitoring/module_stats.py` or `_MODULE_QUERIES` in
  `modules/orchestrator_ai/core/orchestrator_engine.py`.
- Config types are not uniform: copy trading uses `copytrading_config`, several futures sections exist,
  and the short key `ai` is `ai_analysis` for restarts.
- Several API keys of one provider account share one quota.
- `.encryption_key` decrypts every credential. Back it up apart from the database dumps.
- Futures and AI on the same exchange account see each other's positions: use sub-accounts.
- Good paper results are optimistic: no competition, no own market impact beyond the model.

## More
- `docs/DEPLOYMENT_GUIDE.md`, `docs/OPERATIONS_GUIDE.md`, `docs/runbook.md` (incidents)
- `docs/MODULE_CATALOG.md` (tables and config types), `docs/engines.md`, `docs/logging.md`
- `docs/PHASE3_LIVE_READINESS.md`, `docs/POLYMARKET_GUIDE.md`, `docs/RPC_API_KEYS_GUIDE.md`
- `docs/security/CREDENTIAL_MANAGEMENT_GUIDE.md`, `docs/TELEGRAM_SETUP.md`
- `docs/agents/wave-g/00_WAVE_G_REPORT.md` (latest changes), `docs/agents/WAVE_HISTORY.md`
