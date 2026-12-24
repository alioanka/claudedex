# DEX Module
Spot trading of young tokens on EVM DEXes. Paper trading on every enabled chain; live only on V2-style pools quoted in the native token.

## Files
- `modules/dex_trading/main_dex.py` — process entry point, loopback control API, heartbeat row, shutdown.
- `core/engine.py:TradingBotEngine` — discovery, gates, entries, monitoring, exits, restart restore.
- `data/collectors/dexscreener.py` — discovery and prices. `analysis/token_safety.py` — GoPlus and honeypot.is. `core/risk_manager.py` — breakers, sizing, live validation. `trading/costs.py` — fee, impact, tax and gas model. `trading/executors/base_executor.py:TradeExecutor` — live swaps.

## Flow
1. **Discover**, per chain (`chain.discovery_interval_seconds`): GeckoTerminal trending/new/top pools and DexScreener boosts/profiles for that chain, priced in batches of 30. Chains with `trading.chain_weights` 0 are not scanned.
2. **Reject** by liquidity, volume/liquidity, age, 5m spike, token safety, score, size, round-trip cost, and a validated ML rug veto. The status log line and `/stats` (`last_rejections`) count the reasons.
3. **Enter**. The paper fill pays LP fee, price impact, token tax and gas. Live runs `RiskManager.validate_trade` first.
4. **Monitor** every `position_management` interval, faster near the stop: stop loss, take profit, trailing stop, max hold. Triggers use the market price; PnL is booked net of all costs.
5. **Exit**. A quote that jumps 3x, or an empty pool, must repeat before it counts. A pool that vanishes while the price API works is booked as a total loss on paper.

Exits run while the module is paused, the breaker is tripped or the daily budget is spent.

## Config (`config_settings`)
`trading`, `portfolio`, `risk_management`, `position_management`, `chain`, `ml_models` are read at start. These are re-read before every discovery cycle (config types `trading`, `dex_module`, `dex_trading`):

| Key | Default | Meaning |
|---|---|---|
| `max_round_trip_cost_pct` | 0.04 | reject entries costing more than this at an unchanged price |
| `loss_reentry_cooldown_minutes` | 360 | no re-entry into a token after a loss |
| `min_token_age_minutes` | 15 | younger or unknown age is rejected |
| `min_vol_liq_ratio` | 0.05 | ghost-pool filter |
| `max_price_outage_minutes` | 30 | then the position counts as unpriceable |
| `block_unverified_contracts` | true | |
| `watchdog_fast_poll_seconds` | 5 | poll interval near the stop |
| `tx_replace_after_seconds` | 45 | then an unmined transaction is replaced |
| `max_exit_gas_price` | 300 | gwei ceiling when a sale is replaced |
| `max_exit_fee_growth` | 5 | same ceiling, as a multiple of the first fee |

`dex_module.db_exit_watchdog_enabled` and `watchdog_max_hold_grace_pct` have no reader any more: the engine restores open rows at start, so no second exit loop is needed.

## Stopping it
- `logs/.killswitch`: no entries, and nothing is broadcast, live sells included. Paper exits continue.
- `logs/.pause_dex`: no new entries. Exits, live ones too, continue.
- `logs/.close_dex_<trades.id>`: close one position.
- Live entries (never exits) also need `core.live_gate.entries_allowed('dex')`: capital_guard running, no freeze, no negative edge verdict.
- A real position is never closed on paper. If a live sell keeps failing, a CRITICAL alert is sent and it is retried with more slippage.

## Live safety
- Real orders need `DRY_RUN` (or `DEX_DRY_RUN`) = false AND `dex_config.dry_run` = false, both read at start.
- Requires `PRIVATE_KEY`. The wallet is derived from it; a different stored `WALLET_ADDRESS` is reported on `/health` and never used.
- Fails closed when no safety source answers, the contract is unverified, LP is not locked or burned, tax is above 10%, or the owner can mint, pause or blacklist.
- Fills, amounts and gas come from receipts. An unconfirmed transaction is stored in the row's metadata before the wait and settled after a restart; it is never sent twice.
- A transaction that is not mined in time is replaced under the same nonce with fees at least 12.5% higher, so it cannot block later ones. Buys stay under the normal gas cap; sales may go up to the exit ceiling. Every hash is stored and whichever is mined counts. An expired swap, or a buy after a pause, is replaced by an empty transfer to ourselves.

## Control API
`DEX_HEALTH_HOST` (default 127.0.0.1), `DEX_HEALTH_PORT` (8085): `/health`, `/ready`, `/stats`, `/positions`, `/block-status`, `/trading/status`, `POST /trading/unblock`. There is no authentication: keep it on loopback. `dex_runtime_stats` (row 1) is updated every 60s.

## Evidence so far
58 closed paper trades up to 2026-07-09 averaged -0.07% before any costs, so there is no proven edge. First entries did better than re-entries (+5.3% on 29 trades against about -5.5% on 29), hence the longer cooldown; that sample is small. Records from before the rewrite had no costs booked and are not comparable.

## Tests
`tests/unit/test_g_dex_pipeline.py` (whole path; `DEX_TEST_DSN` adds a run on a real schema) and `tests/unit/test_g_dex_units.py`.
