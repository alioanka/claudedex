# STAT_ARB module
Pairs mean-reversion on liquid USDT perps. **Parked: keep `STAT_ARB_MODULE_ENABLED=false`.** Paper only.

## Evidence
Five years of hourly data (`research/RESULTS.md`): a trade makes between -4 and +7 bp before costs and pays 14 bp or more. It lost in sample (Sharpe -1.8) and out of sample (-1.6). The version before the review lost as well. The live order path was therefore deleted; it also booked a pair as closed when only one leg had closed. `shadow_mode` and `live_execution_enabled` no longer do anything; the last gate always answers `live_path_removed_no_edge`.

## How it works
Once per closed bar (`timeframe`, default 1h):
1. `core/data.py` fetches `lookback_bars` closed bars per symbol, Bybit then Binance. Series with a gap, a forming bar or a different last bar are rejected.
2. `core/pair_math.py` `evaluate_pair`: correlation, hedge ratio, AR(1) t-stat, half-life. These gates decide entries only.
3. Exits first, against the hedge fit saved at entry (`frozen_z`): mean reversion (`exit_z`), hard stop (`stop_z`, then `pair_cooldown_hours` without re-entry, also after a restart), `max_hold_hours`. Without a price a pair stays open and an error is logged every `retest_fail_exits` bars.
4. Entries at `entry_z`, at most `max_concurrent_pairs`, fixed `notional_per_leg_usd`, never resized.

PnL = both legs at the latest price - 4 x (`taker_fee_bps` + `slippage_bps`) + funding. If funding is unavailable `details.funding_usd` is null.

Pause (`logs/.pause_stat_arb`) and kill switch stop entries, not exits. If open pairs cannot be read from the database the module waits instead of starting flat. A row with `is_simulated=false` from an older version is reported and never touched.

## Run
Health `127.0.0.1:8104` (`STAT_ARB_HEALTH_PORT`, `STAT_ARB_HEALTH_HOST`), logs `logs/stat_arb/`. Tables `stat_arb_trades`, `stat_arb_spread_state`; config type `stat_arb` (mig 132). Self-test: `python -m modules.stat_arb.core.pair_math`. `research/pairs.py` backtests this module with the same decision functions.
