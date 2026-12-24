# TREND_DESK module
Paper-only measurement of a daily, volatility-targeted blend of trend, relative momentum and funding carry on 20 USDT perps. It cannot place orders: there is no exchange client that trades, no key, no live flag. Fills are stored with `is_simulated=true`, `skip_reason='live_path_not_implemented'`.

## Evidence
Net of fees, slippage and funding, 2022-04 to 2026-11 (`research/RESULTS.md`): Sharpe 0.92 in sample, 0.98 from 2025, worst drawdown 22.5%, worst day -10.5%, flat in 2026. Deflated Sharpe 0.72 for 8 trials, 0.30 for 118: not proven. The pre-written selection rule picked another strategy, which failed out of sample; the blend was chosen after seeing the results. Overlaps with `futures_trading` (trend + carry).

## Parts
- `core/strategy.py`: `target_weights(closes, funding, params)`. Pure.
- `core/book.py`: marks, funding, fees, slippage, rebalance band. Pure.
- `core/engine.py`: every `poll_interval_s` marks the book and charges settled funding; once per UTC day rebalances.
- `core/data.py`: Bybit public API, then Binance. One venue per call. `core/store.py`: one transaction per step.
- `research/backtest.py` imports `strategy.py` and `book.py`. Never copy them; `test_engine_reproduces_the_backtest_to_the_cent` guards this. A change to `Params` defaults needs a new run of `python -m research.run` and counts as another trial.

## Rules
- Missing data or unsettled funding postpones the decision, it never liquidates. A held symbol without data for more than 3 days is closed at its last mark.
- Pause (`logs/.pause_trend_desk`) and kill switch allow reductions only. Marking and funding go on.
- Equity = start + realized + unrealized - fees - slippage + funding.
- State survives restarts. To start again: stop the module, empty the four `trend_desk_*` tables.

## Run
`TREND_DESK_MODULE_ENABLED=true` (default false). Health `127.0.0.1:8108` (`TREND_DESK_HEALTH_PORT`, `TREND_DESK_HEALTH_HOST`), logs `logs/trend_desk/`. Tables (mig 166): `trend_desk_state`, `_positions`, `_fills`, `_equity` (hourly).

Settings (`config_settings`, type `trend_desk`, reloaded every step, invalid values fall back to the default): `universe`, `sleeves`, `paper_capital_usd` (first start only), `target_vol`, `max_gross`, `max_symbol_weight`, `rebalance_band`, `taker_fee_bps`, `slippage_bps`, `poll_interval_s`. Lookbacks are constants on purpose.
