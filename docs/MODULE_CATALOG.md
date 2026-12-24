# Module catalog

Ports, config types and tables. What each module does and what its results show is in the root
`CLAUDE.md`; details are in `modules/<dir>/CLAUDE.md`.

Enable flag: `<MODULE>_MODULE_ENABLED` in `.env`. Settings: `/config/<config type>` on the dashboard.
"Restart key" is the name in `logs/.restart_<key>`, and also the pause key unless noted.

## Can trade live, once every gate is opened

| Module | Flag prefix | Restart key | Port | Config type | Tables |
|---|---|---|---|---|---|
| dex_trading | `DEX` | `dex` | 8085 | `dex_config`, `trading`, `risk_management`, `position_management` and others | `trades` |
| futures_trading | `FUTURES` | `futures` | 8081 | `futures_config`, `futures_strategy` and others | `futures_trades`, `futures_positions` |
| solana_trading | `SOLANA` | `solana` | 8082 | `solana_config`, `solana_jupiter`, `solana_pumpfun` and others | `solana_trades`, `solana_positions` |
| sniper | `SNIPER` | `sniper` | none | `sniper_config` | `sniper_trades` |
| arbitrage | `ARBITRAGE` | `arbitrage` | 8084 | `arbitrage_config` | `arbitrage_trades`, `arbitrage_runtime_stats` |
| copy_trading | `COPY_TRADING` | `copy_trading` | 8088 | `copytrading_config` | `copytrading_trades`, `copy_leader_scores` |
| ai_analysis | `AI` | `ai_analysis` (pause: `ai`) | none | `ai_config` | `ai_trades`, `sentiment_logs`, `ai_feature_store` |
| polymarket | `POLYMARKET` | `polymarket` | 8089 | `polymarket_config` | `polymarket_trades`, `polymarket_signals`, `polymarket_signal_outcomes`, `polymarket_price_snapshots` |

## Paper or simulation only

| Module | Flag prefix | Port | Config type | Tables |
|---|---|---|---|---|
| trend_desk | `TREND_DESK` | 8108 | `trend_desk` | `trend_desk_fills`, `trend_desk_positions`, `trend_desk_equity` |
| stat_arb | `STAT_ARB` | 8104 | `stat_arb` | `stat_arb_trades`, `stat_arb_spread_state` |
| basis_desk | `BASIS_DESK` | 8103 | `basis_desk` | `basis_carry_suggestions` |
| clmm_lp | `CLMM_LP` | 8100 | `clmm_lp` | `clmm_shadow_positions` |
| options_vol | `OPTIONS_VOL` | 8097 | `options_vol` | `options_vol_suggestions`, `options_vol_surface` |
| yield_treasury | `YIELD_TREASURY` | 8098 | `yield_treasury` | `yield_treasury_advice` |
| intent_solver | `INTENT_SOLVER` | 8102 | `intent_solver` | `intent_fill_opportunities` |

## Safety and advice

| Module | Flag prefix | Port | Config type | Tables |
|---|---|---|---|---|
| dashboard | `DASHBOARD` | 8080 | writes all of them | `config_settings`, `config_history` |
| capital_guard | `CAPITAL_GUARD` | 8109 | `capital_guard`, `live_gate_config` | `capital_guard_state`, `capital_guard_events`, `edge_verdicts` |
| orchestrator_ai | `ORCHESTRATOR_AI` | 8106 | environment | `orchestrator_recommendations`, `circuit_breaker_events` |
| portfolio_allocator | `PORTFOLIO_ALLOCATOR` | 8107 | environment | `portfolio_allocations` |
| regime_allocator | `REGIME_ALLOCATOR` | 8091 | `regime_allocator` | `regime_snapshots`, `regime_allocation_proposals` |
| meta_controller | `META_CONTROLLER` | 8090 | `meta_config` | `meta_decisions`, `meta_calibration` |
| sentinel | `SENTINEL` | 8094 | `sentinel` | `sentinel_anomalies`, `sentinel_actions` |
| param_tuner | `PARAM_TUNER` | 8101 | `param_tuner` | `param_proposals`, `param_bandit_state` |
| advisor | `ADVISOR` | 8086 | `advisor_config` | `advisor_advice`, `advisor_sim_positions`, `advisor_portfolio` |

## Data and measurement

| Module | Flag prefix | Port | Config type | Tables |
|---|---|---|---|---|
| execution_quality | `EXECUTION_QUALITY` | 8092 | `execution_quality` | `tca_trade_costs`, `tca_scorecards` |
| treasury | `TREASURY` | 8093 | `treasury` | `treasury_snapshots` |
| market_data_warehouse | `MARKET_DATA_WAREHOUSE` | 8095 | `market_data_warehouse` | `market_candles`, `market_series` |
| catalyst_calendar | `CATALYST_CALENDAR` | 8096 | `catalyst_calendar` | `catalysts` |
| execution_gateway | `EXECUTION_GATEWAY` | 8099 | `execution_gateway` | `execution_gateway_sends` |
| smart_money | `SMART_MONEY` | 8105 | `smart_money` | `smart_money_wallet_events`, `smart_money_wallet_scores`, `smart_money_signals` |

`modules/backtest_replay/` has no process: `POST /api/backtest/replay` runs it. It replays stored
trades and cannot model market impact, so its counterfactual results are optimistic.
