# FUTURES module
Trend + funding-carry on USDT perpetuals (Binance or Bybit, isolated margin). Paper by default; paper and live share the code.

`main_futures.py` starts and retries, `core/futures_engine.py` trades, `core/trend_carry.py` scores (pure functions), `exchanges/perp_client.py` is the only exchange access (ccxt; also used by the AI module), `futures_risk_manager.py` holds the loss limits. Logs: `logs/futures_trading/`. Control API: `FUTURES_HEALTH_PORT` 8081. It can close positions and unblock trading without authentication, so it listens on loopback; the dashboard and the emergency stop use it. Do not set `FUTURES_HEALTH_HOST` to a public address.

## Strategy
Once a day, on closed daily candles: `score = 0.5 * mean(sign of return over 7, 14, 30, 90 days) + carry`. Carry is +1 for the quarter of the universe with the lowest funding over the last 7 days, -1 for the highest. Enter when `|score| >= entry_score`, exit when the sign turns. The stop is 3 x daily ATR. Size risks `atr_risk_pct` of capital at the stop, whatever the leverage. There is no take-profit and no time limit: the edge, if it is real, is in a few long moves.

## Evidence and limits
Engine code replayed on 20 symbols of 1h Binance data, taker fee 5 bp, slippage 2 bp (stops 10 bp), actual funding, $10k fixed capital, max 5 positions. Reproduce with `python -m research.futures_replay` (after `python -m research.data`). An independent rewrite of the rules gave 153 trades, PF 2.39 in sample and 145 trades, PF 1.70 out of sample.

| | trades | net | PF | Sharpe | max DD |
|---|---|---|---|---|---|
| 2022-04 to 2024-12 (in sample) | 156 | +$8,006 | 2.73 | 1.50 | 6.8% |
| 2025-01 to 2026-11 (out of sample) | 144 | +$3,537 | 1.78 | 1.54 | 8.6% |

The former momentum signal on the same data: gross +0.004% per trade against 0.14% costs, PF 0.80 out of sample. It was removed.

Read the table with care:
- The symbols are today's survivors, and the out-of-sample period was looked at more than once.
- The five best trades made about 70% of the out-of-sample profit. Expect long losing stretches.
- Carry did most of the work (out-of-sample Sharpe 1.84 alone, trend 0.24 alone).
- With 4 symbols the median Sharpe is 0.53, with a random half of the universe 1.38. Keep the universe wide.
- Never proven live. Around 75 trades a year, so weeks of paper trading prove little either way.
- With $300 capital a position is about $17-20. That is below the exchange minimum for BTC and possibly ETH, which are then skipped.

## Going live
All of these: `DRY_RUN=false`, `futures_config.dry_run=false`, `futures_config.entries_suppressed=false`, API keys, and an open live gate. Each entry also has to fit the allocation guard, which counts notional value, not margin. Withdrawals are never needed on the key.

## Rules the code keeps
- A live entry is recorded in `futures_positions` before the order, and gets a reduce-only stop held by the exchange. If the stop cannot be placed, the position is closed.
- An order that timed out keeps its row until two reconciles have not seen it, because it may still fill.
- Exits are always possible: pause, kill switch and suppressed entries block entries only.
- `dry_run` is read at startup. After a restart in paper, a live position on record is not managed: only its exchange stop protects it, and its symbol is not traded. The same holds after a change of `exchange` or `testnet`. Close it first.
- A live position is booked as closed only after the exchange confirms it is flat, at the real fill.
- Positions survive restarts; every 2 minutes they are reconciled with the account.
- `net_pnl = pnl (gross, after slippage) - fees + metadata.funding_usd`. Report `net_pnl`.

## Settings (`config_settings`, reloaded while running)
- `futures_strategy`: `trend_lookback_days`, `carry_lookback_days`, `entry_score`, `stop_atr_multiplier`, `max_stop_pct`, `min_stop_cost_multiple`, `signal_universe`, `min_universe`, `entries_suppressed` (paper and live)
- `futures_position`: `capital_allocation`, `atr_risk_pct`, `max_positions`, `max_position_pct`, `max_position_usd`
- `futures_risk`: daily loss, consecutive losses, cool-off, per-symbol tiering and rolling gate
- `futures_leverage`, `futures_pairs`, `futures_funding`, `futures_general` (`exchange`, `testnet`; read at startup)

An invalid value is logged and replaced by its default. Migration 161 seeds the new keys.
