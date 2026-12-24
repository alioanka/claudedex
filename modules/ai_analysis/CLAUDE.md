# AI module
Scores crypto headlines with an LLM and can trade the verdict on perpetuals. Paper by default.

`main_ai.py` starts and retries, `core/sentiment_engine.py` decides and trades, `core/ai_provider.py` is the only paid call, `core/news.py` fetches and cleans headlines, `core/confirmation_signal.py` checks the price tape, `core/prompt_bandit.py` picks a prompt style (off by default). Orders and prices go through `modules/futures_trading/exchanges/perp_client.py`. No health server; it writes `ai_runtime_stats`. Logs: `logs/ai_analysis/` (`claude_api.log` and `openai_api.log` hold one line per call).

## Edge: unproven
Production logs (three days) show 2 closed paper trades, which says nothing. Every score is stored in `sentiment_logs` with the BTC price, and once a day the engine reports the correlation of past scores with the next 24h return (`ai_runtime_stats.signal_quality`). Judge by the number of days, not of scores, since they overlap. Do not go live before that figure is clearly positive over months.

## Cycle
Every `analysis_interval` minutes: headlines from the last 24h (CoinDesk and CoinTelegraph RSS; CryptoCompare and CryptoPanic with a key). Unchanged headlines reuse the last verdict for up to 2 hours without a paid call. A verdict opens at most `ai_max_positions_per_signal` positions in total. A failed or malformed answer is a failure, never a neutral or guessed score.

## Rules the code keeps
- Headlines are untrusted: cleaned, screened for injections, sent as a JSON array the prompt declares to be data, and the answer must fit a schema and range. The worst a headline can do is move a score inside [-1, 1].
- Two budgets: `daily_budget_usd` per UTC day (in memory, so a restart resets it) and the bot-wide call limit in `core/llm_budget.py` (on disk).
- Keys and provider error texts are never logged.
- Exits always work. A live position is closed for real under a pause, the kill switch, or after a switch to paper. An operator closes a position with the file `logs/.close_ai_<trade_id>`.
- Live entries: recorded before the order, isolated margin, a stop held by the exchange, refused when the account already holds that symbol. Positions survive restarts.
- `profit_loss` is net of fees, slippage and funding; `metadata` holds `gross_pnl_usd`, `fees_usd`, `funding_usd`. For open rows it is the marked value.

## Going live
All of these: `DRY_RUN=false`, `ai_config.dry_run=false`, `ai_config.direct_trading=true`, exchange keys, and approval of each entry by `RiskManager.validate_trade`. Without a RiskManager live entries are refused.

## Settings (`config_type='ai_config'`, reloaded every cycle; an invalid value keeps the previous one)
- Models: `ai_provider` (openai, anthropic, both), `claude_model` (default `claude-haiku-5-5`; `claude-sonnet-5-6` and `claude-opus-5-6` cost 20 and 40 times more), `openai_model`, `daily_budget_usd`. The other provider is used when the first one fails.
- Entries: `direct_trading` (paper too), `confidence_threshold` (compared with |score|), `ai_symbols`, `ai_max_positions`, `ai_max_positions_per_signal`, `max_daily_trades`, `trade_cooldown` (minutes), `trade_amount_usd`, `ai_trade_amount_max_usd`, `leverage` (capped at 3), `ai_confirmation_*`
- Exits: `take_profit_pct`, `stop_loss_pct` (either sign), `max_hold_hours`, `ai_reversal_min_score` (0 = off)
- Loss limit per UTC day: `daily_loss_breaker_pct` of `amount x ai_max_positions`, or `daily_loss_limit` USD if lower
- `quorum_required`, `quorum_max_disagreement`, `bandit_enabled`, `bandit_epsilon`, `futures_exchange` (read at startup)

## Why no trades?
`grep '\[ai-skip\]' logs/ai_analysis/ai.log` or `GET /api/ai/diagnostics`. The dashboard parses the line `[ai-skip] reason=R conf=N sentiment=N [symbol=X]`; keep its shape. The usual reason is `direct_trading_off`.
