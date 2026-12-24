# Shared engines

What `core/`, `config/` and `trading/` offer to the modules. Function docstrings have the details.

| File | What it answers | Who calls it |
|---|---|---|
| `core/dry_run.py` | Paper or live? Kill switch or pause set? | Every module at start; every live send |
| `core/live_gate.py` | May this module open a real position now? | RiskManager and the entry paths of dex, futures, solana, sniper, polymarket |
| `core/risk_manager.py` | Breakers, balance, size, token safety, budgets | Live entries of dex, solana, sniper, arbitrage, copy trading, AI |
| `core/allocation_guard.py` | Is there budget left for the module, its wallet group and the fleet? | RiskManager, live entries only |
| `core/engine.py` | The DEX trading engine | `modules/dex_trading/main_dex.py` |
| `core/llm_budget.py` | May I make another LLM call today? | AI and advisor |
| `core/heartbeat.py` | Is the event loop alive? | Every module; read by `main.py` |
| `core/db_maintenance.py` | Database connection settings, daily clean-up of telemetry | `main.py`, scripts |
| `core/evm_compat.py`, `core/pnl_tracker.py`, `core/pattern_analyzer.py` | Small helpers | several |
| `config/config_manager.py` | Settings from `config_settings` | most modules |
| `config/pool_engine.py`, `config/rpc_governor.py` | Which RPC endpoint or API key now? How fast may I ask? | all on-chain modules |
| `analysis/token_safety.py` | Honeypot, taxes, ownership of an EVM or Solana token | RiskManager, DEX |
| `trading/costs.py`, `trading/portfolio.py` | Fee, impact, tax and gas model; paper portfolio | DEX |
| `trading/executors/base_executor.py` | Sends DEX swaps and books them from receipts | DEX |
| `security/secrets_manager.py` | Decrypted credentials | all |
| `monitoring/module_stats.py` | Results per module | dashboard, Telegram |

## Order of a live entry

1. The strategy wants to buy and has sized the trade in USD.
2. `RiskManager.validate_trade(token, usd)`: `live_gate.entries_allowed`, circuit breakers, balance, size cap,
   allocation guard, then token safety. The first refusal ends it. An error is a refusal.
3. `should_skip_live(...)` right before the send.
4. The intent is stored before the order goes out, so a crash cannot lose a real position.
5. Send, then wait for the receipt or the exchange's answer. A timeout means "unknown", not "failed".
6. Book what really happened: amounts, fees, gas.

An exit goes through steps 3 to 6 only, and step 3 ignores a pause.

## RPC pool in short

```python
pool = await PoolEngine.get_instance()
url = await pool.get_endpoint('ETHEREUM_RPC')
# ... call it ...
await pool.report_success('ETHEREUM_RPC', url, latency_ms)
```

Also `report_failure`, `report_rate_limit`, and for key-based APIs `get_api_key` with `report_key_success`,
`report_key_rate_limit` and `report_key_failure`. Report every result, or the rotation is blind. Do not read RPC
addresses from the environment. Never log an endpoint address: many contain the key.
