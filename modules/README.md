# modules/

One directory per module. `main.py` starts each enabled one as its own process.

- Overview and evidence: the root `CLAUDE.md`. Tables, ports and config types: `docs/MODULE_CATALOG.md`.
- Details: `modules/<name>/CLAUDE.md`.

Shared code, not modules: `solana_strategies/` (Solana RPC and Jupiter clients, paper fills,
RugCheck), `backtest_replay/` (called by the dashboard), `base_module.py` (base class of the copy
trading engine).

## Adding a module

1. `modules/<name>/main_<name>.py`: log to `logs/<name>/`, call `core.heartbeat.start_heartbeat()`
   (without it a hang goes unnoticed) and `core.dry_run.start_killswitch_poller()`, and serve
   `/health` and `/status` on 127.0.0.1.
2. A `ModuleProcess` entry in `main.py`, with a flag that defaults to off, and the flag and port in
   `.env.example`.
3. A migration for its tables and `config_settings` defaults. Nothing live is seeded as true.
4. If it can trade: `should_skip_live` right before every send, `RiskManager.validate_trade` before
   every live entry, and no gate on exits. Add it to `TRADING_MODULES` and `LIVE_POSITION_TABLES`
   in `monitoring/control_plane.py`, to `_MODULE_QUERIES` in
   `modules/orchestrator_ai/core/orchestrator_engine.py`, and to `core/allocation_guard.py`.
5. Tests in `tests/unit/`, and a `CLAUDE.md` that says what is not proven.
