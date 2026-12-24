# Repair wave G: report (2026-12-24)

Every module was read, repaired and started. The short answer to "does it make money": **not shown for any module.** Paper
is the default everywhere, and real-money entries of unproven modules are now refused unless an admin accepts the risk.

Current behaviour is described in the root `CLAUDE.md`. This file records what changed and how far to trust it.

## 1. What changed

| Module | Main repairs |
|---|---|
| dex | Pairs are found per chain; before, EVM chains got almost none. Fees, price impact, token tax and gas are in the P&L. New honeypot and tax checks. Live path uses correct units, looks unconfirmed transactions up instead of sending again, and replaces stuck ones with a higher fee. Pause no longer stops exits. Flash-loan contract pays out USDT-style tokens |
| solana | Paper fills come from real quotes plus network, failure and rent costs. Real positions are never closed on paper. Unknown swaps are looked up by signature. Tokens that can be frozen or are flagged are refused. Drift removed: the protocol is halted |
| sniper | Its results were random numbers and its safety check refused every token. Rewritten for Solana only |
| futures | Old momentum signal replaced by a daily trend and funding strategy with stop orders at the exchange. Correct fees, funding and position size. Positions survive a restart |
| ai | Exchange stops, reconcile, order stored before it is sent. Headlines are marked as untrusted for the LLM. Budget counter resets. Each score is stored with the later BTC move |
| copy_trading | Solana signing, reading of leader trades, prices and sell limits were wrong; exits were blocked. All repaired. Far fewer API credits per poll |
| arbitrage | V2 routes only, with all costs. No send after a failed simulation; receiver enforces a minimum profit. Triangular engine removed. Solana only observes |
| polymarket | Uses real order books and exact fees, settles trades, judges signals after costs. Baskets recorded only |
| stat_arb | Lost in research. Live path deleted, module parked |
| trend_desk (new) | Paper-only measurement of a trend and carry portfolio |
| capital_guard (new) | Stops new real entries after a loss limit; gives each module an edge verdict |
| advisor | Costs, currencies and stale prices in simulated P&L; no more duplicate positions; blocking calls moved off the event loop |
| orchestrator_ai, allocators, meta_controller, sentinel, param_tuner | Correct P&L columns, paper and live apart, no advice without enough trades. The loss breaker pauses a module instead of moving it to paper, which had left its positions unmanaged |
| options_vol | Forward price, correct side of the spread, matching expiries. Order code removed: advice only |
| basis_desk, clmm_lp, yield_treasury, treasury, catalyst_calendar, smart_money, execution_quality, regime_allocator, market_data_warehouse, intent_solver, execution_gateway, backtest_replay | Wrong assumptions, missing-data handling and clean stop repaired. No order code, except that execution_gateway can send what others hand it, and nobody does |
| dashboard, login | The Reconcile button closed positions with random profit; removed. Emergency exit closes first, then blocks. Escaping against injected token names. Roles, CSRF, session expiry, login limits, Telegram commands tied to user ids. Paper and real money are shown apart. One shared layout |
| platform | One supervisor that restarts forever and detects hangs. Image without secrets, not root. One dependency lock. One migration runner. Dashboard, Postgres and Redis on 127.0.0.1 |
| clean-up | Removed unused strategies, executors, order manager, event bus, analytics engine, two models that trained on synthetic data, and old scripts and guides. Training uses real closed trades or does not run |

Paper and live: both `.env` and the database must now say live. Before, one of them could decide alone.

Migrations 153 to 169 (with gaps) are new. None turns anything on.

## 2. Evidence for or against an edge

"Production logs" are the operator's paper logs of 2026-07-07 to 2026-07-09. They describe the **old** code.

| Module | Evidence | Reading |
|---|---|---|
| dex | 58 closed paper trades, average -0.07% before costs | Negative after costs; small sample |
| solana | 754 closes, mean -$0.132, 95% interval -$0.279 to -$0.016, profit factor 0.65 | Old engine lost. New one: no data |
| sniper | 0 trades | Unknown. Fixed costs of about 5% at the default size are a high bar |
| futures, old signal | 691 trades, -$171.15, profit factor 0.55; later 37 closes, -$25.91 | Lost, replaced |
| futures, new strategy | Replay with costs on $10,000. In sample 156 trades, +$8,006, profit factor 2.73. Out of sample 144 trades, +$3,537, profit factor 1.78, Sharpe 1.54, drawdown 8.6% | Not proven, see below |
| ai | 2 closed trades | Unknown |
| arbitrage | Hourly median about -97 bps on Ethereum; a V2 round trip needs about 65 bps before gas | Expect zero or less |
| copy_trading | 0 copies | Unknown |
| polymarket | 1,708 momentum signals, 0 arbitrages. Next price +2.9 points on average, before spread and fees and with selection bias | Not evidence |
| stat_arb | Sharpe -1.8 in sample and -1.6 out of sample after repair | Loses |
| trend_desk | Sharpe 0.92 in sample, 0.98 out of sample, drawdown 22.5%, about zero in 2026. Deflated Sharpe 0.72 for 8 trials, 0.30 for 118 | Interesting, unproven |
| advisor | 5 closed simulations: -6.24, -4.24, +0.24, +0.08, 0.00% | Too few; not positive |
| cash and carry | 0.9% a year on locked capital since 2025 | Below a savings account |
| smart_money | 708 ticks, 577 wallets, 0 signals | Unknown |

Why the futures replay is not proof:

- About 70% of the out-of-sample profit came from five trades.
- With at most 10 positions the out-of-sample profit factor falls to 1.29. With only 4 symbols the median Sharpe is 0.53.
- The symbols are those that still exist today, which flatters every result.
- The out-of-sample period was looked at more than once while the strategy was built.
- With about $300, positions are $17 to $20: below the exchange minimum for BTC and possibly ETH.
- futures and trend_desk use similar signals. Expect them to lose at the same time.

The futures figures were re-run on the final engine code; reproduce with `python -m research.futures_replay`. An independent rewrite of
the rules gave a lower out-of-sample profit factor, 1.70. The other methods, tables and negative results: `research/RESULTS.md`.

## 3. What was tested, and how

- Unit tests and tests against a real Postgres with the full schema. A repair normally has its own test.
- All migrations on an empty TimescaleDB 14 and on plain Postgres; a second run applies none.
- All 30 modules together under `main.py` on paper for 18 minutes on an empty database, then 11 minutes on the same
  database with open paper positions, exchanges and RPC blocked: no crash, no module grew by more than 2 MB after the first two minutes, all stopped
  cleanly. Every module recovered from cut database connections and a 50-second outage without a restart.
- The compose stack from an empty database: runs without root, answers `/health`, stops and starts again.
- DEX executor and flash-loan contract on a local EVM with test tokens.
- Dashboard in Chromium at desktop and phone width; every page, and login, pause, settings, exports, kill switch.
- Exchange, RPC, Jupiter, Polymarket, LLM and Telegram answers were **imitated**.

## 4. What was NOT verified

- No request reached a real exchange, chain, RPC, Jupiter, Polymarket, Telegram or LLM service. **No real order was ever
  sent with this code.**
- The committed `Dockerfile` as it is: Debian and PyTorch servers were blocked, so the test image lacked a few packages.
- The CI workflow on GitHub and the Kubernetes files.
- Migrations on a copy of the production database. Back up first.
- Running for days or weeks: memory, reconnects, log growth.
- Closing a real position through the emergency exit.
- Some contract and account addresses (Arbitrum and Base V2 routers, Raydium pool creation, private relay) come from
  memory. The code checks some of them at start and refuses on a mismatch.
- FOMC and CPI dates for 2027 come from search results, not from the official pages.
- Two modules that ask for budget at the same moment can both get it.
- The Solana token check may refuse most established tokens for live entries, because it wants locked liquidity.

## 5. What you have to do

1. **Rotate the Helius key.** An old script in this repository contained one. It is in the git history, so removing the file
   does not help. Revoke it at Helius.
2. **Telegram token.** An old document contained one that looked real. If it was, revoke it with BotFather.
3. **Encryption key.** An old security guide contained an example that looked like a complete key. If it was ever yours,
   rotate it: `docs/security/CREDENTIAL_MANAGEMENT_GUIDE.md`.
4. **Old images** contain `.env`, `.encryption_key` and `secrets/`. Delete them on the server and in any registry. If one was
   shared, rotate everything in it.
5. **Back up before the update**: `./scripts/full_backup.sh`, and copy `.encryption_key` separately.
6. **Dashboard access**: it now listens on 127.0.0.1. Use `ssh -L 8080:127.0.0.1:8080 <server>`.
7. **Everyone has to log in again** once. Check that your own account is an admin on `/users`.
8. **Telegram commands** need `TELEGRAM_ADMIN_IDS` in `.env` when alerts go to a group.
9. **FlashLoanArbitrage**: deploy the current contract again before any live arbitrage. The bot refuses older ones.
10. **PostgreSQL 14** is out of support since November 2026. Plan a move by dump and restore.
11. **Before any live trade**: set `capital_guard.capital_base_usd` and budgets above 0 in `allocation_guard_config` (0 means
    no limit), enable orchestrator_ai, and follow `docs/PHASE3_LIVE_READINESS.md`.
12. **Then wait.** Old results say nothing about the new engines. Judge after several weeks of new paper trades. Results may
    look worse than before, because costs are counted and invented numbers are gone.
