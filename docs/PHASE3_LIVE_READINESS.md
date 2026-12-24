# Going live, step by step

Read this with real scepticism: on 2026-12-24 no module has a PROVEN edge. Going live before that means
paying to test. If you do, use an amount you can lose completely.

## How the bot decides between paper and live

A LIVE entry needs every line of this list. Any one that says no, or cannot be read, stops it.

1. `.env`: `<MODULE>_DRY_RUN=false`, or `DRY_RUN=false` when the module has no line of its own.
2. Database: the module's `dry_run` row is false. Neither side can switch to live alone. Both are read when the
   module starts. Only Polymarket may have no such row; then `.env` alone decides.
3. The module's own live switches (table below).
4. No kill switch, no pause file.
5. `core/live_gate.py`: entries not frozen, capital_guard checked within 15 minutes, edge verdict not NEGATIVE, and
   either PROVEN or accepted by you with `live_gate_config.allow_unproven_<module>=true`.
6. `RiskManager.validate_trade` (futures: `FuturesRiskManager`; Polymarket: its own caps): circuit breakers, known
   balance, size caps, allocation budgets, token safety.

Exits skip 4 (pause) and 5 and 6 on purpose.

| Module | Own switches | Notes |
|---|---|---|
| dex | none | V2-style pools quoted in the native coin only |
| futures | `futures_config.entries_suppressed=false` | `futures_strategy.entries_suppressed` stops paper too. Test keys first on the exchange's testnet or demo account |
| solana | `solana_jupiter.jupiter_live_enabled` or `solana_pumpfun.pumpfun_live_enabled` | |
| sniper | `sniper_config.sniper_live_enabled=true`, `safety_check_enabled=true` | |
| arbitrage | `shadow_mode=false`, `live_execution_enabled=true` | Needs a receiver contract built from the current `contracts/` source, in `FLASH_LOAN_RECEIVER_CONTRACT_ETH`, `_ARB` or `_BASE` |
| copy_trading | an approved leader | |
| ai | `ai_config.direct_trading=true` | |
| polymarket | `shadow_mode=false`, `live_execution_enabled=true` | Set-up in `docs/POLYMARKET_GUIDE.md` |

Every other module has no order code. That includes options_vol: its hedges are placed by hand.

## Before the first live trade

- [ ] The module ran for weeks on paper with the settings you will use, and its log is free of repeating errors.
- [ ] `/module/capital_guard`: verdict PROVEN, or you can say why you accept an unproven one.
- [ ] The paper result survives without its best trade.
- [ ] `capital_guard.capital_base_usd` is the amount really at risk. The default is 400. The loss limits are
      percentages of it.
- [ ] `allocation_guard_config`: a budget above 0 for the module. **0 means no limit**, and futures, sniper and
      arbitrage start at 0. Check the wallet-group and total caps as well.
- [ ] `ORCHESTRATOR_AI_MODULE_ENABLED=true`: it runs the per-module daily loss breaker.
- [ ] A wallet or sub-account of its own, with a small balance. Futures and AI must not share an exchange account.
      Exchange keys: trading allowed, withdrawal forbidden, limited to the server's address.
- [ ] Keys stored on `/credentials`, `.encryption_key` backed up elsewhere, a fresh database backup.
- [ ] You have tried pause, freeze and `python scripts/emergency_stop.py` while on paper.
- [ ] Telegram or another alert reaches you.

## Switching on

1. Lower the trade size on the module's settings page to the smallest useful amount.
2. Set the module's own switches, then `dry_run` to false on its settings page (you type a word to confirm).
3. Set `<MODULE>_DRY_RUN=false` in `.env`. Leave `DRY_RUN=true` for all others.
4. `docker compose restart trading-bot`.
5. The page must say LIVE for this module only.
6. Compare the first ten trades with the exchange or a block explorer: amount, price, fee, and the P&L booked here.
   Pause if anything differs.

Approving a `to_live` proposal only does the `dry_run` part of step 2.

## Going back

Pause the module, wait until its positions are closed or close them, and only then set `dry_run` to true and restart.
A module on paper does not manage real positions.

## Known gaps

- No live order was sent during development of the current version. Exchange, chain, Jupiter and Polymarket calls were
  tested against fakes only.
- Two modules that ask the allocation guard at the same moment can both pass.
- On established Solana tokens the liquidity-lock rule of the token safety check may reject many live entries.
