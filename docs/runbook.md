# Runbook

What to do when something is wrong. How to stop: `docs/OPERATIONS_GUIDE.md` section 5. Commands run on the
host in the repository root.

## 1. Real money is at risk right now

1. Press **Kill switch** on any page and type STOP. If the dashboard does not answer:
   ```bash
   docker compose exec trading-bot python scripts/emergency_stop.py --close
   ```
   Without the container: `python scripts/emergency_stop.py` on the host.
2. Read the answer. It lists real positions that are still open, and modules it could not check.
3. Close those by hand on the exchange or in the wallet. The kill switch stops the bot from selling them
   (futures and AI excepted).
4. Exit code 3 means the flag could not be written: `docker compose stop trading-bot`.

To start again: find the cause, delete `logs/.killswitch` and the `logs/.pause_*` files you no longer want,
then `docker compose restart trading-bot`.

## 2. A stolen or leaked key

1. Kill switch, as above.
2. Move the funds to a wallet made on another machine. `scripts/withdraw_funds.py --to <address> --amount all`
   shows the plan for native coins on one EVM chain; it sends only with `--confirm`.
3. Revoke exchange and API keys at the provider.
4. Store new keys: `docs/security/CREDENTIAL_MANAGEMENT_GUIDE.md`.
5. If `.encryption_key` or an old image containing it may have leaked, treat every stored credential as leaked.

## 3. Locked out of the dashboard

```bash
docker compose exec trading-bot python scripts/unlock_admin.py                 # new password, printed once
docker compose exec trading-bot python scripts/unlock_admin.py --disable-2fa   # authenticator lost
```

`--username NAME` picks another user. All sessions of that user end.

The page does not open at all: it listens on 127.0.0.1 only. Use the SSH tunnel
(`docs/DEPLOYMENT_GUIDE.md` section 2). A wrong password five times blocks your address for 15 minutes.
"CSRF token missing" after an update: reload the page.

## 4. A module is down or silent

1. `docker compose ps`, then `/modules`.
2. `logs/<module>/` has the reason, its start-up output included. `logs/orchestrator.log` shows restarts.
3. The bot retries after 5, 15, 60, 300 and 900 seconds and never gives up. To retry now:
   `touch logs/.restart_<key>`, where key is the `module_key` in `main.py` (AI is `ai_analysis`).
4. "Hung" in `orchestrator.log` means the event loop did not run for 15 minutes.
5. The whole container died: `docker inspect trading-bot --format '{{.State.OOMKilled}}'`. If true, run fewer
   modules or raise `BOT_MEM_LIMIT`.

## 5. LIVE entries are refused

The refusal reason is in the module's log. In this order:

| Reason | Do |
|---|---|
| kill switch, pause | sections 1 and 4 |
| `.entries_frozen` | Read the file: it says which limit. It clears at the next UTC day. Delete it only if you know why it fired |
| capital_guard is not watching losses | Start or restart `capital_guard`; look at `logs/capital_guard/` |
| evidence says the module loses money | Correct behaviour. It cannot be overridden |
| edge evidence is missing or inconclusive | More paper trades, or accept the risk with `live_gate_config.allow_unproven_<module>` |
| balance unavailable | RPC, wallet key or exchange permission problem |
| allocation or budget | `/config/allocation_guard_config` |

## 6. The module says DRY RUN but you wanted LIVE

Both must say false: `<MODULE>_DRY_RUN` (or `DRY_RUN`) in `.env`, and the module's `dry_run` setting. Then
restart. An unreadable database at start also means paper until the next restart.

## 7. RPC and API errors

- `/settings/rpc-api` shows health, rate limits and the module that causes them.
- HTTP 429: the account's quota is used up. Two keys of one account share it. `docs/RPC_API_KEYS_GUIDE.md`.
- HTTP 401 or 403: key wrong, expired or plan too small.
- Test all: `docker compose exec trading-bot python scripts/test_rpc_pool.py`. Database tables: `rpc_api_pool`,
  `rpc_api_usage_history`.

## 8. A transaction hangs or a position does not match

- Pause the module, then look the wallet up in a block explorer.
- DEX: a transaction that is not mined within 45 seconds is replaced with a higher fee by itself. If the log says that
  failed, replace or cancel it in a wallet: it blocks all later ones of this wallet, also of other modules.
- Do not delete the row of a real position to "fix" it. The bot would then neither protect nor sell it.
- Futures: compare with the exchange's position list. The engine places stop orders at the exchange, so these
  work without the bot.
- Polymarket `live_unwind_failed`: one leg could not be sold back. Sell or hold it by hand
  (`docs/POLYMARKET_GUIDE.md`).
- Arbitrage: `python scripts/arb_engine_health.py` in the container sums up its state.

## 9. Database

- Disk full: old telemetry is deleted daily; `docker system df` shows images and build cache.
- Migration error at start: the container stops on purpose. The log names the file. Restore the backup or fix
  the data; do not edit an applied migration.
- "duplicate key" on an id column after a restore: `python scripts/reset_db_sequences.py` in the container.
- Clear a module's trades: `python scripts/clear_trade_records.py --list`, then `--module NAME --dry-run`, then
  without `--dry-run`. Back up first. It also deletes the evidence the edge verdict rests on.

## 10. After an incident

Write down: when, what was lost, what you saw first, the cause, and the change that prevents it. A change of
code gets a test.
