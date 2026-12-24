# CAPITAL GUARD module

Two jobs, no trading: a loss breaker over all modules together, and a verdict per
module on whether it makes money after costs. `core/live_gate.py` turns both into
one answer for LIVE entries. Paper entries and exits are never affected.

Entry: `main_capital_guard.py`, runs unless `CAPITAL_GUARD_MODULE_ENABLED=false`.
Health: `127.0.0.1:8109` (`CAPITAL_GUARD_HEALTH_PORT`), `/health` and `/status`.
Logs: `logs/capital_guard/`. Migration 155. It ignores the kill switch and pause
files on purpose: open positions can lose money while trading is stopped.

## Loss breaker (`core/breaker.py`, every 30 s)
Reads real closed trades and open real positions of dex, futures, solana, sniper,
arbitrage, copy_trading, ai, stat_arb and polymarket in one snapshot. Options premiums
are not covered (no settled result is recorded anywhere).

| Limit | Default | Counts |
|---|---|---|
| daily loss | 5% of `capital_base_usd` (400) | realised since 00:00 UTC plus the change in open losses |
| 7-day drawdown | 10% | from the best point of the window, open losses included |
| losing streak | 8 | real trades over all modules; gas-only failures do not count |

`*_limit_usd` adds an absolute limit; the tighter one wins, 0 switches one off. **Set
`capital_base_usd` to the real amount before going LIVE.**

A hit writes `logs/.entries_frozen` (JSON, atomic). It stays until the next UTC day;
if a limit is still exceeded then, it is extended. Deleting the file while the guard runs is
the operator's release: all counters restart from that moment. A file missing after a
guard restart is restored. A file made by hand (`touch`) freezes too and is never removed.
History: `capital_guard_events`; persisted counters: `capital_guard_state`.

Alerts (Telegram and log): freeze, release, no complete check for `stale_alert_minutes`,
real positions without a current valuation, changed verdicts. Solana, sniper and copy
positions are valued through `metadata.unrealized_usd` and `metadata.marked_at` (epoch).

## Edge verdicts (`core/evidence.py`, hourly, table `edge_verdicts`)
Net USD per closed trade, `metadata.excluded` rows left out, last 90 days or since
`evidence_since_<module>`. Set that key to now whenever a strategy changes; migration 155 set
it to the deploy time because the engines were rewritten.

- NEGATIVE: at least 30 trades and the 95% moving-block bootstrap interval is below 0.
- PROVEN: at least 50 trades over 14 days, interval above 0, profit factor 1.1,
  probabilistic Sharpe 0.95, and at least one losing trade.
- INCONCLUSIVE: everything else.

Real trades decide alone once there are 50, or as soon as they are NEGATIVE; before that paper and
real trades are pooled. PROVEN on paper is still only as good as the paper cost model.

## Live gate (`live_gate_config`)
`await entries_allowed(module, live)` refuses a LIVE entry when frozen, when the guard has
no good check in `max_guard_age_minutes` (15), when the verdict is NEGATIVE, or when it is
missing, older than `verdict_max_age_hours` (48) or INCONCLUSIVE without
`allow_unproven_<module>=true`. `require_edge_evidence=false` drops the verdict rules only.
Anything unreadable refuses. Settings are cached for 15 s, the freeze flag is not.

Tests: `tests/unit/test_g_guard_rules.py`, `tests/unit/test_g_guard_engine.py` (needs Postgres).
