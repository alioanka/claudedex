# Logs

Every module writes to its own directory under `logs/`, which is mounted from the host.

| File | Content |
|---|---|
| `logs/orchestrator.log` | Starts, restarts, hangs, clean-up |
| `logs/<module>/<name>.log` | Everything from INFO up |
| `logs/<module>/<name>_errors.log` | ERROR and up (some modules: WARNING and up) |
| `logs/<module>/stderr.log` | What a module printed without a logger, crashes included |

Directory names equal the module directory, for example `logs/futures_trading/`, `logs/ai_analysis/`. The dashboard
writes one JSON object per line. Files rotate at 2 to 10 MB with 2 to 5 old copies. Container output rotates at
3 x 50 MB (`docker compose logs trading-bot`).

`/logs` on the dashboard shows the tail of these files.

## Flag files

Also in `logs/`, and not logs: `.killswitch`, `.entries_frozen`, `.pause_<key>`, `.restart_<key>`. Do not copy them to
another machine or restore them from a backup without thinking.

## Rules for code

- INFO: something happened that an operator may want to know. DEBUG: everything per candidate or tick.
- WARNING: recovers alone, but look if it repeats. A refused trade is INFO or WARNING, not ERROR.
- ERROR: something was lost or needs action. CRITICAL: money or protection is at risk.
- Repeating messages are throttled.
- No keys, tokens, passwords or endpoint addresses. Exceptions from HTTP clients often contain the full address: log
  the exception type, or pass the text through `security/redaction.py`.
