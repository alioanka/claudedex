# DASHBOARD Module
## What it does
Web UI + REST API to watch and control every trading module. Runs on its own; no trading process is required. It places no orders itself.
## Entry point
`modules/dashboard/main_dashboard.py`, started by `main.py` (default enabled). App: `monitoring/enhanced_dashboard.py` (aiohttp). More routes: `monitoring/{auth,credentials,analytics,rpc_pool,test_runner}_routes.py`. Exit code 1 means a crash or failed start, 0 a requested stop. Also runs the Telegram digests and command polling.
## Environment
- `DASHBOARD_PORT` - default `8080`.
- `DASHBOARD_HTTPS` - `auto` (default: Secure cookies + HSTS when the request is https), `true`, `false`.
- `DASHBOARD_TRUSTED_PROXIES` - comma-separated IPs/CIDRs of your reverse proxy. `X-Forwarded-For/-Proto` are ignored from anyone else. Set it when a proxy is in front, or all clients share one login throttle.
- `DASHBOARD_CORS_ORIGINS` - origin allowlist; `*` is dropped.
- `TELEGRAM_ADMIN_IDS` - Telegram user ids allowed to run bot commands (the owner of a private notification chat is allowed too).
## Controls (`monitoring/control_plane.py`, shared with the Telegram bot)
- Kill switch `logs/.killswitch`, pause `logs/.pause_<module>`, restart `logs/.restart_<module>` (polled by `main.py`).
- `/api/bot/emergency-exit` first pauses the other modules, asks futures and solana to close, and dex, sniper and copy trading through `logs/.close_*` flags (time-boxed), then sets the kill switch and all pauses, then reports real positions that are still open. The order matters: the kill switch also blocks live closing orders.
- Sniper close buttons write `logs/.close_sniper_<trade_id>`; the sniper consumes the flag and sells. If nobody takes it within 15 s the flag is withdrawn and the API returns 503.
- There are no "reconcile" buttons any more: they closed rows with a random P&L (migration 168 tags those rows as excluded).
## Results (`monitoring/module_stats.py`)
Every P&L aggregate comes from here: USD, closed trades, `metadata.excluded` rows skipped, NaN treated as 0, live and paper never added together. Responses carry `basis` (`live` once a live trade exists, else `paper`); `?book=paper|live` overrides it on charts and analytics.
A module counts as online from its health port or runtime row, never from recent trades. Sentinel anomalies: `GET /api/sentinel/anomalies`, `POST /api/sentinel/anomalies/<id>/ack` (operator).
## Pages
UI conventions (`ui.css`, `ui.js`, `main.js`, `static/vendor`) are in `docs/dashboards.md`. Pages poll the REST API; there is no push channel.
## Security model
1. `auth/middleware.py`: every route needs a session except `/login`, `/api/auth/{login,logout}`, `/health`, `/static`. Fails closed: 503 when the database is down.
2. VIEWER can never send POST/PUT/DELETE/PATCH (except own password and logout). Mutating routes also carry `require_operator` or `require_admin`; a startup self-test logs any that do not.
3. CSRF double-submit header on every state change (`auth/csrf.py`).
4. Login: per-client throttle (5 failures / 15 min; IPv6 counts per /64) plus a temporary account lock that skips addresses the user logged in from before, so nobody can lock the owner out. TOTP codes work once. Passwords need 12+ characters.
5. Sessions: 1 h sliding, 7 days maximum, only a SHA-256 of the id is stored.
6. CSP and other headers in `auth/headers.py`. Only this server's own scripts, styles and fonts are allowed; vendor files live in `dashboard/static/vendor`.
7. Secrets: credentials are only stored encrypted (503 without a key), and returned masked. API errors and logs pass through `security/redaction.py`.
8. All config writes go through `_write_setting`: typed, audited in `config_history`, and admin-only for live/dry-run/autopilot style keys, everything in `capital_guard` and `live_gate_config`, server addresses, credentials and `target_wallets` (`_needs_admin`). Credentials are shown as `********`; sending that back keeps the stored value.

Admin-only: users, credentials, sensitive config, RPC endpoint list and edits, test runner, module lifecycle, dry-run mode, bot start/stop/restart/emergency-exit, proposal/orchestrator/allocation approvals, circuit-breaker clear, ML training, followed-wallet edits, clearing trades. Operators: closing positions, unblock, ordinary settings, reports, replays, endpoint tests.
## Exposure
docker-compose binds port 8080 to 127.0.0.1 unless `DASHBOARD_BIND` says otherwise. The production logs show constant scanning. Before opening it, put it behind a firewall, a VPN/SSH tunnel, or a TLS proxy (then set `DASHBOARD_TRUSTED_PROXIES`).
## Logs
`logs/dashboard/dashboard.log`, `dashboard_errors.log` - one redacted JSON object per line. `/api/logs` reads the tail of `logs/*/` (`monitoring/log_reader.py`).
## Accounts
`scripts/init_auth.py` creates `admin` and prints the password once; `scripts/unlock_admin.py` resets it.
