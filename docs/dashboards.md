# ClaudeDex Dashboard Reference

Page map, UI conventions, login flow and the routes that change something. Pairs with `modules/dashboard/CLAUDE.md`
(module overview) and `docs/runbook.md` (operational procedures).

## 1. Page map

Routes are registered across `monitoring/enhanced_dashboard.py`
and `monitoring/auth_routes.py` /
`credentials_routes.py` / `analytics_routes.py` / `rpc_pool_routes.py`.

Principles: one home (`/control-center`), one cross-module chart page
(`/analytics`), one module-control hub (`/modules`), one approvals inbox
(`/proposals`), one settings engine (`/config`). Per trading module:
exactly 5 pages. Every retired URL 302s to its successor (no 404'd
bookmarks).

### Navigation

`templates/base.html` holds the whole navigation as data: the sidebar sections
**Overview / Trading / Intelligence / Operations / Settings** and, per module, the
tab row. Add a page there, nowhere else. The top bar shows on every page the mode
(DRY RUN / LIVE / MODE UNKNOWN, never guessed), running engines, the alerts drawer
and the **Kill switch**, which acts only after typing STOP.


| Entry | Path | Description |
|---|---|---|
| Control Center | `/control-center` | Home (`/` 302s here). Runtime badges, per-module PnL, pause/restart/Go-LIVE, cross-module table, meta decisions. |
| Analytics | `/analytics` | THE cross-module chart/risk page (analytics_routes). |
| Modules | `/modules` | One table of all modules: state, mode, P&L in the module's own currency, pause/resume, restart, go live/dry, settings. |
| DEX / Futures / Solana / Sniper / Copy / Polymarket | `/<mod>/{dashboard,positions,trades,performance,settings}` | Standard 5-page set. Copy keeps Discovery + Wallet Monitor + Leaders extras; Arbitrage has 4 pages (no Positions by design); Polymarket settings = `/config/polymarket_config`. |
| Financial Advisor | `/advisor/{dashboard,advice,simulations,portfolio,kap,settings}` | 6 pages. |
| AI Analysis | `/ai/{dashboard,sentiment,performance,settings,logs}` | 5 pages. |
| Intelligence & Ops, Trend Desk, Capital Guard | `/module/<key>` | Generic panels; settings via `/config/<type>`. |
| Proposals | `/proposals` | Single approvals inbox: advisory proposals + Orchestrator AI recs (`#orchestrator`) + portfolio allocation (`#allocation`). |
| Help | `/help` | Deploy & use guide. |
| All Settings | `/config`, `/config/{type}` | Canonical typed settings engine (docs + audit trail). |
| Telegram / RPC-API / Wallet Balances / Credentials / Trade Ledger / Logs / Backtest Replay | `/telegram/settings`, `/settings/rpc-api`, `/wallet-balances`, `/credentials`, `/simulator`, `/logs`, `/backtest-replay` | System pages. |

Off-sidebar but live: `/settings` (account page, user-avatar menu only),
`/users` (admin only: roles, passwords, two-factor), `/test-runner`
(admin-only dev/QA tool), `/arbitrage/positions` (inline explainer).

### Redirects from old addresses

| Old URL | → Redirect | Why |
|---|---|---|
| `/` | 302 `/control-center` | four overview pages computed disagreeing portfolio totals |
| `/full-dashboard` | 302 `/control-center` | duplicate chart set |
| `/dashboard` | 301 `/dex/dashboard` | pre-F5 legacy alias |
| `/trades`, `/positions`, `/performance` | 302 `/dex/{trades,positions,performance}` | unprefixed legacy DEX aliases |
| `/reports`, `/dex/reports`, `/analysis`, `/dex/analysis` | 302 `/dex/performance` | legacy DEX pages folded into performance |
| `/backtest`, `/dex/backtest` | 302 `/backtest-replay` | superseded by the maintained replay simulator |
| `/module-control` | 302 `/modules` | duplicate lifecycle controls |
| `/pro-controls` | 302 `/modules` | duplicated controls |
| `/orchestrator` | 302 `/proposals#orchestrator` | approvals consolidated |
| `/allocation` | 302 `/proposals#allocation` | approvals consolidated |
| `/global-settings` | 302 `/config/allocation_guard_config` | accordion duplicated /config; guard keys live there |
| `/modules/{name}`, `/modules/{name}/details` | 302 `/module/{name}` | old detail page superseded by generic panels |
| `/modules/{name}/configure` | 302 `/config/{name}_config` | template never existed (was a 500) |

### UI conventions

| File | Role |
|---|---|
| `static/css/ui.css` | The design system. Loaded after page styles. Colours only through its tokens: `--accent-*` for text, `--solid-*` for filled backgrounds, `--soft-*` for tints. |
| `static/js/ui.js` | Shared helpers, loaded in `<head>`: escaping, CSRF-aware `fetch`, `apiGet/apiPost`, toasts, dialogs, money/price/time formatting, CSV export, chart defaults. |
| `static/js/main.js` | Shell: mode badge, engine count, banners, alerts drawer, kill switch, menus. |
| `static/js/dry_run_widget.js` | DRY RUN / LIVE switch on the module settings pages. |
| `static/js/settings_form.js` | Builds the settings pages of solana, sniper, futures, AI, arbitrage, copy trading and advisor from a list of keys. Real-money switches need a typed LIVE; keys the server did not store are named. |
| `static/vendor/` | Bootstrap 5.3.2, Chart.js 4.4.0 (+ date-fns adapter 3.0.0), Font Awesome 6.4.0, from the npm registry. No page loads code from another host. |

Rules (guarded by `tests/unit/test_g_ui_templates.py`):

- Token names, headlines and log lines are attacker-controlled. In `innerHTML` use
  `escHtml(x)`, inside a quoted argument of an `on*` attribute `escJs(x)`, for links `safeUrl(x)`.
- No `alert/confirm/prompt`; use `showToast`, `uiConfirm`, `confirmDialog({typed: 'WORD'})`.
  Going live always runs through `confirmGoLive(name)`.
- Money through `fmtUsd`/`formatCurrency`, token prices through `formatPrice`. Never add up
  different currencies, or paper and real results.
- A failed request shows an error state; it is never shown as zero, offline as running, or unknown as dry run.

## 2. Auth flow

```
GET /login -> page sets csrf_token cookie (httponly=false; double-submit pattern)
POST /api/auth/login {username, password}
  on success: sets session_id cookie (httponly=true, secure=DASHBOARD_HTTPS, samesite=Lax)
  on failure: 401

Subsequent requests:
  - GET  /<page>           requires valid session_id (auth_middleware_factory)
  - POST/PUT/DELETE /api/* require session_id AND X-CSRF-Token matching the
                           csrf_token cookie
  - /api/bot/*, /api/credentials/*, /api/settings/sensitive/*, /api/auth/users/*
    additionally require the admin role; other changes need operator or admin

POST /api/auth/logout invalidates the session and clears cookies.
```

The initial admin password is generated by `scripts/init_auth.py` and
printed once. Lost access: `docs/runbook.md` section 3.

## 3. Settings pages

A module's settings page writes to `config_settings` through the API and never to `.env`. A Guide tab or section explains
the settings. `/config/<type>` shows every key of a type with its description, range and change history, so a new key
needs a migration with a description but no page of its own.

Pages refresh by polling the REST API. There is no Socket.IO server any more.

## 4. State-changing API routes

All POST/PUT/DELETE calls require `X-CSRF-Token`.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| POST | `/api/auth/login` | none | login |
| POST | `/api/auth/logout` | session | logout |
| POST | `/api/auth/change-password` | session | rotate own password |
| POST/PUT/DELETE | `/api/auth/users[/{id}]` | admin | user CRUD |
| POST | `/api/bot/start` | admin | resume all trading modules (kill switch stays) |
| POST | `/api/bot/stop` | admin | pause all trading modules |
| POST | `/api/bot/restart` | admin | restart |
| POST | `/api/bot/emergency-exit` | admin | asks futures, solana, dex, sniper and copy trading to close, sets the kill switch, reports what stayed open |
| POST | `/api/modules/{name}/dry-run` | admin | `{"dry_run": bool}`, used at the next module start |
| POST | `/api/modules/{name}/restart` | admin | writes `logs/.restart_<key>` |
| GET | `/api/bot/status` | session | `{dry_run, modules, ...}` — DEX process state |
| POST | `/api/modules/{name}/start,enable` / `disable` | admin | same as resume / pause |
| POST | `/api/modules/{name}/pause` | admin | writes `logs/.pause_{name}` |
| POST | `/api/modules/{name}/resume` | admin | deletes the flag file |
| GET/POST | `/api/credentials` | admin | list / add encrypted secret |
| GET | `/api/credentials/stats` | admin | aggregate of `config_sensitive` |
| GET/PUT/DELETE | `/api/credentials/{key}` | admin | per-secret CRUD (read returns metadata, not the value) |
| POST | `/api/credentials/import-env` | admin | one-shot `.env` migration |
| POST | `/api/credentials/validate` | admin | validate all credentials |
| POST | `/api/trades/clear/{module}`, `/api/trades/clear-all` | admin | wipe trades (audit-sensitive) |
| GET | `/api/settings/sensitive/list` | admin | list sensitive keys |
| GET/POST/DELETE | `/api/settings/sensitive[/{key}]` | admin | sensitive-key CRUD |

## 5. See also
- `modules/dashboard/CLAUDE.md` — module-level overview
- `docs/runbook.md` — emergency-stop UI behaviour, killswitch mechanics
- `docs/engines.md` — shared engines
- `docs/security/SECURITY_ARCHITECTURE.md` — what protects the dashboard
