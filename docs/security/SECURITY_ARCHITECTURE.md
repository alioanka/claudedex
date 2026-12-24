# Security architecture

What protects the keys and the money, and what does not. Handling keys day to day:
`docs/security/CREDENTIAL_MANAGEMENT_GUIDE.md`.

## Secrets

| Secret | Where | Protection |
|---|---|---|
| Wallet, exchange, API and bot keys | table `secure_credentials` | Encrypted with `.encryption_key` (Fernet, `security/encryption.py`) |
| Encryption key | `.encryption_key` on the host, mode 600 | Not in git, not in the image, not in database backups |
| Database and Redis passwords | `secrets/` as Docker secrets | Not in git, not in the image |
| RPC addresses and keys | `rpc_api_pool` and `.env` | Masked on the dashboard |
| Dashboard passwords | bcrypt | |
| Session tokens | stored hashed | A copy of the database contains no usable session |

`security/secrets_manager.py` looks in Docker secrets, its cache, the encrypted table, then the environment. The cache
is dropped when a credential changes.

`security/redaction.py` removes keys from log text. A module that logs raw HTTP errors must use it.

## Dashboard

- Listens on 127.0.0.1. The way in is an SSH tunnel, a VPN, or your own TLS proxy.
- Every route needs a login except `/health`, `/login`, `/api/auth/login` and static files. Changes need the operator
  role, sensitive ones admin; viewers cannot change anything. A start-up check lists change routes without a role check.
- CSRF token on every change, SameSite cookies, no foreign origins (`DASHBOARD_CORS_ORIGINS`), and a content security
  policy.
- Failed logins are limited by address and user name, and the limit survives a restart. Optional second factor (TOTP).
- `X-Forwarded-For` counts only from addresses in `DASHBOARD_TRUSTED_PROXIES`.

## Trading

- Two independent switches (environment and database) must agree before a module trades live.
- Unreadable state means no entry: `core/live_gate.py`, balances, budgets, capital_guard's age.
- The kill switch is a file and works without database or dashboard.
- Each new swap approval is for the needed amount, and slippage limits are enforced on-chain or at the exchange.

## What is not protected

- **The server itself.** Whoever is root there has the key, the database and the wallets. The keys are in the memory of
  running modules. Therefore: hot wallets with little money, separate wallets per use, exchange keys without
  withdrawal rights and bound to the server's address.
- No hardware wallet and no multi-signature.
- An old image or an old git commit that contained a secret keeps it. Removing the file does not help: rotate the key.
- `.env`, `.encryption_key` and a database dump in one place are equal to plain text. Store them apart.

## Known past leaks

Early versions put credentials into git and into container images. Any key from that time is burnt, even if it was
removed later: revoke it at the provider and create a new one.
