# Deployment guide

From an empty Linux host to a running bot on paper. Daily use: `docs/OPERATIONS_GUIDE.md`.
Incidents: `docs/runbook.md`. Commands run from the repository root.

## 1. What you need

- Docker Engine with Compose v2, git, and about 8 GB of RAM. The bot container is limited to 6 GB
  (`BOT_MEM_LIMIT` in `.env`) and 3 CPUs.
- Outbound HTTPS. No inbound port: the dashboard listens on 127.0.0.1 only.

| Container | Image | Published on the host |
|---|---|---|
| `trading-postgres` | `timescale/timescaledb:latest-pg14`, or `POSTGRES_IMAGE` | 127.0.0.1 only |
| `trading-redis` | `redis:7-alpine` | 127.0.0.1 only |
| `trading-bot` | built from `Dockerfile` | `${DASHBOARD_BIND:-127.0.0.1}:8080` |

PostgreSQL 14 has had no security fixes since November 2026. Moving to a newer major version needs a
dump and restore into a new volume; changing the image tag alone does not work. Take a backup first.

## 2. First start

```bash
./scripts/setup_secrets.sh          # secrets/db_user, db_password, redis_password (generated)
./scripts/setup_encryption_key.sh   # .encryption_key, mode 600
cp .env.example .env                # DRY_RUN=true is the default
docker compose up -d --build
docker compose logs -f trading-bot
docker compose exec trading-bot python scripts/init_auth.py
```

`init_auth.py` creates the user `admin` and prints the password once. Existing installations keep
their users.

Back up `.encryption_key` somewhere other than the database backups. Without it no stored credential
can be read; with it and a database dump, all of them can.

Open the dashboard from your own computer:

```bash
ssh -L 8080:127.0.0.1:8080 <server>
```

then http://localhost:8080. For permanent access use a VPN or a reverse proxy with TLS on the same
host, and set `DASHBOARD_TRUSTED_PROXIES` to the proxy's address and `DASHBOARD_CORS_ORIGINS` to the
public origin. `DASHBOARD_BIND=0.0.0.0` publishes the page without TLS: only behind a firewall that
admits your own addresses. Docker bypasses `ufw` rules for published ports.

## 3. Where settings live

| Kind | Place | Takes effect |
|---|---|---|
| Module flags, ports, `DRY_RUN` | `.env` | `docker compose restart trading-bot` |
| Strategy and risk settings | database, edited on the dashboard | on the module's next reload; a page says so when it needs a restart |
| Keys and tokens | database, encrypted, page `/credentials` | after the module restarts |
| Database and Redis passwords | `secrets/` | with the containers. Changing the file does not change an existing database password |

At start the container copies `.env`, `.encryption_key` and `secrets/` for the bot, takes over `logs/`,
`data/` and `models/`, and then drops root. It runs as the owner of `data/`, or as uid 10001 if that
is root.

## 4. Migrations

`scripts/docker-entrypoint.sh` runs `scripts/migrate_database.py` before the app on every start.
A failing migration stops the start. Applied files are recorded and skipped. By hand:

```bash
docker compose exec trading-bot python scripts/migrate_database.py
```

Migrations only go forward. Numbers have gaps on purpose.

## 5. Check that it works

```bash
docker compose ps                                                  # trading-bot is "healthy"
curl -s http://127.0.0.1:8080/health
docker compose exec trading-bot curl -s http://127.0.0.1:8109/status   # capital_guard
bash scripts/preflight.sh                                          # database, migrations, what is set to LIVE
```

The top bar of every dashboard page must say DRY RUN. The port of each module is in the root
`CLAUDE.md`; only 8080 is reachable from the host.

## 6. Turning on a module

Set `<MODULE>_MODULE_ENABLED=true` in `.env`, run `docker compose restart trading-bot`, and look at
`/modules` and `logs/<module>/`. Start with few modules and give each some weeks on paper. Going live is
a separate procedure: `docs/PHASE3_LIVE_READINESS.md`.

## 7. Update

```bash
./scripts/full_backup.sh
git pull && docker compose up -d --build
docker compose logs --since 10m trading-bot | grep -iE "error|migration"
```

The update that introduced hashed sessions logs everyone out once. If the dashboard no longer answers on
the server's public address after an update, that is the new default: use the tunnel from section 2.

Images built before `.dockerignore` excluded them contain `.env` and `.encryption_key`. Remove those
images, and if one was ever pushed or shared, rotate every key in it:

```bash
docker image prune -a      # removes all images no container uses
```

## 8. Rollback

1. `docker compose stop trading-bot`. Real positions stay open on the exchange or chain.
2. `git checkout <previous tag or commit>`, then `docker compose up -d --build`.
3. If an older version cannot work with the newer schema, restore the dump from step 7 into an empty
   database. The command is at the top of `scripts/full_backup.sh`.

Never run `docker compose down -v`: `-v` deletes the database volume.

## 9. Backups

`./scripts/full_backup.sh` writes `backups/tradingbot_<time>.dump` and keeps the newest 14
(`KEEP=30 ./scripts/full_backup.sh` keeps 30). Run it from cron and copy the files to another machine.
It does not copy `.env` or `.encryption_key`. Try a restore once before you need it.

## 10. Kubernetes

`kubernetes/` holds a deployment, a service, an ingress and two secret templates. They expect Postgres
and Redis in the cluster. Copy `secret.yaml.template` to `secret.yaml` (ignored by git), fill it in, set
your image, and apply. Keep `replicas: 1`: two instances would trade the same wallets twice. These
manifests have not been tried on a real cluster.
