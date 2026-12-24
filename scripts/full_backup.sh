#!/bin/bash
# Dump the database to backups/, keep the newest $KEEP dumps (default 14).
# Run on the docker host. Restore into an empty database with:
#   docker exec -i trading-postgres sh -c 'pg_restore -U "$(cat /run/secrets/db_user)" -d tradingbot' < FILE
#
# Stored credentials stay encrypted in the dump, so .encryption_key and .env are
# deliberately NOT copied here: keep them somewhere else.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."

KEEP=${KEEP:-14}
mkdir -p backups
FILE="backups/tradingbot_$(date -u +%Y%m%dT%H%M%SZ).dump"
trap 'rm -f "$FILE.part"' EXIT
docker exec "${POSTGRES_CONTAINER:-trading-postgres}" \
    sh -c 'pg_dump -Fc -U "$(cat /run/secrets/db_user)" -d tradingbot' > "$FILE.part"
mv "$FILE.part" "$FILE"
ls -1t backups/tradingbot_*.dump | tail -n +"$((KEEP + 1))" | xargs -r rm --
echo "Wrote $FILE ($(du -h "$FILE" | cut -f1)). Copy it off this machine."
