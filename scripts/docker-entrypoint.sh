#!/bin/sh
# As root: copy the mounted secrets, take over the data directories, then drop
# every privilege. After that: apply migrations (retries while Postgres starts)
# and exec the app, so that it receives docker's stop signal.
set -eu
cd "${APP_DIR:-/app}"
HOST_FILES=${HOST_FILES:-/run/host}
SECRETS=${SECRETS_DIR:-/run/secrets}

if [ "$(id -u)" = 0 ]; then
    # Run as the owner of the host checkout, so that its files stay his.
    uid=$(stat -c %u data)
    if [ "$uid" = 0 ]; then uid=10001; fi
    if [ "${RUN_AS_ROOT:-0}" = 1 ]; then uid=0; fi

    # The host files keep their owner and mode 600; the bot gets its own copies.
    mkdir -p "$SECRETS"
    for f in "$HOST_FILES"/secrets/*; do
        if [ -f "$f" ]; then install -o "$uid" -g "$uid" -m 400 "$f" "$SECRETS/${f##*/}"; fi
    done
    for f in .env .encryption_key; do
        if [ -f "$HOST_FILES/$f" ]; then install -o "$uid" -g "$uid" -m 400 "$HOST_FILES/$f" "$f"; fi
    done

    if [ "$uid" != 0 ]; then
        find logs data models "${HOME:-/home/bot}" ! -user "$uid" -exec chown -h "$uid:$uid" {} +
        exec setpriv --reuid "$uid" --regid "$uid" --clear-groups --no-new-privs \
            --inh-caps=-all --bounding-set=-all "$0" "$@"
    fi
fi

# The DEX module is on in Docker unless .env says otherwise.
if ! grep -qs '^DEX_MODULE_ENABLED=' .env; then export DEX_MODULE_ENABLED=true; fi

python scripts/migrate_database.py
exec python "$@"
