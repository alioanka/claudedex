#!/bin/bash
# Create .encryption_key (mode 600) if it is missing. The key decrypts every
# stored credential: back it up somewhere other than the database backups.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."

KEY_FILE=.encryption_key
if [ ! -s "$KEY_FILE" ]; then
    KEY=$(sed -n 's/^ENCRYPTION_KEY=\([^ #]*\).*/\1/p' .env 2>/dev/null || true)
    KEY=${KEY%%$'\n'*}
    if [ -n "$KEY" ]; then
        echo "Moving ENCRYPTION_KEY from .env into $KEY_FILE; now delete that line from .env."
    else
        # A Fernet key is 32 random bytes in URL-safe base64.
        KEY=$(head -c 32 /dev/urandom | base64 | tr '+/' '-_')
        echo "Generated a new key. Credentials encrypted with an older key must be imported again."
    fi
    printf '%s\n' "$KEY" > "$KEY_FILE"
fi
chmod 600 "$KEY_FILE"

KEY=$(cat "$KEY_FILE")
if [ "${#KEY}" -ne 44 ]; then
    echo "ERROR: $KEY_FILE is not a Fernet key (44 characters expected, ${#KEY} found)." >&2
    exit 1
fi
echo "$KEY_FILE is ready."
