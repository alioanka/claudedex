#!/bin/bash
# Create the docker secret files that docker-compose.yml needs. Existing files
# are kept. Passwords are generated: nothing but the containers uses them.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p secrets

make_secret() {
    if [ -s "secrets/$1" ]; then
        echo "secrets/$1 exists, kept"
    else
        printf '%s' "$2" > "secrets/$1"
        echo "secrets/$1 created"
    fi
}
random() { head -c 24 /dev/urandom | base64 | tr '+/' '-_'; }

make_secret db_user bot_user
make_secret db_password "$(random)"
make_secret redis_password "$(random)"
