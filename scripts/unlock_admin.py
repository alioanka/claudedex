#!/usr/bin/env python3
"""Get back into the dashboard: reset a user's password and lockout.

    docker exec -it trading-bot python scripts/unlock_admin.py [--username admin] [--disable-2fa]

The new password is printed once. Existing sessions of that user are ended.
"""
import argparse
import asyncio
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg
import bcrypt
from dotenv import load_dotenv

from core.db_maintenance import db_connect_kwargs


async def unlock(username: str, disable_2fa: bool) -> str:
    password = secrets.token_urlsafe(18)
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()
    conn = await asyncpg.connect(**db_connect_kwargs(), timeout=30)
    try:
        async with conn.transaction():
            user_id = await conn.fetchval(
                """UPDATE users
                      SET password_hash = $2, failed_login_attempts = 0, is_active = TRUE,
                          require_2fa = require_2fa AND NOT $3,
                          totp_secret = CASE WHEN $3 THEN NULL ELSE totp_secret END,
                          updated_at = NOW()
                    WHERE username = $1 RETURNING id""",
                username, hashed, disable_2fa)
            if user_id is None:
                raise SystemExit(f"No user named {username!r}; create one with scripts/init_auth.py")
            await conn.execute("DELETE FROM sessions WHERE user_id = $1", user_id)
    finally:
        await conn.close()
    return password


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--username", default="admin")
    parser.add_argument("--disable-2fa", action="store_true", help="only if the authenticator is lost")
    args = parser.parse_args()
    load_dotenv()
    print("New password:", asyncio.run(unlock(args.username, args.disable_2fa)))
