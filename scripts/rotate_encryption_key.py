#!/usr/bin/env python3
"""Replace the Fernet key that protects stored credentials.

    cp -p .encryption_key .encryption_key.old
    docker compose stop trading-bot
    docker compose run --rm -e RUN_AS_ROOT=1 -v "$PWD/.encryption_key:/host.key" \\
        trading-bot scripts/rotate_encryption_key.py --key-file /host.key [--apply]

Without --apply it only checks that every stored value can be decrypted, so it
is safe at any time. With --apply all values change in one transaction, or none
does. The new key is written next to the old one BEFORE the commit, so a crash
at any point leaves a file holding whichever key the database needs.
"""
import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg
from cryptography.fernet import Fernet, InvalidToken
from dotenv import load_dotenv

FERNET_PREFIX = "gAAAAA"
TABLES = (("secure_credentials", "key_name", "last_rotated_at"),
          ("config_sensitive", "key", "last_rotated"))


def decrypt(fernet: Fernet, value: str) -> str:
    """Undo every layer: an old import script encrypted some values twice."""
    while value.startswith(FERNET_PREFIX):
        value = fernet.decrypt(value.encode()).decode()
    return value


def write_private(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        os.fchmod(fd, 0o600)
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


async def rotate(conn, key_file: Path, apply: bool) -> int:
    """Returns the number of values that are (or would be) re-encrypted."""
    old_key = key_file.read_bytes().strip()
    new_key = Fernet.generate_key()
    old, new = Fernet(old_key), Fernet(new_key)

    tx = conn.transaction()
    await tx.start()
    try:
        updates, broken = [], []
        for table, name, stamp in TABLES:
            for row in await conn.fetch(
                    f"SELECT id, {name} AS name, encrypted_value FROM {table} FOR UPDATE"):
                if not row["encrypted_value"].startswith(FERNET_PREFIX):
                    continue
                try:
                    plain = decrypt(old, row["encrypted_value"])
                except InvalidToken:
                    broken.append(f"{table}.{row['name']}")
                    continue
                updates.append((table, stamp, new.encrypt(plain.encode()).decode(), row["id"]))
        if broken:
            raise SystemExit("Not readable with this key, nothing changed: " + ", ".join(broken)
                             + "\nEnter them again on the credentials page or delete them first.")
        if not apply:
            await tx.rollback()
            return len(updates)

        write_private(key_file, new_key + b"\n" + old_key + b"\n")
        for table, stamp, value, row_id in updates:
            await conn.execute(
                f"UPDATE {table} SET encrypted_value = $1, {stamp} = NOW() WHERE id = $2",
                value, row_id)
        await tx.commit()
    except BaseException:
        if conn.is_closed():
            print(f"Connection lost. {key_file} now holds the new key, then the old one: "
                  "keep the line for which this script reports no error.", file=sys.stderr)
        else:
            if tx._state.name == "STARTED":
                await tx.rollback()
            if key_file.read_bytes().strip() != old_key:
                write_private(key_file, old_key + b"\n")
        raise
    write_private(key_file, new_key + b"\n")
    return len(updates)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key-file", type=Path, default=Path(".encryption_key"))
    parser.add_argument("--apply", action="store_true", help="re-encrypt; without it, only check")
    args = parser.parse_args()

    if args.apply and Path("/.dockerenv").exists() and args.key_file.resolve() == Path("/app/.encryption_key"):
        parser.error("/app/.encryption_key is a copy inside the container; mount the host's "
                     "file and pass --key-file, see --help")

    load_dotenv()
    from core.db_maintenance import db_connect_kwargs
    conn = await asyncpg.connect(**db_connect_kwargs(), timeout=30)
    try:
        count = await rotate(conn, args.key_file, args.apply)
    finally:
        await conn.close()
    if args.apply:
        print(f"Re-encrypted {count} values. Start the bot again. Database dumps made before "
              "now still need the previous key: keep the copy you made.")
    else:
        print(f"All {count} stored values can be decrypted.")


if __name__ == "__main__":
    asyncio.run(main())
