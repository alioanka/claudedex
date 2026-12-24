"""Apply pending database migrations. Run by scripts/docker-entrypoint.sh.

Exit code 0 means the schema is current; 1 means it is not, in which case the
bot must not start.
"""
import asyncio
import logging
import sys
from pathlib import Path

import asyncpg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.migration_manager import MigrationManager  # noqa: E402
from security.docker_secrets import get_db_credentials  # noqa: E402

CONNECT_ATTEMPTS = 30
CONNECT_DELAY_SECONDS = 2


async def connect() -> asyncpg.Pool:
    creds = get_db_credentials()
    print(f"Connecting to {creds['user']}@{creds['host']}:{creds['port']}/{creds['name']}")
    for attempt in range(1, CONNECT_ATTEMPTS + 1):
        try:
            return await asyncpg.create_pool(
                host=creds['host'], port=int(creds['port']), database=creds['name'],
                user=creds['user'], password=creds['password'],
                min_size=1, max_size=2, timeout=10)
        except (asyncpg.InvalidPasswordError, asyncpg.InvalidCatalogNameError):
            raise  # waiting does not help
        except (OSError, asyncio.TimeoutError, asyncpg.PostgresError) as e:
            if attempt == CONNECT_ATTEMPTS:
                raise
            print(f"Waiting for the database ({attempt}/{CONNECT_ATTEMPTS}): {type(e).__name__}")
            await asyncio.sleep(CONNECT_DELAY_SECONDS)


async def main() -> int:
    try:
        pool = await connect()
    except Exception as e:
        print(f"Failed to connect: {e}")
        return 1
    try:
        count = await MigrationManager(pool).run_migrations()
    except Exception as e:
        print(f"Failed migration {e}")
        return 1
    finally:
        await pool.close()
    print(f"Database schema is current ({count} migration(s) applied now)")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    sys.exit(asyncio.run(main()))
