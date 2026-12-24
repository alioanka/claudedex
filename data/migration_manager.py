"""Applies migrations/*.sql in order, exactly once each.

Two callers share this: scripts/migrate_database.py (container start) and
DatabaseManager.connect (bare `python main.py`). They used to keep separate
ledgers, so every migration ran twice, and a conditional UPDATE could undo an
operator's change on its second run. A migration recorded in either ledger now
counts as applied, and new ones are recorded in both.
"""
import hashlib
import logging
from pathlib import Path
from typing import List, Set

import asyncpg

logger = logging.getLogger(__name__)

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "migrations"
BASE_SCHEMA = DEFAULT_DIR.parent / "scripts" / "init.sql"
_LOCK_ID = 8675309


class MigrationError(RuntimeError):
    """A migration failed. Later ones were not attempted."""


class MigrationManager:
    def __init__(self, db_pool: asyncpg.Pool, migrations_dir=DEFAULT_DIR):
        self.pool = db_pool
        self.migrations_dir = Path(migrations_dir)

    def _files(self) -> List[Path]:
        return sorted(self.migrations_dir.glob("*.sql"))

    @staticmethod
    async def _applied(conn) -> Set[str]:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS migrations (
                id SERIAL PRIMARY KEY,
                version VARCHAR(100) UNIQUE NOT NULL,
                description TEXT,
                applied_at TIMESTAMP DEFAULT NOW(),
                checksum VARCHAR(64)
            );
            ALTER TABLE migrations ADD COLUMN IF NOT EXISTS checksum VARCHAR(64);
            CREATE TABLE IF NOT EXISTS schema_migrations (
                id SERIAL PRIMARY KEY,
                migration_name VARCHAR(255) UNIQUE NOT NULL,
                checksum VARCHAR(64) NOT NULL,
                applied_at TIMESTAMPTZ DEFAULT NOW(),
                success BOOLEAN DEFAULT TRUE
            );
        """)
        rows = await conn.fetch("""
            SELECT version AS name FROM migrations
            UNION
            SELECT regexp_replace(migration_name, '\\.sql$', '') FROM schema_migrations WHERE success
        """)
        return {r['name'] for r in rows}

    async def run_migrations(self) -> int:
        """Apply everything pending. Returns how many were applied. Raises
        MigrationError at the first failure. Other processes wait their turn."""
        files = self._files()
        if not files:
            raise MigrationError(f"no migrations found in {self.migrations_dir}")
        async with self.pool.acquire() as conn:
            await conn.execute("SELECT pg_advisory_lock($1)", _LOCK_ID, timeout=600)
            try:
                await self._create_base_schema(conn)
                applied = await self._applied(conn)
                pending = [f for f in files if f.stem not in applied]
                for path in pending:
                    await self._apply(conn, path)
                return len(pending)
            finally:
                await conn.execute("SELECT pg_advisory_unlock($1)", _LOCK_ID)

    async def _create_base_schema(self, conn) -> None:
        """docker-compose loads init.sql when it creates the database. A database
        from anywhere else needs it too, before the first migration."""
        if self.migrations_dir != DEFAULT_DIR or await conn.fetchval(
                "SELECT to_regclass('public.config_settings') IS NOT NULL"):
            return
        logger.info("New database: applying init.sql")
        async with conn.transaction():
            await conn.execute(BASE_SCHEMA.read_text(encoding='utf-8'), timeout=300)

    async def _apply(self, conn, path: Path) -> None:
        sql = path.read_text(encoding='utf-8')
        checksum = hashlib.sha256(sql.encode('utf-8')).hexdigest()
        logger.info("Applying migration %s", path.name)
        try:
            async with conn.transaction():
                await conn.execute(sql, timeout=900)
                await conn.execute("""
                    INSERT INTO migrations (version, description, checksum) VALUES ($1, $2, $3)
                    ON CONFLICT (version) DO UPDATE SET checksum = EXCLUDED.checksum, applied_at = NOW()
                """, path.stem, f"Migration from {path.name}", checksum)
                await conn.execute("""
                    INSERT INTO schema_migrations (migration_name, checksum, success)
                    VALUES ($1, $2, TRUE)
                    ON CONFLICT (migration_name) DO UPDATE
                    SET checksum = EXCLUDED.checksum, applied_at = NOW(), success = TRUE
                """, path.name, checksum)
        except Exception as e:
            raise MigrationError(f"{path.name}: {type(e).__name__}: {e}") from e
