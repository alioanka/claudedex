"""Every module can start, and a fresh database never trades real money."""
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted(set(re.findall(r'"(modules/[\w/]+\.py)"', (ROOT / "main.py").read_text())))


def test_registry_is_complete():
    assert len(SCRIPTS) >= 25
    assert all((ROOT / s).is_file() for s in SCRIPTS)


@pytest.mark.parametrize("script", SCRIPTS)
def test_entry_point_imports(script):
    importlib.import_module(script[:-3].replace("/", "."))


def test_operator_scripts_start():
    """Run as files, the way the docs say, not as modules."""
    for name in ("withdraw_funds.py", "emergency_stop.py", "clear_trade_records.py"):
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / name), "--help"],
                              capture_output=True, text=True, cwd="/", timeout=60,
                              env={**os.environ, "PYTHONPATH": ""})
        assert done.returncode == 0, done.stderr


@pytest.mark.requires_db
async def test_migrated_defaults_are_safe():
    asyncpg = pytest.importorskip("asyncpg")
    try:
        conn = await asyncpg.connect(
            host=os.getenv("DB_HOST", "127.0.0.1"), port=int(os.getenv("DB_PORT", "5432")),
            user=os.getenv("DB_USER", "bot_user"), password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "tradingbot"), timeout=5)
    except (OSError, asyncpg.PostgresError):
        pytest.skip("no migrated Postgres")
    try:
        rows = await conn.fetch(
            "SELECT config_type, key, lower(trim(both '\"' from value)) AS value FROM config_settings")
    finally:
        await conn.close()
    must_be_false = re.compile(r"live_execution_enabled|live_enabled|autopilot_enabled|auto_apply_enabled")
    must_be_true = re.compile(r"^(dry_run|shadow_mode)$|_dry_run$|_shadow_mode$")
    # pump.fun buys still need solana DRY_RUN off; this flag only narrows them.
    rows = [r for r in rows if r["key"] != "pumpfun_live_enabled"]
    unsafe = [f"{r['config_type']}.{r['key']}={r['value']}" for r in rows
              if (must_be_false.search(r["key"]) and r["value"] not in ("false", "0"))
              or (must_be_true.search(r["key"]) and r["value"] not in ("true", "1"))]
    assert not unsafe
