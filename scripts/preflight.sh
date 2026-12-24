#!/usr/bin/env bash
# Checks a running stack: dashboard, database, migrations, and what would trade
# for real. Read-only. Also run by the dashboard's test runner page.
#
#   bash scripts/preflight.sh      (on the host or inside the container)
#
# Exit code 1 if something is broken. WARN lines need a look, not a fix.
set -u
cd "$(dirname "$0")/.." || exit 1

if [ ! -f /.dockerenv ] && command -v docker >/dev/null 2>&1; then
    exec docker compose exec -T trading-bot bash scripts/preflight.sh
fi
exec python - <<'PY'
import asyncio
import json
import os
import sys
import urllib.request

import asyncpg
from dotenv import load_dotenv

sys.path.insert(0, os.getcwd())
from core import dry_run, live_gate
from core.db_maintenance import db_connect_kwargs

load_dotenv(".env")
failed = False


def report(level, text):
    global failed
    failed |= level == "FAIL"
    print(f"{level:5} {text}")


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
        return json.load(resp)


async def database():
    conn = await asyncpg.connect(**db_connect_kwargs(), timeout=10)
    try:
        applied = {r["version"] for r in await conn.fetch("SELECT version FROM migrations")}
        files = {f[:-4] for f in os.listdir("migrations") if f.endswith(".sql")}
        missing = sorted(files - applied)
        report("FAIL" if missing else "PASS",
               f"migrations not applied: {', '.join(missing)}" if missing else "all migrations applied")
        rows = await conn.fetch("SELECT config_type, value FROM config_settings WHERE key = 'dry_run'")
        settings = {r["config_type"]: r["value"] for r in rows}
        for module in ("dex", "futures", "solana", "sniper", "arbitrage", "copy_trading", "ai", "polymarket"):
            config_type = "copytrading_config" if module == "copy_trading" else f"{module}_config"
            if not dry_run.resolve_module_dry_run(module, db_row_value=settings.get(config_type)):
                report("WARN", f"{module} is set to LIVE")
    finally:
        await conn.close()


dashboard = os.getenv("DASHBOARD_PORT", "8080")
try:
    status = get(dashboard, "/health").get("status")
    report("PASS" if status == "healthy" else "FAIL", f"dashboard is {status}")
except Exception as e:
    report("FAIL", f"dashboard does not answer: {type(e).__name__}")
try:
    asyncio.run(database())
except Exception as e:
    report("FAIL", f"database: {type(e).__name__}")
try:
    get(os.getenv("CAPITAL_GUARD_HEALTH_PORT", "8109"), "/health")
    report("PASS", "capital_guard answers")
except Exception as e:
    report("WARN", f"capital_guard does not answer ({type(e).__name__}): live entries are refused")
if dry_run.flag_set(".killswitch"):
    report("WARN", "kill switch is set")
if live_gate.read_freeze():
    report("WARN", "live entries are frozen")
sys.exit(1 if failed else 0)
PY
