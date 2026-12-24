#!/usr/bin/env python3
"""Stop all live trading by writing logs/.killswitch, which every module polls.

    python scripts/emergency_stop.py [--reason TEXT] [--close]

The switch also blocks live closing orders. With --close, futures and Solana
positions are closed first (run inside the trading-bot container: it talks to
the modules' local health ports) and what is still open is listed.

Exit codes: 0 stopped, 2 stopped but positions are open or unverified,
3 the flag file could not be written: stop the containers instead.
"""
import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FLAG_PATH = ROOT / "logs" / ".killswitch"


def write_flag(reason: str) -> bool:
    try:
        FLAG_PATH.parent.mkdir(parents=True, exist_ok=True)
        FLAG_PATH.write_text(json.dumps({
            "reason": reason, "ts": datetime.now(timezone.utc).isoformat()}))
        return True
    except OSError as e:
        print(f"CANNOT WRITE {FLAG_PATH}: {e}", file=sys.stderr)
        return False


async def close_positions(reason: str) -> bool:
    """True when no real position is left open."""
    import asyncpg

    from dotenv import load_dotenv

    from core.db_maintenance import db_connect_kwargs
    from monitoring import control_plane

    os.chdir(ROOT)  # control_plane writes the flag relative to the repo
    load_dotenv(ROOT / ".env")
    pool = None
    try:
        pool = await asyncpg.create_pool(**db_connect_kwargs(), min_size=1, max_size=2, timeout=10)
    except Exception as e:
        print(f"Database unreachable, open positions cannot be verified: {type(e).__name__}",
              file=sys.stderr)
    try:
        result = await control_plane.emergency_exit(pool, reason)
    finally:
        if pool is not None:
            await pool.close()
    print(result["message"])
    return result["success"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reason", default="manual emergency stop")
    parser.add_argument("--close", action="store_true", help="close positions before stopping")
    args = parser.parse_args()

    flat = True
    if args.close:
        try:
            flat = asyncio.run(close_positions(args.reason))
        except Exception as e:
            print(f"Closing failed: {type(e).__name__}: {e}", file=sys.stderr)
            flat = False
    if not write_flag(args.reason):
        return 3
    print(f"Kill switch set: {FLAG_PATH}")
    return 0 if flat else 2


if __name__ == "__main__":
    sys.exit(main())
