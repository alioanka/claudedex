"""
Operator controls that have to reach every module process.

The dashboard and the Telegram bot do not run inside the trading processes.
They reach them through flag files (logs/.killswitch, logs/.pause_<key>,
logs/.restart_<key>) and the futures/solana loopback HTTP servers. Both
front ends use this module so that a command means the same thing everywhere.
"""
import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
import asyncpg

from core.dry_run import is_module_paused, set_global_kill_switch, set_module_pause

logger = logging.getLogger(__name__)

LOG_DIR = Path('logs')
KILLSWITCH = LOG_DIR / '.killswitch'

# pause key -> (restart key used by main.py, enable flag in .env)
TRADING_MODULES = {
    'dex': ('dex', 'DEX_MODULE_ENABLED'),
    'futures': ('futures', 'FUTURES_MODULE_ENABLED'),
    'solana': ('solana', 'SOLANA_MODULE_ENABLED'),
    'sniper': ('sniper', 'SNIPER_MODULE_ENABLED'),
    'arbitrage': ('arbitrage', 'ARBITRAGE_MODULE_ENABLED'),
    'copy_trading': ('copy_trading', 'COPY_TRADING_MODULE_ENABLED'),
    'ai': ('ai_analysis', 'AI_MODULE_ENABLED'),
    'polymarket': ('polymarket', 'POLYMARKET_MODULE_ENABLED'),
    'stat_arb': ('stat_arb', 'STAT_ARB_MODULE_ENABLED'),
    'options_vol': ('options_vol', 'OPTIONS_VOL_MODULE_ENABLED'),
}

# module -> (table, condition for a row that is a real holding right now)
_NOT_SIMULATED = "NOT COALESCE(is_simulated, FALSE)"
LIVE_POSITION_TABLES = {
    'dex': ('trades', "status = 'open' AND metadata->>'is_dry_run' = 'false'"),
    'futures': ('futures_positions', _NOT_SIMULATED),
    'solana': ('solana_positions', _NOT_SIMULATED),
    'sniper': ('sniper_trades', f"status = 'open' AND {_NOT_SIMULATED}"),
    'copy_trading': ('copytrading_trades', f"status IN ('open', 'closing', 'pending') AND {_NOT_SIMULATED}"),
    'ai': ('ai_trades', f"status = 'open' AND {_NOT_SIMULATED}"),
    'stat_arb': ('stat_arb_trades', f"status = 'open' AND {_NOT_SIMULATED}"),
    'polymarket': ('polymarket_trades', "settled_at IS NULL AND is_simulated IS FALSE "
                                        "AND status IN ('live_pending', 'live_filled', 'live_leg2_failed')"),
    'options_vol': ('options_vol_suggestions', "is_simulated IS FALSE "
                                               "AND status = 'live_submitted' AND expiry > NOW()"),
}

# module -> (table, id column of its rows, close-request flag prefix). The
# modules poll these files every few seconds and sell even while paused.
FLAG_CLOSES = {
    'dex': ('trades', 'id::text', '.close_dex_'),
    'sniper': ('sniper_trades', 'trade_id', '.close_sniper_'),
    'copy_trading': ('copytrading_trades', 'trade_id', '.close_copy_'),
}


def env_flag(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ('true', '1', 'yes', 'on')


def killswitch_active() -> bool:
    return KILLSWITCH.exists()


def trip_killswitch(reason: str) -> bool:
    """Block live orders in every process. True if the flag file was written."""
    set_global_kill_switch(True)
    try:
        KILLSWITCH.parent.mkdir(parents=True, exist_ok=True)
        KILLSWITCH.write_text(json.dumps({
            'reason': reason[:200],
            'ts': datetime.now(timezone.utc).isoformat(),
            'pid': os.getpid(),
        }))
        logger.critical(f"KILL SWITCH SET: {reason}")
        return True
    except OSError as e:
        logger.critical(f"Kill-switch flag file could not be written: {e}")
        return False


def set_paused(paused: bool, modules: Optional[List[str]] = None) -> Dict[str, bool]:
    """Pause or resume trading modules. Returns {module: flag file updated}."""
    return {key: set_module_pause(key, paused) for key in (modules or TRADING_MODULES)}


def paused_modules() -> List[str]:
    return [key for key in TRADING_MODULES if is_module_paused(key)]


def request_restart(restart_key: str) -> None:
    """Ask main.py to restart a module it supervises (it polls the flag)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f'.restart_{restart_key}').write_text('')


async def open_live_positions(db_pool) -> Dict[str, Optional[int]]:
    """{module: open real positions}; None where the database could not say."""
    result: Dict[str, Optional[int]] = {}
    for module, (table, condition) in LIVE_POSITION_TABLES.items():
        try:
            async with db_pool.acquire() as conn:
                result[module] = await conn.fetchval(
                    f"SELECT COUNT(*) FROM {table} WHERE {condition}")
        except asyncpg.UndefinedTableError:
            result[module] = 0  # created by the module on its first start
        except Exception as e:
            logger.error(f"Cannot count open {module} positions: {e}")
            result[module] = None
    return result


async def _close_all(session: aiohttp.ClientSession, module: str, port_env: str,
                     default_port: int, path: str) -> Dict[str, Any]:
    url = f'http://127.0.0.1:{int(os.getenv(port_env, default_port))}{path}'
    try:
        async with session.post(url) as resp:
            body = await resp.json(content_type=None)
            body = body if isinstance(body, dict) else {}
            return {'module': module, 'success': resp.status == 200 and bool(body.get('success')),
                    'message': str(body.get('message') or body.get('error') or f'HTTP {resp.status}')[:200]}
    except asyncio.TimeoutError:
        return {'module': module, 'success': False, 'message': 'no answer in time'}
    except (aiohttp.ClientError, ValueError) as e:
        return {'module': module, 'success': False, 'message': f'not reachable ({type(e).__name__})'}


async def _close_by_flag(db_pool, module: str, timeout: float) -> Dict[str, Any]:
    """Ask a module to sell its real positions and wait until it has."""
    table, id_column, prefix = FLAG_CLOSES[module]
    flags: Dict[str, Path] = {}
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(f"SELECT {id_column} AS id FROM {table} WHERE {LIVE_POSITION_TABLES[module][1]}")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        flags = {r['id']: LOG_DIR / f"{prefix}{r['id']}" for r in rows if re.fullmatch(r'[\w-]+', r['id'])}
        for flag in flags.values():
            flag.write_text('1')
        left, deadline = len(flags), asyncio.get_running_loop().time() + timeout
        while left and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(1)
            async with db_pool.acquire() as conn:
                left = await conn.fetchval(
                    f"SELECT COUNT(*) FROM {table} WHERE {id_column} = ANY($1::text[]) "
                    f"AND {LIVE_POSITION_TABLES[module][1]}", list(flags))
        return {'module': module, 'success': not left,
                'message': f'{len(flags) - left} of {len(flags)} real positions closed'}
    except Exception as e:
        logger.error(f"Closing {module} positions failed: {e}")
        return {'module': module, 'success': False, 'message': f'close request failed ({type(e).__name__})'}
    finally:
        # An unanswered request must not sell later, after the kill switch is reset.
        for flag in flags.values():
            flag.unlink(missing_ok=True)


async def emergency_exit(db_pool, reason: str, close_timeout: float = 20.0) -> Dict[str, Any]:
    """Close what can be closed, then block all live orders.

    The kill switch also stops live closing orders, so tripping it first would
    strand real positions. The closing step is time-boxed and the switch is
    set no matter how it ends. Whatever is still open afterwards is reported.
    """
    closes: List[Dict[str, Any]] = []
    # Futures and solana are paused after their close request. The others must
    # not open anything in the meantime; a pause does not stop their sells.
    set_paused(True, [m for m in TRADING_MODULES if m not in ('futures', 'solana')])
    try:
        timeout = aiohttp.ClientTimeout(total=close_timeout)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            closes = await asyncio.gather(
                _close_all(session, 'futures', 'FUTURES_HEALTH_PORT', 8081, '/positions/close-all'),
                _close_all(session, 'solana', 'SOLANA_HEALTH_PORT', 8082, '/close-all-positions'),
                *(_close_by_flag(db_pool, m, close_timeout) for m in FLAG_CLOSES if db_pool),
            )
    except Exception as e:
        logger.error(f"Emergency close failed: {e}")
    finally:
        tripped = trip_killswitch(reason)
        set_paused(True)

    remaining = await open_live_positions(db_pool) if db_pool else {}
    still_open = {m: n for m, n in remaining.items() if n}
    unknown = [m for m, n in remaining.items() if n is None] if db_pool else list(LIVE_POSITION_TABLES)

    message = 'Trading stopped: kill switch set.' if tripped else (
        'KILL-SWITCH FILE COULD NOT BE WRITTEN. Stop the bot process now.')
    if still_open:
        message += ' REAL POSITIONS STILL OPEN: ' + ', '.join(
            f'{m} ({n})' for m, n in still_open.items()) + '. Close them on the exchange or wallet.'
    elif unknown:
        message += ' Could not verify open positions of: ' + ', '.join(unknown) + '.'
    else:
        message += ' No real positions are open.'
    return {
        'success': tripped and not still_open and not unknown,
        'kill_switch': tripped,
        'message': message,
        'close_requests': closes,
        'open_live_positions': still_open,
        'unverified_modules': unknown,
    }
