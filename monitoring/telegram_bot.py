"""
Telegram bot: notifications from every module, operator commands in one.

Every module process creates a controller to send messages. Telegram allows a
single getUpdates poller per token, so only the process named by
TELEGRAM_POLL_OWNER (default: dashboard) listens for commands. Commands act
through monitoring.control_plane, which reaches all module processes.

Only the user ids in TELEGRAM_ADMIN_IDS, plus the owner of a private
TELEGRAM_CHAT_ID chat, may issue commands. In a group the sender is checked,
not the group: being a member of the alerts channel grants nothing.
"""

import asyncio
import logging
import os
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set

import aiohttp

from monitoring import control_plane
from security.redaction import redact_secrets
from security.secrets_manager import secrets

logger = logging.getLogger("TelegramBot")

# A command typed while the bot was down must not fire when it comes back.
MAX_COMMAND_AGE_S = 120

HELP_TEXT = """Commands:
/status - kill switch, paused modules, open real positions
/pnl - results per module
/pause [module] - block new live orders (all modules, or one)
/resume [module] - clear the pause
/restart <module> - restart a module process
/stop_all - close futures and solana positions, then set the kill switch
/help - this text

Modules: """ + ", ".join(control_plane.TRADING_MODULES)


class TelegramBotController:
    """Sends notifications and, in the poll-owner process, runs commands."""

    def __init__(self, db_pool=None, module_name: Optional[str] = None):
        self.db_pool = db_pool
        self.bot_token: Optional[str] = None
        self.chat_id: Optional[str] = None
        self.admin_ids: Set[str] = set()
        self.module_name = (module_name or os.getenv('CLAUDEDEX_MODULE_NAME') or '').strip().lower()
        self.poll_owner = os.getenv('TELEGRAM_POLL_OWNER', 'dashboard').strip().lower()

        self.is_running = False
        self._polling_task: Optional[asyncio.Task] = None
        self._last_update_id = 0
        self._last_command_at: Dict[str, float] = {}
        self._command_cooldown = 2  # seconds

        self._commands: Dict[str, Callable[[List[str]], Awaitable[str]]] = {
            'status': self._cmd_status,
            'pnl': self._cmd_pnl,
            'pause': self._cmd_pause,
            'resume': self._cmd_resume,
            'restart': self._cmd_restart,
            'stop_all': self._cmd_stop_all,
            'emergency': self._cmd_stop_all,
            'help': self._cmd_help,
            'start': self._cmd_help,  # Telegram sends /start when a chat opens
        }

    def register_module(self, *args, **kwargs) -> None:
        """Kept for the module mains that still call it. Commands go through
        control_plane and need no reference to an engine."""

    async def initialize(self) -> bool:
        """Resolve credentials. False when Telegram is not configured."""
        if self.db_pool:
            secrets.initialize(self.db_pool)
        self.bot_token = await secrets.get_async('TELEGRAM_BOT_TOKEN', log_access=False)
        self.chat_id = await secrets.get_async('TELEGRAM_CHAT_ID', log_access=False)
        admin_ids = await secrets.get_async('TELEGRAM_ADMIN_IDS', log_access=False)

        self.admin_ids = {i.strip() for i in (admin_ids or '').split(',') if i.strip()}
        # A positive id is a private chat, where the chat is the person.
        if self.chat_id and not self.chat_id.startswith('-'):
            self.admin_ids.add(self.chat_id.strip())

        if not self.bot_token or not (self.chat_id or self.admin_ids):
            logger.warning("Telegram token or chat id not set - Telegram disabled")
            return False
        me = await self._api_call('getMe')
        if me:
            logger.info(f"Telegram bot connected: @{me.get('username', 'unknown')}")
        else:
            # Do not give up for the life of the process over one bad moment.
            logger.warning("Telegram did not answer; will keep trying")
        return True

    async def start_polling(self) -> None:
        """Listen for commands if this process is the poll owner."""
        if not self.bot_token or self.module_name != self.poll_owner:
            logger.info(f"Telegram polling skipped: {self.module_name or 'unnamed'} is not "
                        f"TELEGRAM_POLL_OWNER={self.poll_owner}")
            return
        if not self.admin_ids:
            logger.warning("Telegram commands disabled: TELEGRAM_CHAT_ID is a group and "
                           "TELEGRAM_ADMIN_IDS is empty")
            return
        self.is_running = True
        self._polling_task = asyncio.create_task(self._poll_updates(), name='telegram-poll')
        logger.info("Telegram command polling started")

    async def stop_polling(self) -> None:
        self.is_running = False
        if self._polling_task:
            self._polling_task.cancel()
            await asyncio.gather(self._polling_task, return_exceptions=True)
            self._polling_task = None

    async def _poll_updates(self) -> None:
        delay = 1
        while self.is_running:
            try:
                updates = await self._api_call(
                    'getUpdates', {'offset': self._last_update_id + 1, 'timeout': 30,
                                   'allowed_updates': ['message']})
                if updates is None:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 300)
                    continue
                delay = 1
                for update in updates:
                    self._last_update_id = update.get('update_id', self._last_update_id)
                    await self._handle_update(update)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.error(f"Telegram polling error: {e}", exc_info=True)
                await asyncio.sleep(5)

    async def _handle_update(self, update: Dict) -> None:
        message = update.get('message') or {}
        text = message.get('text') or ''
        if not text.startswith('/'):
            return
        sender = str((message.get('from') or {}).get('id', ''))
        chat_id = str((message.get('chat') or {}).get('id', ''))
        # No reply to strangers: it would confirm the bot and let them use it
        # to send messages.
        if not sender or sender not in self.admin_ids:
            logger.warning(f"Unauthorized Telegram command from user {sender or '?'} in chat {chat_id}")
            return
        if time.time() - message.get('date', 0) > MAX_COMMAND_AGE_S:
            logger.warning("Ignoring a Telegram command that is too old")
            return
        parts = text.split()
        command = parts[0][1:].lower().split('@')[0]
        now = time.monotonic()
        if command != 'stop_all' and now - self._last_command_at.get(sender, -self._command_cooldown) < self._command_cooldown:
            return
        self._last_command_at[sender] = now

        handler = self._commands.get(command)
        if handler is None:
            await self._send_plain("Unknown command. /help lists them.", chat_id)
            return
        logger.warning(f"Telegram command /{command} from user {sender}")
        try:
            reply = await handler([p.lower() for p in parts[1:]])
        except Exception as e:
            logger.error(f"Telegram command /{command} failed: {e}", exc_info=True)
            reply = f"/{command} failed, see the dashboard log."
        await self._send_plain(reply, chat_id)

    async def _api_call(self, method: str, data: Optional[Dict] = None) -> Optional[Any]:
        url = f"https://api.telegram.org/bot{self.bot_token}/{method}"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=data or {},
                                        timeout=aiohttp.ClientTimeout(total=35)) as resp:
                    result = await resp.json()
        except Exception as e:
            # Not str(e): it can contain the URL, and the URL contains the token.
            logger.error(f"Telegram {method} failed: {type(e).__name__}")
            return None
        if result.get('ok'):
            return result.get('result')
        logger.error(f"Telegram {method} rejected: {result.get('error_code')} {result.get('description')}")
        return None

    async def _send_plain(self, text: str, chat_id: str) -> None:
        await self._api_call('sendMessage', {'chat_id': chat_id, 'text': text[:4000]})

    async def _send_message(self, text: str) -> None:
        """Markdown message to the configured chat; plain if Telegram cannot
        parse it (a stray underscore in a symbol is enough)."""
        if not self.bot_token or not self.chat_id:
            return
        sent = await self._api_call('sendMessage', {
            'chat_id': self.chat_id, 'text': text[:4000], 'parse_mode': 'Markdown'})
        if sent is None:
            await self._send_plain(text, self.chat_id)

    # ========== COMMANDS ==========

    async def _cmd_help(self, args: List[str]) -> str:
        return HELP_TEXT

    async def _cmd_status(self, args: List[str]) -> str:
        enabled = [m for m, (_, flag) in control_plane.TRADING_MODULES.items()
                   if control_plane.env_flag(flag)]
        lines = [
            f"Kill switch: {'SET' if control_plane.killswitch_active() else 'off'}",
            f"Enabled: {', '.join(enabled) or 'none'}",
            f"Paused: {', '.join(control_plane.paused_modules()) or 'none'}",
        ]
        if self.db_pool:
            for module, count in (await control_plane.open_live_positions(self.db_pool)).items():
                if count is None:
                    lines.append(f"{module}: open real positions unknown")
                elif count:
                    lines.append(f"{module}: {count} open real position(s)")
        return "\n".join(lines)

    async def _cmd_pnl(self, args: List[str]) -> str:
        from monitoring.notification_engine import get_engine, plain_stats_lines
        stats = await get_engine(db_pool=self.db_pool).fetch_module_stats()
        return "\n".join(plain_stats_lines(stats)) or "No data"

    async def _set_paused(self, args: List[str], paused: bool) -> str:
        if args and args[0] not in control_plane.TRADING_MODULES:
            return "Unknown module. Known: " + ", ".join(control_plane.TRADING_MODULES)
        result = control_plane.set_paused(paused, args[:1] or None)
        failed = [m for m, ok in result.items() if not ok]
        if failed:
            return f"FAILED for: {', '.join(failed)}"
        done = ', '.join(result)
        if paused:
            return f"Paused: {done}"
        note = ("\nThe kill switch is still set, so live orders stay blocked."
                if control_plane.killswitch_active() else "")
        return f"Resumed: {done}{note}"

    async def _cmd_pause(self, args: List[str]) -> str:
        return await self._set_paused(args, True)

    async def _cmd_resume(self, args: List[str]) -> str:
        return await self._set_paused(args, False)

    async def _cmd_restart(self, args: List[str]) -> str:
        if not args or args[0] not in control_plane.TRADING_MODULES:
            return "Usage: /restart <module>. Known: " + ", ".join(control_plane.TRADING_MODULES)
        control_plane.request_restart(control_plane.TRADING_MODULES[args[0]][0])
        return f"Restart of {args[0]} requested"

    async def _cmd_stop_all(self, args: List[str]) -> str:
        result = await control_plane.emergency_exit(self.db_pool, 'Telegram /stop_all')
        lines = [result['message']]
        lines += [f"{c['module']}: {c['message']}" for c in result['close_requests']]
        return "\n".join(lines)

    # ========== NOTIFICATION METHODS ==========

    async def notify(self, message: str, priority: str = "normal",
                     category: str = "trade"):
        """
        Send notification to Telegram.

        Wave-19: also routes through TelegramNotificationEngine using
        self.module_name so the startup/shutdown messages from AI, Sniper,
        Copy etc carry the module caption and land in the right topic.
        Falls back to _send_message if the engine is not configured.

        Args:
            message: Message to send
            priority: 'low', 'normal', 'high', 'critical'
            category: notification category routed to the engine.
                Defaults to 'trade' (verbosity/throttle-gated). Pass
                'lifecycle' for startup/shutdown messages so they are NOT
                suppressed for modules in 'summary' verbosity mode (e.g.
                Solana defaults to summary, which silently dropped its
                'X started…' notice). 'lifecycle' still routes to the
                module's own topic (engine falls back to the module topic
                for any category that is not error/dashboard/summary).
        """
        level_map = {'low': 'info', 'normal': 'info', 'high': 'warning', 'critical': 'critical'}
        level = level_map.get(priority, 'info')
        emoji = {
            'low': '',
            'normal': '',
            'high': '',
            'critical': ''
        }.get(priority, '')

        # Wave-19: route through notification engine if module is known
        mod = self.module_name or 'system'
        try:
            from monitoring.notification_engine import get_engine, format_header, escape_mdv2
            engine = get_engine(db_pool=self.db_pool)
            cfg = await engine._load_config()
            if cfg.notifications_enabled and cfg.telegram_group_id:
                header = format_header(mod, 'Info')
                body = escape_mdv2(str(message))
                text = f"{emoji} {header}\n{body}"
                sent = await engine.notify(mod, category, text, level=level)
                if sent:
                    return
        except Exception:
            pass

        await self._send_message(message)

    async def notify_trade(
        self,
        action: str,
        symbol: str,
        amount: float,
        price: float,
        pnl: float = None,
        module: str = None,
    ):
        """Send trade notification with optional module caption."""
        mod = module or self.module_name or 'system'
        if pnl is not None:
            emoji = "" if pnl >= 0 else ""
            msg = f"{emoji} *{action}* {symbol}\nAmount: {amount:.4f}\nPrice: ${price:.6f}\nPnL: {pnl:+.2f}%"
        else:
            msg = f" *{action}* {symbol}\nAmount: {amount:.4f}\nPrice: ${price:.6f}"

        # Wave-19: route through notification engine
        try:
            from monitoring.notification_engine import get_engine, format_header, escape_mdv2
            engine = get_engine(db_pool=self.db_pool)
            cfg = await engine._load_config()
            if cfg.notifications_enabled and cfg.telegram_group_id:
                header = format_header(mod, 'Trade')
                body = escape_mdv2(msg)
                text = f"{header}\n{body}"
                sent = await engine.notify(mod, 'trade', text, level='info')
                if sent:
                    return
        except Exception:
            pass

        await self._send_message(msg)

    async def notify_error(self, error: str, module: str = None):
        """Send error notification — de-duped via NotificationEngine error topic."""
        mod = module or self.module_name or 'system'
        error = redact_secrets(str(error))
        # Wave-19: route through notification engine with error de-dup
        try:
            from monitoring.notification_engine import get_engine, format_header, escape_mdv2
            engine = get_engine(db_pool=self.db_pool)
            cfg = await engine._load_config()
            if cfg.notifications_enabled and cfg.telegram_group_id:
                header = format_header(mod, 'Error')
                body = escape_mdv2(str(error)[:800])
                text = f"{header}\n{body}"
                sent = await engine.notify(mod, 'error', text, level='error')
                if sent:
                    return
        except Exception:
            pass

        # Fallback: existing direct send
        prefix = f"[{mod}] " if mod else ""
        await self._send_message(f" *Error* {prefix}\n{error}")

    async def notify_position_stuck(self, symbol: str, reason: str):
        """Notify about stuck position"""
        await self._send_message(f" *Stuck Position*\n{symbol}: {reason}\n\nClose it from the dashboard")


# Singleton instance
_telegram_controller: Optional[TelegramBotController] = None


def get_telegram_controller(db_pool=None, module_name: Optional[str] = None) -> TelegramBotController:
    """Get or create the Telegram controller singleton.

    Wave-11 FIX 2: ``module_name`` tags the controller so that
    ``start_polling()`` can gate against ``TELEGRAM_POLL_OWNER`` and
    avoid the Telegram "409 Conflict" spam that happens when multiple
    subprocesses long-poll the same bot token. Each module's main_*.py
    should pass its own name (e.g. ``module_name='copy'``).
    """
    global _telegram_controller
    if _telegram_controller is None:
        _telegram_controller = TelegramBotController(db_pool, module_name=module_name)
    elif module_name and not _telegram_controller.module_name:
        # First-known-name wins; later calls don't downgrade ownership.
        _telegram_controller.module_name = module_name.strip().lower()
    return _telegram_controller
