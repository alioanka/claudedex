"""Telegram messages for live arbitrage results."""
import html
import logging
import os
from typing import Optional

import aiohttp

logger = logging.getLogger("ArbitrageModule")


def _setting(name: str) -> Optional[str]:
    try:
        from security.secrets_manager import secrets
        value = secrets.get(name, log_access=False)
    except Exception:
        value = None
    return value or os.getenv(name)


async def send_alert(title: str, *lines: str) -> bool:
    token, chat = _setting('TELEGRAM_BOT_TOKEN'), _setting('TELEGRAM_CHAT_ID')
    if not token or not chat:
        return False
    text = '\n'.join([f"<b>{html.escape(title)}</b>", *(html.escape(line) for line in lines)])
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            async with session.post(f"https://api.telegram.org/bot{token}/sendMessage", json={
                    'chat_id': chat, 'text': text, 'parse_mode': 'HTML'}) as resp:
                return resp.status == 200
    except Exception as e:
        # The exception text would carry the bot token in the URL.
        logger.warning("Telegram alert not sent: %s", type(e).__name__)
        return False
