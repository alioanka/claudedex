"""Telegram alerts for futures entries, exits and emergencies (MarkdownV2)."""
import logging
import re
from datetime import datetime, timezone
from typing import Optional

import aiohttp

logger = logging.getLogger(__name__)


def escape_markdown(text) -> str:
    return re.sub(r'([\\_*\[\]()~`>#+\-=|{}.!])', r'\\\1', str(text))


class FuturesTelegramAlerts:
    def __init__(self, bot_token: Optional[str], chat_id: Optional[str]):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.enabled = bool(bot_token and chat_id)
        logger.info(f"Futures Telegram alerts {'enabled' if self.enabled else 'disabled (no bot token or chat id)'}")

    @staticmethod
    def _message(title: str, lines) -> str:
        stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        body = "\n".join(escape_markdown(line) for line in lines)
        return f"*{escape_markdown(title)}*\n\n{body}\n\n{escape_markdown(stamp)}"

    async def send_entry(self, pos, exchange: str) -> bool:
        return await self.send_message(self._message(
            f"{'[PAPER] ' if pos.is_simulated else ''}FUTURES ENTRY {pos.symbol} {pos.side.name}", [
                f"Entry: ${pos.entry_price:.6g}",
                f"Notional: ${pos.notional_value:.2f} at {pos.leverage}x",
                f"Stop: ${pos.stop_loss:.6g}",
                f"Exchange: {exchange.upper()}"]))

    async def send_exit(self, trade, exchange: str) -> bool:
        return await self.send_message(self._message(
            f"{'[PAPER] ' if trade.is_simulated else ''}FUTURES EXIT {trade.symbol} "
            f"{trade.side.name}: {trade.close_reason}", [
                f"Entry: ${trade.entry_price:.6g}  Exit: ${trade.exit_price:.6g}",
                f"Net P&L: ${trade.net_pnl:+.2f} ({trade.pnl_pct:+.1f}% on margin)",
                f"Gross ${trade.gross_pnl:+.2f}, fees ${trade.fees:.2f}, "
                f"funding ${trade.funding:+.2f}",
                f"Exchange: {exchange.upper()}"]))

    async def send_custom_alert(self, title: str, content: str) -> bool:
        return await self.send_message(self._message(title, content.splitlines()))

    async def send_message(self, message: str, category: str = 'trade') -> bool:
        """Send through the shared notification engine, or directly if it is not set up."""
        if not self.enabled:
            return False
        try:
            from monitoring.notification_engine import get_engine
            engine = get_engine()
            cfg = await engine._load_config()
            if cfg.notifications_enabled and cfg.telegram_group_id and \
                    await engine.notify('futures', category, message, level='info'):
                return True
        except Exception as e:
            logger.debug(f"notification engine unavailable: {e}")
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                async with session.post(
                        f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                        json={'chat_id': self.chat_id, 'text': message,
                              'parse_mode': 'MarkdownV2'}) as response:
                    if response.status == 200:
                        return True
                    logger.error(f"Telegram API error {response.status}: {(await response.text())[:200]}")
        except Exception as e:
            logger.error(f"Telegram message not sent: {type(e).__name__}")
        return False
