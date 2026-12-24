"""
AdvisorTelegramBot: the advisor's own Telegram bot, separate from the trading bot.

ADVISOR_TELEGRAM_BOT_TOKEN and ADVISOR_TELEGRAM_CHAT_ID come from the secrets
manager, then advisor_config, then the environment.

After each cycle the operator gets only what changed: advice whose direction is
new, the strongest advisor_telegram_max_alerts_per_cycle (10) as full messages
and the rest as one summary per market. Once a day, after
advisor_telegram_digest_hour (8) in advisor_telegram_digest_tz
(Europe/Istanbul), a digest lists the current advice of every market.
Every failure is logged and swallowed: advice never waits on Telegram for long.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import date, datetime, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

import aiohttp

from modules.advisor.core.models import AdviceResult, Direction, Market, Horizon

logger = logging.getLogger("advisor.telegram_notifier")

# ---------------------------------------------------------------------------
# Market and direction display helpers
# ---------------------------------------------------------------------------

_MARKET_EMOJI: Dict[Market, str] = {
    Market.CRYPTO:       "₿ CRYPTO",
    Market.US_EQUITIES:  "📈 US EQUITIES",
    Market.BIST:         "🇹🇷 BIST",
    Market.FX:           "💱 FX & METALS",
    Market.MIDAS_FUNDS:  "🏦 MIDAS FUNDS",
}

_DIRECTION_EMOJI: Dict[Direction, str] = {
    Direction.LONG:    "🟢 LONG",
    Direction.SHORT:   "🔴 SHORT",
    Direction.NEUTRAL: "🟡 HOLD",
}

_HORIZON_LABEL: Dict[Horizon, str] = {
    Horizon.SHORT: "Short (1d–1w)",
    Horizon.MID:   "Mid (1w–3mo)",
    Horizon.LONG:  "Long (3mo–2y)",
}

_CONF_BLOCKS = "▓▓▓▓▓▓▓▓▓▓"
_EMPTY_BLOCKS = "░░░░░░░░░░"

_TG_API_BASE = "https://api.telegram.org"
_MAX_MESSAGE_LEN = 4096
_MAX_RETRIES = 4
_MAX_WAIT_S = 60.0
_MESSAGE_GAP_S = 1.1  # Telegram allows about one message a second per chat


_FOOTER = "\n<i>ADVICE ONLY — no trade is executed automatically.</i>"


def _conf_bar(conf: float, width: int = 10) -> str:
    """ASCII confidence bar using filled/empty Unicode blocks."""
    filled = round(conf * width)
    return _CONF_BLOCKS[:filled] + _EMPTY_BLOCKS[:width - filled]


def _fmt_price(n: Optional[float]) -> str:
    if n is None:
        return "—"
    if n >= 1000:
        return f"{n:,.2f}"
    if n >= 1:
        return f"{n:.4f}"
    return f"{n:.6f}"


def _html(s: str) -> str:
    """Escape HTML special chars for Telegram HTML parse mode."""
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class AdvisorTelegramBot:
    """See the module docstring. send_cycle() is the engine's entry point,
    send_kap_alert() the KAP worker's."""

    def __init__(self, config: dict):
        self.config = config
        self._token: Optional[str] = None
        self._chat_id: Optional[str] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._send_lock = asyncio.Lock()
        self._last_digest: Optional[date] = None

    @property
    def _ready(self) -> bool:
        enabled = str(self.config.get("advisor_telegram_enabled", "true")).lower() == "true"
        return enabled and bool(self._token and self._chat_id)

    def _int(self, key: str, default: int) -> int:
        try:
            return int(float(self.config.get(key, default)))
        except (TypeError, ValueError):
            return default

    def _local_now(self) -> datetime:
        name = self.config.get("advisor_telegram_digest_tz") or "Europe/Istanbul"
        try:
            return datetime.now(ZoneInfo(str(name)))
        except Exception:
            logger.warning("[advisor_tg] unknown timezone %r, using UTC", name)
            return datetime.now(timezone.utc)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self, db_pool=None) -> bool:
        """
        Resolve bot token and chat ID.
        Returns True if fully configured, False if not (no crash on failure).
        """
        self._token = await _resolve_secret(
            "ADVISOR_TELEGRAM_BOT_TOKEN",
            self.config.get("advisor_telegram_bot_token"),
            db_pool,
        )
        self._chat_id = await _resolve_secret(
            "ADVISOR_TELEGRAM_CHAT_ID",
            self.config.get("advisor_telegram_chat_id"),
            db_pool,
        )

        if not self._token or not self._chat_id:
            logger.warning(
                "[advisor_tg] Bot token or chat ID not configured. "
                "Set ADVISOR_TELEGRAM_BOT_TOKEN + ADVISOR_TELEGRAM_CHAT_ID "
                "in Secure Credentials or advisor_config."
            )
            return False

        # A restart later in the day must not repeat today's digest.
        now = self._local_now()
        if now.hour >= self._int("advisor_telegram_digest_hour", 8):
            self._last_digest = now.date()

        try:
            async with self._get_session().get(f"{_TG_API_BASE}/bot{self._token}/getMe") as resp:
                body = await resp.json(content_type=None)
            if resp.status == 200:
                name = (body.get("result") or {}).get("username", "unknown")
                logger.info(
                    "[advisor_tg] Connected as @%s. If no advice arrives, press Start "
                    "in the chat with @%s: a bot cannot open a chat itself.", name, name)
            else:
                logger.warning(
                    "[advisor_tg] getMe failed with HTTP %s. Check "
                    "ADVISOR_TELEGRAM_BOT_TOKEN in Secure Credentials.", resp.status)
        except Exception as exc:
            logger.warning("[advisor_tg] getMe failed: %s", self._redact(exc))
        return True

    async def close(self) -> None:
        """Close the aiohttp session if open."""
        if self._session is not None:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Public send methods
    # ------------------------------------------------------------------

    async def send_cycle(self, news: List[AdviceResult], published: List[AdviceResult]) -> None:
        """Send what changed in this cycle, then the daily digest when it is due."""
        if not self._ready:
            return
        news = sorted(news, key=lambda r: r.confidence, reverse=True)
        limit = max(0, self._int("advisor_telegram_max_alerts_per_cycle", 10))
        full = [r for r in news if r.direction != Direction.NEUTRAL][:limit]
        shown = {id(r) for r in full}
        messages = [_format_advice_message(r) for r in full]
        messages += _format_digests("Changed advice", [r for r in news if id(r) not in shown])

        now = self._local_now()
        digest_due = (self._last_digest != now.date()
                      and now.hour >= self._int("advisor_telegram_digest_hour", 8))
        if digest_due:
            messages += _format_digests("Daily digest", published)
        for message in messages:
            if not await self._send_text(message):
                logger.warning("[advisor_tg] message not delivered, skipping the rest "
                               "of this cycle's messages")
                return
        if digest_due:
            self._last_digest = now.date()

    async def send_kap_alert(
        self,
        ticker: str,
        company: str,
        event_type: str,
        base_polarity: str,
        classifier_stage: str,
        confidence: float,
        subject: str = "",
        url: str = "",
    ) -> bool:
        """
        Send a KAP disclosure polarity-prior alert.

        This communicates a documented base_polarity PRIOR only — it is NOT a
        price prediction and carries no market-impact score. Skips silently
        (returns False) if the bot is not configured. Fail-soft.
        """
        if not self._ready:
            return False
        msg = _format_kap_alert(
            ticker=ticker,
            company=company,
            event_type=event_type,
            base_polarity=base_polarity,
            classifier_stage=classifier_stage,
            confidence=confidence,
            subject=subject,
            url=url,
        )
        return await self._send_text(msg)

    # ------------------------------------------------------------------
    # Internal HTTP transport
    # ------------------------------------------------------------------

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15))
        return self._session

    def _redact(self, error: object) -> str:
        """Client errors can quote the URL, which contains the bot token."""
        text = f"{type(error).__name__}: {error}" if isinstance(error, Exception) else str(error)
        return text.replace(self._token, "***") if self._token else text

    async def _send_text(self, text: str) -> bool:
        """POST sendMessage. Retries rate limits, server and network errors."""
        payload = {
            "chat_id": self._chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        url = f"{_TG_API_BASE}/bot{self._token}/sendMessage"
        async with self._send_lock:
            for attempt in range(_MAX_RETRIES):
                wait = 2.0 ** attempt
                try:
                    async with self._get_session().post(url, json=payload) as resp:
                        if resp.status == 200:
                            await asyncio.sleep(_MESSAGE_GAP_S)
                            return True
                        body = await resp.text()
                    if resp.status == 429:
                        try:
                            asked = json.loads(body)["parameters"]["retry_after"]
                            wait = max(wait, float(asked) + 1.0)
                        except (KeyError, TypeError, ValueError):
                            pass
                    elif resp.status < 500:
                        logger.warning(
                            "[advisor_tg] HTTP %s: %s. Check the bot token, the chat ID "
                            "and that Start was pressed in the chat.",
                            resp.status, self._redact(body)[:200])
                        return False
                    reason = f"HTTP {resp.status}"
                except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                    reason = self._redact(exc)
                if attempt + 1 == _MAX_RETRIES or wait > _MAX_WAIT_S:
                    break
                logger.info("[advisor_tg] %s, retrying in %.0fs", reason, wait)
                await asyncio.sleep(wait)
        logger.warning("[advisor_tg] giving up on a message: %s", reason)
        return False


# ---------------------------------------------------------------------------
# KAP polarity-prior display helpers
# ---------------------------------------------------------------------------

# Up/down/neutral glyph + label per BasePolarity value (see kap/taxonomy.py).
_KAP_POLARITY_DISPLAY: Dict[str, str] = {
    "STRONG_POSITIVE": "🟢⬆️ STRONG POSITIVE",
    "POSITIVE":        "🟢 POSITIVE",
    "NEUTRAL":         "🟡 NEUTRAL",
    "NEGATIVE":        "🔴 NEGATIVE",
    "VERY_NEGATIVE":   "🔴⬇️ VERY NEGATIVE",
}


def _format_kap_alert(
    ticker: str,
    company: str,
    event_type: str,
    base_polarity: str,
    classifier_stage: str,
    confidence: float,
    subject: str = "",
    url: str = "",
) -> str:
    """
    Build a Telegram HTML KAP disclosure alert.

    Carries event_type + base_polarity PRIOR only — explicitly NOT a price
    prediction. No market-impact score is shown (impact stats require months
    of forward-return accumulation which is not available here).
    """
    pol_label = _KAP_POLARITY_DISPLAY.get(
        (base_polarity or "").upper(), _html(base_polarity or "—")
    )
    conf_pct = round((confidence or 0.0) * 100)
    bar = _conf_bar(confidence or 0.0)
    et_label = _html((event_type or "").replace("_", " "))

    head_ticker = _html(ticker) if ticker else "—"
    lines = [
        "🇹🇷 <b>KAP DISCLOSURE</b>",
        f"<b>{head_ticker}</b>  {_html(company or '')}".rstrip(),
        "",
        f"Event: <b>{et_label}</b>",
        f"Polarity prior: <b>{pol_label}</b>",
        f"Classifier: <i>{_html(classifier_stage or 'unclassified')}</i>  "
        f"({conf_pct}%)  <code>{bar}</code>",
    ]

    if subject:
        snippet = subject.strip()
        if len(snippet) > 180:
            snippet = snippet[:180] + "…"
        lines.append("")
        lines.append(f"<i>{_html(snippet)}</i>")

    if url:
        lines.append("")
        lines.append(f'<a href="{_html(url)}">View on KAP</a>')

    lines.append("")
    lines.append(
        "<i>Polarity-prior only — NOT a price prediction and NOT a "
        "market-impact score. ADVICE ONLY.</i>"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _format_advice_message(result: AdviceResult) -> str:
    """
    Build a rich Telegram HTML message for a single advice result.
    Mobile-friendly: short lines, clear emoji hierarchy, price fields
    on separate lines.
    """
    market_label = _MARKET_EMOJI.get(result.market, result.market.value.upper())
    dir_label = _DIRECTION_EMOJI.get(result.direction, result.direction.value.upper())
    horizon_label = _HORIZON_LABEL.get(result.horizon, result.horizon.value)
    conf_pct = round(result.confidence * 100)
    bar = _conf_bar(result.confidence)

    lines = [
        f"<b>{market_label}</b>",
        f"<b>{_html(result.symbol)}</b>  {dir_label}",
        f"Horizon: <i>{horizon_label}</i>",
        "",
        f"Confidence: <b>{conf_pct}%</b>  <code>{bar}</code>",
    ]

    if result.entry_low is not None and result.entry_high is not None:
        lines.append(
            f"Entry:  <code>{_fmt_price(result.entry_low)} – {_fmt_price(result.entry_high)}</code>"
        )
    if result.target_price is not None:
        lines.append(f"Target: <code>{_fmt_price(result.target_price)}</code>  🎯")
    if result.stop_price is not None:
        lines.append(f"Stop:   <code>{_fmt_price(result.stop_price)}</code>  🛑")

    if result.kronos_signal is not None:
        bias = "Bullish" if result.kronos_signal > 0 else "Bearish"
        k_icon = "📈" if result.kronos_signal > 0 else "📉"
        lines.append(
            f"Kronos: {k_icon} {bias} (<code>{result.kronos_signal:+.3f}</code>)"
        )

    if result.data_source_note:
        lines.append(f"<i>Data: {_html(result.data_source_note[:80])}</i>")

    if result.rationale:
        rat = result.rationale[:500]
        if len(result.rationale) > 500:
            rat += "…"
        lines.append("")
        lines.append(_html(rat))

    ts = result.created_at.strftime("%Y-%m-%d %H:%M UTC")
    lines.append("")
    lines.append(
        f"<i>{_html(result.model_id or 'rule-based')} | {ts}</i>"
    )
    lines.append("<i>ADVICE ONLY — no trade is executed automatically.</i>")

    return "\n".join(lines)


def _format_digests(title: str, results: List[AdviceResult]) -> List[str]:
    """One summary per market, split between symbols where Telegram's length
    limit requires it: a cut inside a tag makes Telegram refuse the message."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    messages = []
    for market in Market:
        by_symbol: Dict[str, List[AdviceResult]] = {}
        for result in results:
            if result.market == market:
                by_symbol.setdefault(result.symbol, []).append(result)
        head = f"<b>{_MARKET_EMOJI.get(market, market.value)}</b>\n<i>{title} — {today}</i>\n"
        text = head
        for symbol, items in sorted(by_symbol.items()):
            block = f"\n<b>{_html(symbol)}</b>\n"
            for r in items:
                line = (f"  {r.horizon.value.capitalize()}: {_DIRECTION_EMOJI[r.direction]} "
                        f"({round(r.confidence * 100)}%)")
                if r.target_price is not None and r.direction != Direction.NEUTRAL:
                    line += (f"  target {_fmt_price(r.target_price)}"
                             f", stop {_fmt_price(r.stop_price)}")
                block += line + "\n"
            if len(text) + len(block) + len(_FOOTER) > _MAX_MESSAGE_LEN:
                messages.append(text + _FOOTER)
                text = head
            text += block
        if by_symbol:
            messages.append(text + _FOOTER)
    return messages


# ---------------------------------------------------------------------------
# Secret resolution helper (mirrors Wave-6 AI module pattern)
# ---------------------------------------------------------------------------

async def _resolve_secret(
    env_key: str,
    config_value: Optional[str],
    db_pool,
) -> Optional[str]:
    """
    Resolve a secret in order:
    1. secrets_manager.get_async (DB-backed encrypted store)
    2. config_value (from advisor_config DB row, if pre-loaded)
    3. os.getenv(env_key)
    """
    if db_pool is not None:
        try:
            from security.secrets_manager import secrets as _secrets
            _secrets.initialize(db_pool)
            val = await _secrets.get_async(env_key, log_access=False)
            if val:
                return val
        except Exception as exc:
            logger.warning("[advisor_tg] secret lookup failed for %s: %s",
                           env_key, type(exc).__name__)

    if config_value and str(config_value).strip():
        return config_value

    return os.getenv(env_key)
