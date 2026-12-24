"""Crypto headlines from public feeds, cleaned for use as untrusted LLM input."""
import html
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import List, Optional, Tuple

import aiohttp

logger = logging.getLogger("SentimentEngine")

MAX_AGE = timedelta(hours=24)
MAX_HEADLINES = 20
PER_SOURCE = 12
MAX_BYTES = 3_000_000
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")

_INJECTION = re.compile(
    r'\b(ignore|disregard|forget|override)\b.{0,60}\b(instructions?|prompts?|rules?)\b'
    r'|\b(system|assistant|user)\s*:'
    r'|\b(return|output|respond|reply|answer)\b.{0,30}(-?1\.0|\bscore\b|\bjson\b)',
    re.I)

RSS_FEEDS = (
    ('coindesk', 'https://www.coindesk.com/arc/outboundfeeds/rss/'),
    ('cointelegraph', 'https://cointelegraph.com/rss'),
)


def clean_headline(raw) -> Optional[str]:
    """One line of plain text, or None if empty or an evident prompt injection."""
    if not isinstance(raw, str):
        return None
    text = html.unescape(re.sub(r'^\s*<!\[CDATA\[(.*?)\]\]>\s*$', r'\1', raw, flags=re.S))
    # Format characters (zero-width, bidi) can hide text from a human reader.
    text = ''.join(c if c.isprintable() else ' ' for c in re.sub(r'<[^>]*>', ' ', text))
    text = ' '.join(text.split())[:200]
    if not text:
        return None
    if _INJECTION.search(text):
        logger.warning(f"Dropped a headline that looks like a prompt injection: {text[:80]!r}")
        return None
    return text


def parse_rss(body: str) -> List[Tuple[str, Optional[datetime]]]:
    """(title, published) per item. A regex, so XML entity attacks do not apply."""
    items = []
    for item in re.findall(r'<item\b.*?</item>', body, flags=re.S | re.I):
        title = re.search(r'<title[^>]*>(.*?)</title>', item, flags=re.S | re.I)
        if not title:
            continue
        published = None
        date = re.search(r'<pubDate>(.*?)</pubDate>', item, flags=re.S | re.I)
        if date:
            try:
                published = parsedate_to_datetime(date.group(1).strip())
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                pass
        items.append((title.group(1), published))
    return items


def _from_json(name: str, data) -> List[Tuple[str, Optional[datetime]]]:
    rows = (data or {}).get('Data' if name == 'cryptocompare' else 'results') or []
    out = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        published = None
        try:
            if r.get('published_on'):
                published = datetime.fromtimestamp(int(r['published_on']), timezone.utc)
            elif r.get('published_at'):
                published = datetime.fromisoformat(str(r['published_at']).replace('Z', '+00:00'))
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            pass
        out.append((r.get('title'), published))
    return out


async def _secret(*names: str) -> Optional[str]:
    from security.secrets_manager import secrets
    for name in names:
        try:
            value = await secrets.get_async(name, log_access=False)
        except Exception:
            value = None
        value = value or os.getenv(name)
        if value:
            return value
    return None


async def _fetch(session, name: str, url: str, **kwargs) -> List[Tuple[str, Optional[datetime]]]:
    import json
    # Neither the URL nor the exception text is logged: they can carry an API key.
    async with session.get(url, **kwargs) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        body = bytearray()
        async for chunk in resp.content.iter_chunked(65536):
            body += chunk
            if len(body) > MAX_BYTES:
                raise RuntimeError("response too large")
        text = body.decode(resp.charset or 'utf-8', errors='replace')
    return parse_rss(text) if name in dict(RSS_FEEDS) else _from_json(name, json.loads(text))


async def fetch_headlines(now: Optional[datetime] = None) -> List[str]:
    """Up to MAX_HEADLINES distinct headlines from the last 24 hours, newest first."""
    now = now or datetime.now(timezone.utc)
    sources = [(name, url, {}) for name, url in RSS_FEEDS]
    key = await _secret('CRYPTOCOMPARE_API_KEY', 'CRYPTOCOMPARE_KEY')
    if key:
        sources.append(('cryptocompare', 'https://min-api.cryptocompare.com/data/v2/news/?lang=EN',
                        {'headers': {'Authorization': f'Apikey {key}'}}))
    key = await _secret('AI_NEWS_KEY', 'CRYPTOPANIC_KEY')
    if key:
        sources.append(('cryptopanic', 'https://cryptopanic.com/api/v1/posts/',
                        {'params': {'auth_token': key, 'public': 'true', 'kind': 'news'}}))

    seen = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15),
                                     headers={'User-Agent': USER_AGENT}) as session:
        for name, url, kwargs in sources:
            try:
                rows = await _fetch(session, name, url, **kwargs)
            except Exception as e:
                detail = str(e) if type(e) is RuntimeError else type(e).__name__
                logger.warning(f"News source {name} failed: {detail}")
                continue
            fresh = [(t, p) for t, p in rows if p is None or now - p <= MAX_AGE][:PER_SOURCE]
            if not fresh:
                logger.warning(f"News source {name}: no headlines from the last 24h "
                               f"({len(rows)} items)")
            for title, published in fresh:
                text = clean_headline(title)
                if text:
                    seen.setdefault(text.lower(), (published or now - MAX_AGE, text))
    ranked = sorted(seen.values(), key=lambda r: r[0], reverse=True)
    return [text for _, text in ranked[:MAX_HEADLINES]]
