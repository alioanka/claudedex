"""
bist_discovery — Borsa Istanbul gainers / most-active (degraded, fail-soft).

Borsa Istanbul has no free movers API. Sources, in order:
  1. Fonoloji movers + screener (needs a key).
  2. advisor_discovery_bist_scrape_url, an operator-supplied JSON (off).
  3. The BIST-50 list itself, without movement data.

Returns ".IS"-suffixed tickers (e.g. "THYAO.IS") for the existing BISTAnalyzer.

Trending != good.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
from typing import List, Optional, Set
from urllib.parse import urlsplit

from modules.advisor.core.discovery.base import (
    DiscoveryCandidate,
    cfg_float,
    cfg_int,
    screen_dedupe_rank,
)

logger = logging.getLogger("advisor.discovery.bist")


async def discover(
    config: dict,
    exclude: Set[str],
    top_n: int,
) -> List[DiscoveryCandidate]:
    """Return up to top_n NEW BIST candidates. Fail-soft -> []."""
    try:
        min_abs_chg = cfg_float(config, "advisor_discovery_bist_min_abs_change_pct", 2.0)
        universe_cap = cfg_int(config, "advisor_discovery_bist_universe_cap", 100)


        # No-op without a Fonoloji key.
        candidates = await _fetch_fonoloji_movers(config, universe_cap)

        # Operator-configured JSON movers source.
        if not candidates:
            scrape_url = str(config.get("advisor_discovery_bist_scrape_url", "")).strip()
            if scrape_url:
                candidates = await _fetch_scrape(scrape_url, universe_cap)

        # LAST-RESORT: surface the maintained BIST universe itself so BIST gems
        # are NEVER empty just because no movers feed exists. The analyzer still
        # produces the real directional advice; dedupe drops watchlist/open-sim
        # names. Gated by advisor_discovery_bist_use_universe (default true).
        used_universe_fallback = False
        if not candidates and str(
            config.get("advisor_discovery_bist_use_universe", "true")
        ).lower() == "true":
            candidates = _fetch_universe_candidates(config, universe_cap)
            used_universe_fallback = bool(candidates)

        if not candidates:
            logger.info("[discovery.bist] no candidates (fail-soft / degraded).")
            return []

        # The universe fallback has no %-move data, so a min-abs-change screen
        # would NOT reject it (missing metric => kept) — but be explicit: when we
        # are surfacing the universe, do not apply the movers change floor.
        eff_min_abs_chg = 0.0 if used_universe_fallback else min_abs_chg

        ranked = screen_dedupe_rank(
            candidates,
            exclude,
            min_abs_change_pct=eff_min_abs_chg,
            exclude_stablecoins=False,
            top_n=top_n,
        )
        logger.info(
            "[discovery.bist] %d universe -> %d screened candidates.",
            len(candidates), len(ranked),
        )
        return ranked
    except Exception as exc:
        logger.warning("[discovery.bist] FAIL-SOFT: %s", exc)
        return []


def _coerce_listing(raw, universe_cap: int, source: str = "fonoloji") -> List[DiscoveryCandidate]:
    """Turn a movers listing (DataFrame or list-of-dict) into candidates."""
    rows: List[dict] = []
    try:
        # pandas DataFrame
        if hasattr(raw, "to_dict") and hasattr(raw, "columns"):
            df = raw
            if hasattr(df, "reset_index"):
                df = df.reset_index()
            rows = df.to_dict("records")
        elif isinstance(raw, (list, tuple)):
            rows = [r for r in raw if isinstance(r, dict)]
        elif isinstance(raw, dict):
            rows = [raw]
    except Exception:
        return []

    out: List[DiscoveryCandidate] = []
    for r in rows:
        sym = (
            r.get("symbol") or r.get("code") or r.get("ticker")
            or r.get("Symbol") or r.get("Code")
        )
        if not sym:
            continue
        pct = _f(r.get("change_pct") or r.get("changePercent") or r.get("change"))
        price = _f(r.get("price") or r.get("last") or r.get("close"))
        vol = _f(r.get("volume") or r.get("amount") or r.get("turnover"))
        out.append(DiscoveryCandidate(
            symbol=_is_suffix(str(sym)),
            market="bist",
            source=source,
            price=price,
            change_pct_24h=pct,
            quote_volume=vol,
        ))
    if universe_cap > 0:
        out = out[:universe_cap]
    return out


def _fetch_universe_candidates(config: dict, universe_cap: int) -> List[DiscoveryCandidate]:
    """
    Build candidates from the maintained BIST-50 universe (analyzers/universes).
    No %-move/volume metrics — these surface low-ranked but ensure BIST gems are
    never empty. Fail-soft -> [].
    """
    try:
        from modules.advisor.core.analyzers.universes import BIST_50
    except Exception as exc:
        logger.debug("[discovery.bist] universe import failed: %s", exc)
        return []
    out: List[DiscoveryCandidate] = []
    for sym in BIST_50:
        out.append(DiscoveryCandidate(
            symbol=_is_suffix(sym), market="bist", source="universe:bist50",
        ))
    if universe_cap > 0:
        out = out[:universe_cap]
    logger.info("[discovery.bist] universe fallback: %d BIST-50 candidates.", len(out))
    return out


async def _fetch_fonoloji_movers(config: dict, universe_cap: int) -> List[DiscoveryCandidate]:
    """
    Fonoloji BIST gems candidate source via the shared client (verified
    contract). Tried when ADVISOR_FONOLOJI_API_KEY is present:
      1. GET /market/stock-movers  -> intraday BIST gainers/losers
      2. GET /screener/bist?roe_min=&pe_max=&...  -> fundamental screen
         (e.g. high-ROE / low-PE) as a SECOND candidate batch.
    Runs the (sync, TTL-cached) client in an executor. Fail-soft -> [].
    """
    try:
        from modules.advisor.core.data.fonoloji_client import (
            FonolojiClient, resolve_api_key,
        )
    except Exception:
        return []
    if not resolve_api_key(config):
        return []

    def _pull() -> List[DiscoveryCandidate]:
        try:
            client = FonolojiClient(config)
        except Exception:
            return []
        out: List[DiscoveryCandidate] = []

        # 1) Intraday movers.
        for batch in _movers_batches(client.stock_movers()):
            out.extend(_coerce_listing(batch, universe_cap))

        # 2) Optional screener batch (high-ROE / low-PE value tilt). Enabled by
        #    default so gems are not empty; AND-combined optional filters.
        if str(config.get("advisor_discovery_bist_screener_enabled", "true")).lower() == "true":
            screened = client.screener_bist(**_screener_filters(config))
            if isinstance(screened, dict):
                screened = (screened.get("stocks") or screened.get("data")
                            or screened.get("results") or screened.get("rows")
                            or screened.get("items") or [])
            if isinstance(screened, list):
                out.extend(_coerce_listing(screened, universe_cap))
        return out

    try:
        loop = asyncio.get_event_loop()
        cands = await loop.run_in_executor(None, _pull)
    except Exception as exc:
        logger.debug("[discovery.bist] Fonoloji gems failed (soft): %s", exc)
        return []

    if cands:
        logger.info("[discovery.bist] Fonoloji gems: %d candidate rows.", len(cands))
    if universe_cap > 0:
        cands = cands[:universe_cap]
    return cands


def _movers_batches(payload):
    """Yield list-of-dict batches from a /market/stock-movers payload. Shape is
    operator-confirmable; tolerate a gainers/losers split or a flat list."""
    if payload is None:
        return
    if isinstance(payload, list):
        yield payload
        return
    if isinstance(payload, dict):
        emitted = False
        for k in ("gainers", "losers", "top_gainers", "top_losers",
                  "movers", "data", "result", "results", "rows", "items"):
            v = payload.get(k)
            if isinstance(v, list) and v:
                yield v
                emitted = True
        if not emitted:
            for k in ("data", "result"):
                v = payload.get(k)
                if isinstance(v, dict):
                    for k2 in ("gainers", "losers", "movers"):
                        v2 = v.get(k2)
                        if isinstance(v2, list) and v2:
                            yield v2


def _screener_filters(config: dict) -> dict:
    """Build the /screener/bist query from optional operator knobs. All optional
    and AND-combined per the verified contract; empties are dropped by the
    client. Defaults to a mild high-ROE / low-PE value tilt + a result limit."""
    def _f(key, default):
        raw = config.get(key, default)
        try:
            return None if raw in ("", None) else float(raw)
        except (TypeError, ValueError):
            return None

    return {
        "pe_max": _f("advisor_discovery_bist_pe_max", 25),
        "roe_min": _f("advisor_discovery_bist_roe_min", 15),
        "pb_max": _f("advisor_discovery_bist_pb_max", ""),
        "dividend_yield_min": _f("advisor_discovery_bist_div_min", ""),
        "sort_by": str(config.get("advisor_discovery_bist_sort_by", "roe") or "") or None,
        "sort_order": str(config.get("advisor_discovery_bist_sort_order", "desc") or "") or None,
        "limit": int(_f("advisor_discovery_bist_screener_limit", 30) or 30),
    }


async def _is_public_https(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        return False
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(parts.hostname, 443)
    except (OSError, UnicodeError):
        return False
    return bool(infos) and all(ipaddress.ip_address(info[4][0]).is_global for info in infos)


async def _fetch_scrape(url: str, universe_cap: int) -> List[DiscoveryCandidate]:
    """
    Optional operator-configured JSON movers source. Expects a JSON array of
    objects with symbol/change/price/volume-ish keys. Fail-soft -> [].

    The URL is set from the dashboard, so it must not reach internal services:
    https only, public addresses only, no redirects.
    """
    if not await _is_public_https(url):
        logger.warning("[discovery.bist] advisor_discovery_bist_scrape_url must be a public "
                       "https address; ignored.")
        return []
    try:
        import aiohttp
    except ImportError:
        return []
    try:
        timeout = aiohttp.ClientTimeout(total=10.0)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(url, allow_redirects=False) as resp:
                if resp.status != 200:
                    return []
                data = await resp.json(content_type=None)
        if isinstance(data, dict):
            data = data.get("data") or data.get("rows") or []
        return _coerce_listing(data, universe_cap, source="custom_url")
    except Exception as exc:
        logger.debug("[discovery.bist] scrape failed (soft): %s", exc)
        return []


def _is_suffix(sym: str) -> str:
    s = sym.strip().upper()
    if not s:
        return s
    if s.endswith(".IS"):
        return s
    # bare BIST tickers -> add .IS for yfinance/borsapy consistency
    return f"{s}.IS"


def _f(v) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Guarded self-test (no network) — coerce a mock listing + screen.
# ---------------------------------------------------------------------------

def _selftest() -> None:
    from modules.advisor.core.discovery.base import build_exclude_set

    raw = [
        {"symbol": "THYAO", "change_pct": 8.0, "price": 300.0, "volume": 1e7},
        {"symbol": "EREGL.IS", "change_pct": -5.0, "price": 40.0, "volume": 5e6},
        {"code": "FLAT", "change": 0.5, "last": 10.0, "volume": 1e6},  # below min change
        {"nope": 1},  # no symbol -> skipped
    ]
    cands = _coerce_listing(raw, 100)
    assert len(cands) == 3, f"coerce count {len(cands)}"
    assert any(c.symbol == "THYAO.IS" for c in cands), "suffix not added"
    assert any(c.symbol == "EREGL.IS" for c in cands), "existing suffix mangled"

    exclude = build_exclude_set(watchlist=["THYAO.IS"])
    out = screen_dedupe_rank(
        cands, exclude, min_abs_change_pct=2.0, exclude_stablecoins=False, top_n=5
    )
    syms = [c.symbol for c in out]
    assert "THYAO.IS" not in syms, "watchlist not excluded"
    assert "FLAT.IS" not in syms, "low-move not screened"
    assert "EREGL.IS" in syms

    # _movers_batches: flat list, gainers/losers split, nested.
    assert list(_movers_batches([{"a": 1}])) == [[{"a": 1}]]
    split = list(_movers_batches({"gainers": [{"symbol": "A"}],
                                  "losers": [{"symbol": "B"}]}))
    assert len(split) == 2, split
    assert list(_movers_batches(None)) == []
    nested = list(_movers_batches({"data": {"gainers": [{"symbol": "C"}]}}))
    assert nested == [[{"symbol": "C"}]], nested

    # _screener_filters: defaults present, empties dropped to None.
    f = _screener_filters({})
    assert f["roe_min"] == 15 and f["pe_max"] == 25 and f["limit"] == 30
    assert f["pb_max"] is None and f["dividend_yield_min"] is None
    print("bist_discovery._selftest OK:", syms)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _selftest()
