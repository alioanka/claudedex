"""SMART_MONEY data acquisition — FREE sources only, read-only.

- Pair discovery + USD prices: DexScreener public API (no key).
- Swap events: EVM ``eth_getLogs`` over the watched pairs, RPC URLs ONLY via
  config.pool_engine.PoolEngine (get_endpoint + report_success/failure).
- Wallet attribution: ``eth_getTransactionByHash`` -> tx ``from``, budget-capped
  to the largest swaps so free-tier RPC quotas are respected.

Coverage limit (honest): v1 scans EVM chains only. Solana swap attribution
needs program-level parsing and is documented as a follow-up in CLAUDE.md.
Everything here is fail-soft: any error returns empty results, never raises.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote as url_quote

logger = logging.getLogger("smart_money")

DEXSCREENER_BASE = "https://api.dexscreener.com"

# keccak topic0 of UniswapV2 Swap(address,uint256,uint256,uint256,uint256,address)
V2_SWAP_TOPIC = "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
# keccak topic0 of UniswapV3 Swap(address,address,int256,int256,uint160,uint128,int24)
V3_SWAP_TOPIC = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
# Solidly forks (Aerodrome): Swap(address,address,uint256,uint256,uint256,uint256)
SOLIDLY_SWAP_TOPIC = "0xb3e2773606abfd36b5bd91394b3a54d1398336c65005baf7bf7a05efeffaf75b"
# PancakeSwap V3: the V3 event plus two uint128 protocol-fee fields
PANCAKE_V3_SWAP_TOPIC = "0x19b47279256b2a23a1665c810c8d55a1758940ee09377d4f8d26497a3577dc83"
_FOUR_AMOUNT_TOPICS = (V2_SWAP_TOPIC, SOLIDLY_SWAP_TOPIC)
_SIGNED_AMOUNT_TOPICS = (V3_SWAP_TOPIC, PANCAKE_V3_SWAP_TOPIC)

# Approximate seconds per block, for estimating event time from block offset.
BLOCK_SECONDS = {"ethereum": 12.0, "base": 2.0, "arbitrum": 0.3, "bsc": 3.0,
                 "polygon": 2.0, "avalanche": 2.0, "fantom": 1.0, "cronos": 6.0}

DEFAULT_SEARCH_QUERY = {"ethereum": "WETH", "base": "WETH", "arbitrum": "WETH",
                        "bsc": "WBNB", "polygon": "WMATIC"}

# Wrapped native per chain; its pools seed the watchlist. Operator-overridable
# via anchor_token_<chain>.
DEFAULT_ANCHOR_TOKEN = {
    "ethereum": "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",  # WETH
    "base":     "0x4200000000000000000000000000000000000006",  # WETH
    "arbitrum": "0x82aF49447D8a07e3bd95BD0d56f35241523fBab1",  # WETH
    "bsc":      "0xbb4CdB9CBd36B01bD1cBaEBF2De08d9173bc095c",  # WBNB
    "polygon":  "0x0d500B1d8E8eF31E21C99d1Db9A6444d3ADf1270",  # WMATIC (POL)
}

# Tokens that are money rather than a bet: a "buy" of these is somebody selling
# the other side of the pool, so the event is attributed to the other token.
MONEY_TOKENS = {
    # wrapped natives
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2", "0x4200000000000000000000000000000000000006",
    "0x82af49447d8a07e3bd95bd0d56f35241523fbab1", "0xbb4cdb9cbd36b01bd1cbaebf2de08d9173bc095c",
    "0x0d500b1d8e8ef31e21c99d1db9a6444d3adf1270",
    # dollar stables (ethereum, base, arbitrum, polygon, bsc)
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", "0xdac17f958d2ee523a2206206994597c13d831ec7",
    "0x6b175474e89094c44da98b954eedeac495271d0f", "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913",
    "0xd9aaec86b65d86f6a7b5b1b0c42ffa531710b6ca", "0xaf88d065e77c8cc2239327c5edb3a432268e5831",
    "0xff970a61a04b1ca14834a43f5de4533ebddb5cc8", "0xfd086bc7cd5c481dcc9c85ebe478a1c0b69fcbb9",
    "0x3c499c542cef5e3811e1192ce70d8cc03d5c3359", "0x2791bca1f2de4661ed88a30c99a7a9449aa84174",
    "0xc2132d05d31c914a87c6611c10748aeb04b58e8f", "0x55d398326f99059ff775485246999027b3197955",
    "0x8ac76a51cc950d9822d68b83fe1ad97b32cd580d",
    # wrapped / staked majors
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599", "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0",
    "0xae7ab96520de3a18e5e111b5eaab095312d7fe84", "0xcbb7c0000ab88b473b1f5afd9ef808440eed33bf",
    "0x2f2a2543b76a4166549f7aab2e75bef0aefc5b0f", "0x2ae3f1ec7f1f5012cfeab0185bfc7aa3cf0dec22",
    "0xc1cba3fcea344f92d9239c08c0568f6f2f0ee452", "0x5979d7b546e38e414f7e9822514be443a4800529",
}

_DECIMALS_SELECTOR = "0x313ce567"    # decimals()

# eth_getLogs limits differ per provider (10 blocks on some free tiers, 10k on
# others), so the block span is learned per endpoint instead of assumed.
_MAX_LOG_SPAN = 450
_MIN_LOG_SPAN = 10
_LOG_LIMIT_TTL_S = 6 * 3600.0
_MAX_LOG_CALLS_PER_TICK = 60
_log_span: Dict[str, Tuple[int, float]] = {}      # endpoint -> (span, learned_at)
_log_blocked_until: Dict[str, float] = {}         # endpoint -> monotonic deadline
_RANGE_ERROR_HINTS = ("range", "limit", "exceed", "too many", "too large",
                      "more than", "block span", "response size", "10 block")

_GETLOGS_WARN_INTERVAL_S = 3600.0
_getlogs_warn_at: Dict[str, float] = {}
_empty_scan_streak: Dict[str, int] = {}
_EMPTY_SCAN_WARN_THRESHOLD = 24      # ~2h of consecutive all-empty 5-min scans


def _warn_getlogs_degraded(chain: str, detail: str) -> None:
    """At most one WARNING per chain per hour, naming the operator action."""
    now = time.monotonic()
    last = _getlogs_warn_at.get(chain)
    if last is not None and (now - last) < _GETLOGS_WARN_INTERVAL_S:
        logger.debug("ingest[%s]: getLogs degraded (%s)", chain, detail)
        return
    _getlogs_warn_at[chain] = now
    logger.warning(
        "ingest[%s]: %s. No configured %s endpoint can serve this scan; add a "
        "getLogs-capable one (Alchemy, dRPC) in /settings/rpc-api.",
        chain, detail, f"{chain.upper()}_RPC")

# (chain, token) -> decimals
_decimals_cache: Dict[tuple, int] = {}


def _u256(word: str) -> int:
    return int(word, 16)


def _i256(word: str) -> int:
    v = int(word, 16)
    return v - (1 << 256) if v >= (1 << 255) else v


def _words(data: str) -> List[str]:
    d = data[2:] if data.startswith("0x") else data
    return [d[i:i + 64] for i in range(0, len(d), 64)]


# ───────────────────────────── DexScreener ──────────────────────────────────

async def _dexscreener_pairs(session, url: str) -> Tuple[list, Optional[int]]:
    """GET a DexScreener endpoint; return (pairs_list, http_status_or_None).
    Fail-soft: ([], status) on non-200, ([], None) on exception."""
    try:
        async with session.get(url, timeout=15) as resp:
            if resp.status != 200:
                return [], resp.status
            payload = await resp.json(content_type=None)
    except Exception as exc:
        logger.warning("dexscreener fetch fail-soft (%s): %s", url, exc)
        return [], None
    if isinstance(payload, list):           # /token-pairs/v1, /tokens/v1
        return payload, 200
    return ((payload or {}).get("pairs") or []), 200


def _filter_pairs(raw: list, chain: str, min_liq: float, min_vol: float) -> list:
    out = []
    for p in raw:
        try:
            if p.get("chainId") != chain:
                continue
            liq = float((p.get("liquidity") or {}).get("usd") or 0)
            vol = float((p.get("volume") or {}).get("h24") or 0)
            price = float(p.get("priceUsd") or 0)
            if liq < min_liq or vol < min_vol or price <= 0:
                continue
            base, quote = p["baseToken"], p["quoteToken"]
            if base["address"].lower() in MONEY_TOKENS:
                if quote["address"].lower() in MONEY_TOKENS:
                    continue                # WETH/USDC flow says nothing
                native = float(p.get("priceNative") or 0)   # base in quote units
                if native <= 0:
                    continue
                base, quote, price = quote, base, price / native
            pair_address = p["pairAddress"].lower()
            if len(pair_address) != 42:     # V4 pool ids emit no pair-level logs
                continue
            out.append({
                "pair_address": pair_address,
                "base_token": base["address"].lower(),
                "base_symbol": base.get("symbol", "?"),
                "quote_token": quote["address"].lower(),
                "price_usd": price, "volume_h24": vol,
            })
        except Exception:
            continue
    out.sort(key=lambda x: x["volume_h24"], reverse=True)
    return out


async def discover_pairs(session, chain: str, cfg: dict) -> List[dict]:
    """Top watched pairs for a chain by 24h volume, liquidity-filtered: the
    pools of the chain's wrapped native plus the text search, merged."""
    min_liq = float(cfg.get("min_pair_liquidity_usd", 100000))
    min_vol = float(cfg.get("min_pair_volume_24h_usd", 250000))
    cap = int(cfg.get("watch_pairs_per_chain", 12))
    anchor = str(cfg.get(f"anchor_token_{chain}",
                         DEFAULT_ANCHOR_TOKEN.get(chain, ""))).strip()
    query = str(cfg.get(f"search_query_{chain}",
                        DEFAULT_SEARCH_QUERY.get(chain, "WETH")))
    urls = [f"{DEXSCREENER_BASE}/latest/dex/search?q={url_quote(query)}"]
    if anchor:
        urls.insert(0, f"{DEXSCREENER_BASE}/token-pairs/v1/{chain}/{anchor}")
    merged: Dict[str, dict] = {}
    for url in urls:
        raw, status = await _dexscreener_pairs(session, url)
        if status not in (200, None):
            logger.warning("dexscreener %s -> HTTP %d", chain, status)
        for p in _filter_pairs(raw, chain, min_liq, min_vol):
            merged.setdefault(p["pair_address"], p)
    return sorted(merged.values(), key=lambda p: p["volume_h24"], reverse=True)[:cap]


async def fetch_token_prices(session, chain: str,
                             tokens: List[str]) -> Dict[str, float]:
    """Current USD price per token (its deepest pool on the chain).

    DexScreener caps the PAIRS per response, so popular tokens crowd others out
    of a batch; whatever a batch did not answer is asked for on its own."""
    prices: Dict[str, float] = {}

    async def ask(batch: List[str]) -> None:
        raw, _status = await _dexscreener_pairs(
            session, f"{DEXSCREENER_BASE}/tokens/v1/{chain}/{','.join(batch)}")
        best_liq: Dict[str, float] = {}
        for p in raw:
            try:
                if p.get("chainId") != chain:
                    continue
                token = p["baseToken"]["address"].lower()
                liq = float((p.get("liquidity") or {}).get("usd") or 0)
                price = float(p.get("priceUsd") or 0)
            except (KeyError, TypeError, ValueError):
                continue
            if token in batch and price > 0 and liq >= best_liq.get(token, -1.0):
                best_liq[token] = liq
                prices[token] = price

    for i in range(0, len(tokens), 30):                 # API max 30 per call
        await ask(tokens[i:i + 30])
    if prices:                                          # source is up
        for token in [t for t in tokens if t not in prices][:20]:
            await ask([token])
    return prices


# ───────────────────────────── EVM JSON-RPC ─────────────────────────────────

async def _post_rpc(session, url: str, method: str,
                    params: list) -> Tuple[Optional[object], Optional[str]]:
    """One JSON-RPC POST -> (result, error). error 'rate_limit' marks a 429."""
    try:
        async with session.post(url, json={"jsonrpc": "2.0", "id": 1,
                                           "method": method, "params": params},
                                timeout=20) as resp:
            if resp.status == 429:
                return None, "rate_limit"
            try:
                body = await resp.json(content_type=None)
            except ValueError:
                return None, f"http {resp.status}"
    except Exception as exc:
        # Transport errors embed the URL (and its key); keep only the type.
        return None, f"transport {type(exc).__name__}"
    if not isinstance(body, dict):
        return None, f"http {resp.status}"
    if body.get("error"):
        err = body["error"]
        msg = err.get("message") if isinstance(err, dict) else err
        return None, str(msg)[:200]
    if resp.status != 200:
        return None, f"http {resp.status}"
    return body.get("result"), None


async def _rpc(session, pool_engine, chain: str, method: str,
               params: list) -> Optional[object]:
    """JSON-RPC through the shared PoolEngine; one retry on another endpoint."""
    provider_type = f"{chain.upper()}_RPC"
    for _attempt in range(2):
        url = await pool_engine.get_endpoint(provider_type, method=method)
        if not url:
            return None
        t0 = time.monotonic()
        result, err = await _post_rpc(session, url, method, params)
        if err is None:
            await pool_engine.report_success(
                provider_type, url, int((time.monotonic() - t0) * 1000))
            return result
        await _report_rpc_error(pool_engine, provider_type, url, err)
    return None


async def _report_rpc_error(pool_engine, provider_type: str, url: str,
                            err: str) -> None:
    if err == "rate_limit":
        await pool_engine.report_rate_limit(provider_type, url, duration_seconds=60)
    else:
        await pool_engine.report_failure(provider_type, url,
                                         error_type="rpc_error", error_message=err)


def _log_span_for(url: str) -> int:
    span, at = _log_span.get(url, (_MAX_LOG_SPAN, 0.0))
    return span if time.monotonic() - at < _LOG_LIMIT_TTL_S else _MAX_LOG_SPAN


async def _get_logs(session, pool_engine, chain: str, frm: int, head: int,
                    addresses: List[str],
                    budget: int) -> Tuple[Optional[list], int, int, str]:
    """Swap logs from ``frm`` over the widest span an endpoint will serve.

    -> (logs, last_block, calls_used, last_error); logs None = nobody served it.
    A range complaint halves that endpoint's span. An endpoint that refuses even
    the smallest span is skipped here for a while but NOT reported as failing:
    it still serves every other method for the other modules.
    """
    provider_type = f"{chain.upper()}_RPC"
    calls, last_err = 0, "no endpoint configured"
    primary = await pool_engine.get_endpoint(provider_type, method="eth_getLogs")
    urls = [primary] if primary else []
    urls += [u for u in await pool_engine.get_all_endpoints(provider_type) if u not in urls]
    for url in urls:
        if _log_blocked_until.get(url, 0.0) > time.monotonic():
            continue
        while calls < budget:
            span = _log_span_for(url)
            to = min(frm + span - 1, head)
            calls += 1
            logs, err = await _post_rpc(session, url, "eth_getLogs", [{
                "fromBlock": hex(frm), "toBlock": hex(to), "address": addresses,
                "topics": [[*_FOUR_AMOUNT_TOPICS, *_SIGNED_AMOUNT_TOPICS]]}])
            if err is None:
                return logs or [], to, calls, ""
            last_err = err
            if err == "rate_limit" or err.startswith("transport"):
                await _report_rpc_error(pool_engine, provider_type, url, err)
                break
            asked = to - frm + 1
            if asked > _MIN_LOG_SPAN and any(h in err.lower() for h in _RANGE_ERROR_HINTS):
                _log_span[url] = (max(_MIN_LOG_SPAN, asked // 2), time.monotonic())
                continue
            _log_blocked_until[url] = time.monotonic() + _LOG_LIMIT_TTL_S
            break
    return None, frm - 1, calls, last_err


async def _token_decimals(session, pool_engine, chain: str, token: str) -> Optional[int]:
    """None when unknown: guessing 18 for a 6-decimal token is a 10^12 error."""
    key = (chain, token)
    if key in _decimals_cache:
        return _decimals_cache[key]
    res = await _rpc(session, pool_engine, chain, "eth_call",
                     [{"to": token, "data": _DECIMALS_SELECTOR}, "latest"])
    try:
        dec = int(str(res), 16)
    except ValueError:
        return None
    if not 0 <= dec <= 36:
        return None
    _decimals_cache[key] = dec
    return dec


def _decode_base_amount(log: dict, base_is_token0: bool) -> Optional[Tuple[str, int]]:
    """-> (side, base_amount_raw) from a Swap log; None = not decodable."""
    topic0 = (log.get("topics") or [""])[0].lower()
    w = _words(log.get("data") or "0x")
    try:
        if topic0 in _FOUR_AMOUNT_TOPICS and len(w) >= 4:
            a0_in, a1_in, a0_out, a1_out = (_u256(w[0]), _u256(w[1]),
                                            _u256(w[2]), _u256(w[3]))
            base_in = a0_in if base_is_token0 else a1_in
            base_out = a0_out if base_is_token0 else a1_out
            if base_out > 0 and base_in == 0:
                return "buy", base_out          # pool pays base out -> buyer
            if base_in > 0 and base_out == 0:
                return "sell", base_in
            return None
        if topic0 in _SIGNED_AMOUNT_TOPICS and len(w) >= 2:
            base_amt = _i256(w[0]) if base_is_token0 else _i256(w[1])
            if base_amt < 0:
                return "buy", -base_amt         # negative = pool sends base out
            if base_amt > 0:
                return "sell", base_amt
    except Exception:
        return None
    return None


async def _block_ts(session, pool_engine, chain: str, block: str) -> Optional[Tuple[int, int]]:
    obj = await _rpc(session, pool_engine, chain, "eth_getBlockByNumber", [block, False])
    try:
        return int(obj["number"], 16), int(obj["timestamp"], 16)
    except (KeyError, TypeError, ValueError):
        return None


def scan_window(chain: str, cursor: Optional[int], head: int, cfg: dict) -> int:
    """First block to scan. The span is set in TIME (one poll interval, bounded
    by the event-age gate): a fixed block count covers 2h on ethereum but only
    half a poll interval on arbitrum."""
    blk = BLOCK_SECONDS.get(chain, 12.0)
    poll_s = float(cfg.get("poll_interval_seconds", 300))
    max_age = int(float(cfg.get("max_event_age_minutes", 30)) * 60.0 / blk)
    span = max(int(cfg.get("max_blocks_per_tick", 600)), int(2 * poll_s / blk))
    lookback = max(int(cfg.get("initial_lookback_blocks", 300)), int(poll_s / blk))
    start = cursor + 1 if cursor is not None else head - lookback
    return max(start, head - min(span, max_age), 0)


def net_swaps(swaps: List[dict]) -> List[dict]:
    """Collapse the swaps of one transaction per token. Split routes become one
    event, and a buy+sell of the same token in one tx (atomic arbitrage) nets
    out instead of scoring a bot as an accumulator."""
    grouped: Dict[tuple, List[dict]] = {}
    for s in swaps:
        grouped.setdefault((s["tx_hash"], s["token"]), []).append(s)
    out = []
    for legs in grouped.values():
        gross = sum(s["amount_usd"] for s in legs)
        net = sum(s["amount_usd"] if s["side"] == "buy" else -s["amount_usd"] for s in legs)
        if abs(net) < 0.5 * gross:
            continue
        first = min(legs, key=lambda s: s["log_index"])
        out.append({**first, "side": "buy" if net > 0 else "sell", "amount_usd": abs(net)})
    return out


async def scan_chain(session, pool_engine, chain: str, pairs: List[dict],
                     cursor: Optional[int], cfg: dict) -> Tuple[List[dict], Optional[int]]:
    """Scan Swap logs on the watched pairs since cursor; attribute wallets.

    Returns (events, new_cursor); the cursor only moves past blocks that were
    really read. price_usd is the price at OBSERVATION, i.e. what a follower
    could have paid, never the wallet's own better fill.
    """
    if not pairs:
        return [], cursor
    latest = await _block_ts(session, pool_engine, chain, "latest")
    if latest is None:
        return [], cursor
    head, head_ts = latest
    start = scan_window(chain, cursor, head, cfg)
    if start > head:
        return [], cursor
    first = await _block_ts(session, pool_engine, chain, hex(start)) if start < head else None
    blk_secs = ((head_ts - first[1]) / (head - start)
                if first else BLOCK_SECONDS.get(chain, 12.0))

    pair_meta = {p["pair_address"]: p for p in pairs}
    min_usd = float(cfg.get("min_event_usd", 2000))
    max_age_s = float(cfg.get("max_event_age_minutes", 30)) * 60.0
    lookup_budget = int(cfg.get("max_wallet_lookups_per_tick", 60))
    now = time.time()
    raw_swaps: List[dict] = []
    frm, budget, n_logs = start, _MAX_LOG_CALLS_PER_TICK, 0
    while frm <= head and budget > 0:
        logs, last, used, err = await _get_logs(
            session, pool_engine, chain, frm, head, list(pair_meta), budget)
        budget -= used
        if logs is None:
            _warn_getlogs_degraded(chain, f"eth_getLogs failed from block {frm}: {err}")
            break
        n_logs += len(logs)
        for log in logs:
            meta = pair_meta.get((log.get("address") or "").lower())
            if not meta or log.get("removed"):
                continue
            decoded = _decode_base_amount(log, meta["base_token"] < meta["quote_token"])
            if not decoded:
                continue
            side, raw_amt = decoded
            est_ts = head_ts - (head - int(log.get("blockNumber", "0x0"), 16)) * blk_secs
            if now - est_ts > max_age_s:
                continue
            dec = await _token_decimals(session, pool_engine, chain, meta["base_token"])
            if dec is None:
                continue
            raw_swaps.append({
                "chain": chain, "token": meta["base_token"],
                "token_symbol": meta["base_symbol"], "side": side,
                "amount_usd": raw_amt / (10 ** dec) * meta["price_usd"],
                "price_usd": meta["price_usd"], "est_ts": est_ts,
                "tx_hash": log.get("transactionHash"),
                "log_index": int(log.get("logIndex", "0x0"), 16),
            })
        frm = last + 1
    new_cursor = frm - 1 if frm > start else cursor

    # Some providers answer a capped query with 200 + [] instead of an error.
    if n_logs:
        _empty_scan_streak[chain] = 0
    elif frm > start:
        streak = _empty_scan_streak[chain] = _empty_scan_streak.get(chain, 0) + 1
        if streak >= _EMPTY_SCAN_WARN_THRESHOLD:
            _warn_getlogs_degraded(
                chain, f"0 Swap logs in {streak} consecutive scans of {len(pairs)} pairs")

    swaps = [s for s in net_swaps(raw_swaps) if s["amount_usd"] >= min_usd]
    swaps.sort(key=lambda s: s["amount_usd"], reverse=True)
    tx_from: Dict[str, Optional[str]] = {}
    events: List[dict] = []
    for s in swaps:
        txh = s["tx_hash"]
        if txh not in tx_from:
            if len(tx_from) >= lookup_budget:
                continue
            tx = await _rpc(session, pool_engine, chain, "eth_getTransactionByHash", [txh])
            tx_from[txh] = str((tx or {}).get("from") or "").lower() or None
        if tx_from[txh]:
            events.append({**s, "wallet": tx_from[txh]})
    return events, new_cursor
