"""smart_money: getLogs range adaptation, tx netting, late-mark discipline, shrinkage."""
import json
import time

import pytest

from modules.smart_money.core import chain_scanner as cs
from modules.smart_money.core import flow_engine as fe
from modules.smart_money.core.cluster_scorer import WalletEvent, score_wallet

TOKEN = "0x" + "11" * 20
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
PAIR = "0x" + "ab" * 20


class Resp:
    def __init__(self, body, status=200):
        self.body, self.status = body, status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def json(self, **_kw):
        return self.body


class Session:
    """Endpoint A refuses getLogs, B serves at most 10 blocks."""

    def __init__(self, head=1000):
        self.head, self.log_calls = head, []

    def post(self, url, json=None, timeout=None):
        m, params = json["method"], json["params"]
        if m == "eth_getBlockByNumber":
            n = self.head if params[0] == "latest" else int(params[0], 16)
            ts = int(time.time()) - (self.head - n) * 12
            return Resp({"result": {"number": hex(n), "timestamp": hex(ts)}})
        if m == "eth_getLogs":
            frm, to = int(params[0]["fromBlock"], 16), int(params[0]["toBlock"], 16)
            self.log_calls.append((url, frm, to))
            if url == "A":
                return Resp({"error": {"message": "method not available on free tier"}})
            if to - frm + 1 > 10:
                return Resp({"error": {"message": "exceeds 10 block range"}})
            return Resp({"result": [self._log(b) for b in range(frm, to + 1) if b % 20 == 0]})
        if m == "eth_call":
            return Resp({"result": hex(6)})
        return Resp({"result": {"from": "0xWALLET"}})

    def _log(self, block):
        # base (TOKEN) is token0; the pool pays 5000 units (6 decimals) of it out
        words = [0, 10**18, 5000 * 10**6, 0]
        return {"address": PAIR, "topics": [cs.V2_SWAP_TOPIC], "blockNumber": hex(block),
                "logIndex": "0x1", "transactionHash": f"0x{block:x}",
                "data": "0x" + "".join(f"{w:064x}" for w in words)}


class Pool:
    def __init__(self):
        self.failures = []

    async def get_endpoint(self, *_a, **_k):
        return "A"

    async def get_all_endpoints(self, *_a):
        return ["A", "B"]

    async def report_success(self, provider_type, url, latency_ms=None):
        pass

    async def report_failure(self, provider_type, url, error_type=None, error_message=None):
        self.failures.append(url)

    async def report_rate_limit(self, *_a, **_k):
        pass


@pytest.fixture(autouse=True)
def _clean():
    for d in (cs._log_span, cs._log_blocked_until, cs._decimals_cache, cs._empty_scan_streak):
        d.clear()


@pytest.mark.asyncio
async def test_scan_falls_through_to_a_capable_endpoint_and_shrinks_the_range():
    session, pool = Session(), Pool()
    pairs = [{"pair_address": PAIR, "base_token": TOKEN, "base_symbol": "T",
              "quote_token": WETH, "price_usd": 1.0, "volume_h24": 1}]
    events, cursor = await cs.scan_chain(session, pool, "ethereum", pairs, 900, {})
    assert cursor == 1000
    assert {e["est_ts"] for e in events} and len(events) == 5          # 920..1000
    assert all(e["side"] == "buy" and abs(e["amount_usd"] - 5000) < 1e-6 for e in events)
    assert sum(1 for u, *_ in session.log_calls if u == "A") == 1       # then skipped
    assert pool.failures == []      # A still serves eth_call for everyone else


@pytest.mark.asyncio
async def test_rpc_failure_is_reported_to_the_pool():
    class Bad(Session):
        def post(self, url, json=None, timeout=None):
            return Resp({"error": {"message": "boom"}})
    pool = Pool()
    assert await cs._rpc(Bad(), pool, "ethereum", "eth_call", []) is None
    assert pool.failures


def test_scan_window_is_set_in_time():
    # 300s of arbitrum is ~1000+ blocks; the old fixed 600 skipped half of them
    assert cs.scan_window("arbitrum", 10_000 - 1100, 10_000, {}) == 10_000 - 1099
    # ethereum never reads blocks older than the event-age gate (30 min = 150)
    assert cs.scan_window("ethereum", 0, 10_000, {}) == 10_000 - 150


def test_atomic_round_trip_in_one_tx_is_not_accumulation():
    leg = dict(tx_hash="0x1", token=TOKEN, log_index=1)
    assert cs.net_swaps([{**leg, "side": "buy", "amount_usd": 9000.0},
                         {**leg, "side": "sell", "amount_usd": 8990.0}]) == []
    split = cs.net_swaps([{**leg, "side": "buy", "amount_usd": 3000.0},
                          {**leg, "side": "buy", "amount_usd": 2000.0, "log_index": 2}])
    assert len(split) == 1 and split[0]["amount_usd"] == 5000.0


def test_pair_filter_flips_money_base_and_drops_money_pairs():
    def pair(base, quote, addr=PAIR):
        return {"chainId": "ethereum", "liquidity": {"usd": 1e6}, "volume": {"h24": 1e6},
                "priceUsd": "3000", "priceNative": "1000", "pairAddress": addr,
                "baseToken": {"address": base, "symbol": "B"},
                "quoteToken": {"address": quote, "symbol": "Q"}}
    usdc = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
    assert cs._filter_pairs([pair(WETH, usdc)], "ethereum", 0, 0) == []
    out = cs._filter_pairs([pair(WETH, TOKEN)], "ethereum", 0, 0)
    assert out[0]["base_token"] == TOKEN and out[0]["price_usd"] == 3.0


def test_marks_are_never_early_and_expire_when_late():
    now = 1_000_000.0
    fwd = {}
    assert fe.mark_horizons(fwd, now - 3700, 1.0, 1.1, [60, 360], now)
    assert fwd == {"60": 10.0}
    stale = {}
    fe.mark_horizons(stale, now - 5 * 86400, 1.0, 9.0, [60, 1440], now)
    assert stale == {"60": None, "1440": None}
    row = dict(wallet="w", chain="c", token="t", side="buy", amount_usd=1,
               price_usd_at_event=1, fwd_returns=json.dumps(stale))

    class T:
        def timestamp(self):
            return now
    assert fe._row_to_event({**row, "block_time": T()}).fwd_returns_pct == {}


def test_score_shrinks_small_samples_and_counts_days_not_clips():
    now, day = 1_000_000_000.0, 86400.0
    kw = dict(now_ts=now, horizons_minutes=[60], half_life_days=0, min_events=3, n_target=12)

    def buys(n, per_day=1, ret=10.0):
        return [WalletEvent("w", "c", "t", "buy", 5000, 1.0, now - (2 + i // per_day) * day - i % per_day,
                            {60: ret}) for i in range(n)]
    assert score_wallet(buys(12, per_day=12), **kw) is None     # one bet, twelve clips
    short, long = score_wallet(buys(3), **kw), score_wallet(buys(30), **kw)
    assert 0.5 < short.score < long.score
    assert short.avg_fwd_return_pct < 5.0
