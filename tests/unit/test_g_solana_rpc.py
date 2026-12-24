"""Jupiter helper and Solana RPC client."""
import base64
import json

import base58
import pytest
from solders.hash import Hash
from solders.keypair import Keypair
from solders.message import MessageV0
from solders.null_signer import NullSigner
from solders.pubkey import Pubkey
from solders.system_program import TransferParams, transfer
from solders.transaction import VersionedTransaction

import modules.solana_strategies.jupiter_helper as jh
from modules.solana_strategies.paper import PaperCosts
from modules.solana_strategies.rugcheck import parse_report
from modules.solana_strategies.solana_rpc import RpcError, SolanaRPC, redact_url

OWNER, MINT = "Owner", "Mint"


class ScriptedRPC(SolanaRPC):
    """`replies[method]` is a list of results or exceptions; the last one repeats."""

    def __init__(self, **replies):
        super().__init__(["https://node/key"])
        self.replies, self.calls = replies, []

    async def call(self, method, params):
        self.calls.append((method, params))
        queue = self.replies.get(method, [None])
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def status(value):
    return {"value": [value]}


LANDED = status({"confirmationStatus": "confirmed", "err": None})
FAILED = status({"confirmationStatus": "confirmed", "err": {"InstructionError": [3, {"Custom": 6001}]}})


async def test_same_bytes_are_resent_until_landed():
    rpc = ScriptedRPC(sendTransaction=["s"], getBlockHeight=[10], getSignatureStatuses=[status(None), status(None), LANDED])
    assert await rpc.send_until_final("TX", "SIG", 100, poll_s=0) == ("confirmed", "")
    sent = [p[0] for m, p in rpc.calls if m == "sendTransaction"]
    assert len(sent) == 3 and set(sent) == {"TX"}


async def test_expired_blockhash_is_a_definite_failure():
    rpc = ScriptedRPC(sendTransaction=["s"], getBlockHeight=[131], getSignatureStatuses=[status(None)])
    result, detail = await rpc.send_until_final("TX", "SIG", 100, poll_s=0)
    assert result == "failed" and "expired" in detail


async def test_a_lagging_node_does_not_make_a_landed_transaction_expired():
    """Declared expired, the order would be sent a second time."""
    rpc = ScriptedRPC(sendTransaction=["s"], getBlockHeight=[101],
                      getSignatureStatuses=[status(None), status(None), status(None), LANDED])
    assert await rpc.send_until_final("TX", "SIG", 100, poll_s=0) == ("confirmed", "")


async def test_onchain_error_is_not_a_success():
    rpc = ScriptedRPC(sendTransaction=["s"], getBlockHeight=[1], getSignatureStatuses=[FAILED])
    assert (await rpc.send_until_final("TX", "SIG", 100, poll_s=0))[0] == "failed"


async def test_silent_node_gives_unknown_not_failed():
    rpc = ScriptedRPC(sendTransaction=[ConnectionError("x")], getBlockHeight=[ConnectionError("x")],
                      getSignatureStatuses=[ConnectionError("x")])
    assert (await rpc.send_until_final("TX", "SIG", 100, timeout_s=0.05, poll_s=0.01))[0] == "unknown"


async def test_preflight_rejection_fails_at_once():
    rpc = ScriptedRPC(sendTransaction=[RpcError({"message": "slippage", "data": {"logs": ["Program X failed"]}})])
    result, detail = await rpc.send_until_final("TX", "SIG", 100, poll_s=0)
    assert result == "failed" and "Program X failed" in detail


async def test_balance_unknown_is_none_and_empty_is_zero():
    assert await ScriptedRPC(getTokenAccountsByOwner=[ConnectionError("x")]).token_balance(OWNER, MINT) is None
    assert await ScriptedRPC(getTokenAccountsByOwner=[{"value": []}]).token_balance(OWNER, MINT) == (0, None)


async def test_token_2022_traps_are_found_and_unreadable_is_none():
    def mint(**info):
        return {"value": {"data": {"program": "spl-token-2022",
                                   "parsed": {"type": "mint", "info": {"decimals": 6, **info}}}}}
    clean = mint(freezeAuthority=None, extensions=[{"extension": "metadataPointer", "state": {}}])
    assert await ScriptedRPC(getAccountInfo=[clean]).mint_blockers(MINT) == []
    trap = mint(freezeAuthority="A", extensions=[
        {"extension": "permanentDelegate", "state": {"delegate": "B"}},
        {"extension": "transferFeeConfig", "state": {"newerTransferFee": {"transferFeeBasisPoints": 9000}}}])
    assert len(await ScriptedRPC(getAccountInfo=[trap]).mint_blockers(MINT)) == 3
    assert await ScriptedRPC(getAccountInfo=[ConnectionError("x")]).mint_blockers(MINT) is None


async def test_outcome_reads_realised_amounts():
    tx = {"transaction": {"message": {"accountKeys": [{"pubkey": OWNER}, {"pubkey": "Z"}]}},
          "meta": {"fee": 7000, "preBalances": [100_000, 0], "postBalances": [40_000, 0],
                   "preTokenBalances": [], "postTokenBalances": [
                       {"owner": OWNER, "mint": MINT, "uiTokenAmount": {"amount": "55"}},
                       {"owner": "Pool", "mint": MINT, "uiTokenAmount": {"amount": "999"}}]}}
    out = await ScriptedRPC(getTransaction=[tx]).transaction_outcome("SIG", OWNER)
    assert (out.fee_lamports, out.sol_delta_lamports, out.token_deltas) == (7000, -60_000, {MINT: 55})


def test_urls_are_redacted():
    assert redact_url("https://x.example/v2/KEY?api-key=K") == "https://x.example"


@pytest.mark.parametrize("env,expected", [
    ({}, jh.JUPITER_LITE),
    ({"JUPITER_API_URL": "https://quote-api.jup.ag/v6"}, jh.JUPITER_LITE),
    ({"JUPITER_API_KEY": "k"}, jh.JUPITER_MAIN),
])
def test_retired_jupiter_host_is_never_used(monkeypatch, env, expected):
    monkeypatch.setattr(jh, "_secret", lambda name: env.get(name))
    monkeypatch.delenv("JUPITER_API_URL", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    url, headers = jh.jupiter_endpoint()
    assert url == expected and bool(headers) == ("JUPITER_API_KEY" in env)


def test_all_key_formats_load_the_same_wallet():
    kp = Keypair()
    raw = bytes(kp)
    for text in (json.dumps(list(raw)), base58.b58encode(raw).decode(), raw.hex(),
                 base58.b58encode(raw[:32]).decode(), raw[:32].hex()):
        assert jh.load_keypair(text).pubkey() == kp.pubkey()


def unsigned_tx(payer: Pubkey) -> str:
    message = MessageV0.try_compile(payer, [transfer(TransferParams(
        from_pubkey=payer, to_pubkey=Pubkey.default(), lamports=1))], [], Hash.default())
    return base64.b64encode(bytes(VersionedTransaction(message, [NullSigner(payer)]))).decode()


def test_signature_verifies_and_foreign_payer_is_refused():
    kp = Keypair()
    helper = jh.JupiterHelper(private_key=json.dumps(list(bytes(kp))), rpc=ScriptedRPC())
    signed, signature = helper.sign_transaction(unsigned_tx(kp.pubkey()))
    tx = VersionedTransaction.from_bytes(base64.b64decode(signed))
    assert all(tx.verify_with_results()) and str(tx.signatures[0]) == signature
    with pytest.raises(ValueError):
        helper.sign_transaction(unsigned_tx(Keypair().pubkey()))


async def test_kill_switch_during_the_quote_stops_the_send(monkeypatch):
    kp = Keypair()
    helper = jh.JupiterHelper(private_key=json.dumps(list(bytes(kp))), rpc=ScriptedRPC())

    async def request(method, path, **_):
        return 200, ({"outAmount": "5"} if path == "/quote" else {"swapTransaction": unsigned_tx(kp.pubkey())})
    monkeypatch.setattr(helper, "_request", request)
    result = await helper.swap("A", "B", 1, 50, blocked=lambda: True)
    assert result.status == "blocked" and not helper.rpc.calls


def test_paper_costs_include_failed_transactions():
    assert PaperCosts(95_000, 0.0).network_lamports == 100_000
    assert PaperCosts(95_000, 0.5).network_lamports == 200_000


def test_rugcheck_report_ignores_pools_and_needs_real_data():
    report = parse_report("M", {
        "totalMarketLiquidity": 50_000.5, "totalHolders": 321, "score_normalised": 3,
        "knownAccounts": {"POOL": {"name": "x", "type": "AMM"}},
        "topHolders": [{"address": "a", "owner": "POOL", "pct": 60}, {"address": "b", "owner": "w", "pct": 4}],
        "risks": [{"name": "Copycat", "level": "warn"}, {"name": "Mintable", "level": "danger"}],
        "markets": [{"lp": {"lpLockedPct": 99.0}}]})
    assert report.liquidity_usd == 50_000.5 and report.holders == 321 and report.top_holder_pct == 4
    assert report.danger_risks == ["Mintable"] and report.lp_locked_pct == 99.0
    assert parse_report("M", {"error": "not found"}) is None


async def test_refused_jupiter_key_falls_back_to_the_keyless_host(monkeypatch):
    monkeypatch.setattr(jh, "_secret", lambda name: "stale-key")
    helper = jh.JupiterHelper(rpc=SolanaRPC(["http://rpc"]))
    seen = []

    class Reply:
        def __init__(self, status, body):
            self.status, self.body = status, body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def text(self):
            return json.dumps(self.body)

    class Session:
        closed = False

        def request(self, method, url, headers, **_):
            seen.append((url, dict(headers)))
            return Reply(401, {}) if headers else Reply(200, {"outAmount": "5"})

    async def no_wait(urgent=False):
        return None
    helper._session = Session()
    monkeypatch.setattr(helper.rate_limiter, "acquire", no_wait)
    quote = await helper.get_quote("a", "b", 1)
    assert quote == {"outAmount": "5"}
    assert seen[0][0].startswith(jh.JUPITER_MAIN) and seen[1] == (jh.JUPITER_LITE + "/quote", {})


async def test_rejection_by_a_second_node_after_a_lost_answer_is_not_a_failure():
    """The first node may have forwarded the transaction before it stopped answering."""
    class Rotating(ScriptedRPC):
        async def call(self, method, params):
            if method == "sendTransaction":
                self._index += 1
            return await super().call(method, params)
    rpc = Rotating(sendTransaction=[RpcError({"message": "node is behind"}), "s"], getBlockHeight=[10],
                   getSignatureStatuses=[status(None), LANDED])
    assert (await rpc.send_until_final("TX", "SIG", 100, poll_s=0))[0] == "confirmed"


async def test_signature_is_handed_over_before_the_swap_is_sent(monkeypatch):
    kp, order = Keypair(), []
    helper = jh.JupiterHelper(private_key=json.dumps(list(bytes(kp))), rpc=ScriptedRPC())

    async def quote(*a, **k):
        return {"outAmount": "1"}

    async def build(*a, **k):
        return {"swapTransaction": unsigned_tx(kp.pubkey()), "lastValidBlockHeight": 1}

    async def send(signed, signature, *a, **k):
        order.append(("sent", signature))
        return "unknown", ""

    async def remember(signature):
        order.append(("stored", signature))
    monkeypatch.setattr(helper, "get_quote", quote)
    monkeypatch.setattr(helper, "get_swap_transaction", build)
    monkeypatch.setattr(helper.rpc, "send_until_final", send)
    result = await helper.swap(MINT, "x", 1, 50, blocked=lambda: False, on_signed=remember)
    assert [step for step, _ in order] == ["stored", "sent"]
    assert {sig for _, sig in order} == {result.signature}
