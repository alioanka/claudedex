"""TREASURY engine — observe → reconcile → alert → persist. Phase 1 OBSERVE-ONLY.

One tick, per observed wallet (public addresses only, never keys):
  1. Resolve an RPC URL via the shared pool_engine (report success/failure/429).
  2. Read native balance + configured key-token balances (read-only RPC).
  3. Reconcile against the trade ledgers (open LIVE positions per chain).
  4. Evaluate alert conditions (gas_low / hot_wallet_high / reconcile_drift /
     ledger_unbacked) and log them to the module error log.
  5. Persist one treasury_snapshots row per wallet.

NEVER signs, NEVER transfers, NEVER writes logs/.killswitch or pause flags.
Fail-soft everywhere: an RPC/ledger error skips that chain/table, tick continues.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

from modules.orchestrator_ai.core.orchestrator_engine import _MODULE_QUERIES
from modules.treasury.core import balance_reader as br
from security.redaction import redact_secrets

logger = logging.getLogger("treasury")

_KILLSWITCH = Path("logs") / ".killswitch"
_PAUSE_FLAG = Path("logs") / ".pause_treasury"

_NATIVE_SYMBOL = {
    "ethereum": "ETH", "arbitrum": "ETH", "base": "ETH", "bsc": "BNB",
    "polygon": "POL", "avalanche": "AVAX", "fantom": "FTM",
    "cronos": "CRO", "pulsechain": "PLS", "monad": "MON", "solana": "SOL",
}

# Where each engine keeps its open positions on an on-chain wallet. Paper
# positions never touch the wallet, so only live ones are reconciled. Futures
# and ai trade on exchanges; arbitrage is atomic and holds nothing.
_OPEN_LIVE = {
    module: (_MODULE_QUERIES[module]["table"], usd_col, "chain = $1 AND status = 'open' AND NOT "
             + _MODULE_QUERIES[module]["sim_expr"])
    for module, usd_col in (("dex", "usd_value"), ("sniper", "entry_usd"),
                            ("copy_trading", "entry_usd"))
}
_OPEN_LIVE["solana"] = ("solana_positions", "entry_usd", "$1 = 'solana' AND NOT is_simulated")


# ───────────────────────────── config ──────────────────────────────────────

async def load_treasury_config(pool) -> dict:
    """config_type='treasury' rows -> typed dict. Fail-soft to {}."""
    out: dict = {}
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT key, value FROM config_settings WHERE config_type='treasury'"
            )
        for r in rows:
            v = r["value"]
            if isinstance(v, str):
                low = v.lower()
                if low in ("true", "false"):
                    v = low == "true"
                elif v.strip().startswith(("[", "{")):
                    try:
                        v = json.loads(v)
                    except (ValueError, TypeError):
                        pass
                else:
                    try:
                        v = float(v) if "." in v else int(v)
                    except ValueError:
                        pass
            out[r["key"]] = v
    except Exception as exc:
        logger.error("load_treasury_config fail-soft: %s", exc)
    return out


def _cfg_float(cfg: dict, key: str, default: float) -> float:
    try:
        return float(cfg.get(key, default))
    except (TypeError, ValueError):
        return default


def gas_floor_for(cfg: dict, chain: str) -> float:
    """Per-chain native low-water mark, falling back to gas_floor_default."""
    return _cfg_float(cfg, f"gas_floor_{chain}",
                      _cfg_float(cfg, "gas_floor_default", 0.005))


# ───────────────────────────── wallet discovery ─────────────────────────────

# One-shot WARNING keys so a broken/uninitialized secrets path is VISIBLE
# (the 20-day zero-snapshot outage hid behind a DEBUG line) without spamming
# every 5-minute tick.
_warned_derivations: set = set()


def _warn_once(key: str, msg: str, *args) -> None:
    if key in _warned_derivations:
        logger.debug(msg, *args)
        return
    _warned_derivations.add(key)
    logger.warning(msg, *args)


def _derive_evm_address() -> Optional[str]:
    """Public EVM address DERIVED from the secrets-managed PRIVATE_KEY. Reads the
    key only to compute its public address — never signs, never persists it.
    Fail-soft -> None."""
    try:
        from security.secrets_manager import secrets
        pk = (secrets.get('PRIVATE_KEY') or '').strip()
        if not pk or pk.lower().startswith('your'):
            _warn_once('evm_pk_missing',
                       "PRIVATE_KEY not resolvable via secrets manager — evm "
                       "wallet falls back to env WALLET_ADDRESS (fail-soft)")
            return None
        from eth_account import Account
        return Account.from_key(pk).address
    except Exception as exc:
        _warn_once('evm_derive_failed',
                   "EVM address derivation failed (fail-soft; env "
                   "WALLET_ADDRESS fallback): %s", exc)
        return None


def _solana_pubkey_from_secret(raw: str) -> Optional[str]:
    """Derive a Solana pubkey string from a secret in base58 or JSON-array form."""
    raw = (raw or '').strip()
    if not raw or raw.lower().startswith('your'):
        return None
    from solders.keypair import Keypair
    if raw.startswith('['):
        kp = Keypair.from_bytes(bytes(json.loads(raw)))
    else:
        import base58
        kp = Keypair.from_bytes(base58.b58decode(raw))
    return str(kp.pubkey())


def _derive_solana_address(secret_key_name: str) -> Optional[str]:
    """Public Solana address DERIVED from a secrets-managed private key. Fail-soft."""
    try:
        from security.secrets_manager import secrets
        addr = _solana_pubkey_from_secret(secrets.get(secret_key_name) or '')
        if addr is None:
            _warn_once(f'{secret_key_name}_missing',
                       "%s not resolvable via secrets manager — solana wallet "
                       "falls back to its env address (fail-soft)",
                       secret_key_name)
        return addr
    except Exception as exc:
        _warn_once(f'{secret_key_name}_derive_failed',
                   "Solana address derivation (%s) failed (fail-soft; env "
                   "address fallback): %s", secret_key_name, exc)
        return None


def discover_wallets(cfg: dict) -> List[dict]:
    """Wallet PUBLIC addresses are DERIVED from the secrets-managed private keys
    (PRIVATE_KEY / SOLANA_PRIVATE_KEY / SOLANA_MODULE_PRIVATE_KEY) so the observed
    address can never drift from the actual signer. The key is read ONLY to
    compute its public address — this module never signs, never transfers, never
    persists the key. A stored env address is used ONLY as a fallback when the PK
    is unavailable (fresh install / key not yet loaded). + cfg extra_wallets."""
    wallets: List[dict] = []
    chains = cfg.get("evm_chains", "ethereum,arbitrum,base")
    if isinstance(chains, str):
        chains = [c.strip().lower() for c in chains.split(",") if c.strip()]

    # EVM: derive from PRIVATE_KEY; env WALLET_ADDRESS is fallback only.
    evm_addr = _derive_evm_address()
    if not evm_addr:
        fb = (os.getenv("WALLET_ADDRESS") or "").strip()
        if fb.startswith("0x") and len(fb) == 42 and not fb.lower().startswith("your"):
            evm_addr = fb
    if evm_addr:
        for chain in chains:
            wallets.append({"group": "evm", "chain": chain, "address": evm_addr})

    # Solana: derive from each private key; env address is fallback only.
    for group, secret_name, env_var in (
        ("dex_solana", "SOLANA_PRIVATE_KEY", "SOLANA_WALLET"),
        ("solana_module", "SOLANA_MODULE_PRIVATE_KEY", "SOLANA_MODULE_WALLET"),
    ):
        addr = _derive_solana_address(secret_name)
        if not addr:
            fb = (os.getenv(env_var) or "").strip()
            if fb and not fb.lower().startswith("your") and 32 <= len(fb) <= 44:
                addr = fb
        if addr:
            wallets.append({"group": group, "chain": "solana", "address": addr})

    extra = cfg.get("extra_wallets", [])
    if isinstance(extra, list):
        for w in extra:
            if isinstance(w, dict) and w.get("chain") and w.get("address"):
                wallets.append({"group": w.get("label", "extra"),
                                "chain": str(w["chain"]).lower(),
                                "address": str(w["address"])})
    return wallets


# ───────────────────────────── ledger reconcile ─────────────────────────────

async def collect_ledger(conn, chain: str) -> dict:
    """Open live positions that should be backed by the wallet on one chain."""
    out = {"open_positions": 0, "exposure_usd": 0.0, "tables": {}}
    for module, (table, usd_col, where) in _OPEN_LIVE.items():
        try:
            row = await conn.fetchrow(
                f"SELECT COUNT(*) AS n, COALESCE(SUM({usd_col}), 0) AS usd "
                f"FROM {table} WHERE {where}", chain)
        except Exception as exc:
            logger.warning("cannot read open %s positions: %s", module, exc)
            continue
        if row["n"]:
            out["open_positions"] += row["n"]
            out["exposure_usd"] += float(row["usd"])
            out["tables"][module] = {"open": row["n"], "usd": round(float(row["usd"]), 2)}
    return out


# ───────────────────────────── balance reads ────────────────────────────────

def _provider_type(chain: str) -> str:
    return f"{chain.upper()}_RPC"


async def _read_wallet(session, rpc, rpc_url: str, wallet: dict,
                       cfg: dict) -> Optional[dict]:
    """Native + key-token balances for one wallet. None if native read failed."""
    chain, addr = wallet["chain"], wallet["address"]
    ptype = _provider_type(chain)
    started = time.monotonic()
    try:
        if chain == "solana":
            native = await br.solana_native_balance(session, rpc_url, addr)
        else:
            native = await br.evm_native_balance(session, rpc_url, addr)
        if rpc:
            ms = int((time.monotonic() - started) * 1000)
            await rpc.report_success(ptype, rpc_url, latency_ms=ms)
    except br.RateLimited as exc:
        if rpc:
            await rpc.report_rate_limit(ptype, rpc_url)
        logger.warning("RPC 429 on %s (%s): %s — chain skipped", chain, ptype, exc)
        return None
    except Exception as exc:
        # Client errors carry the RPC URL, and the URL carries the API key.
        error = redact_secrets(f"{type(exc).__name__}: {exc}")[:200]
        if rpc:
            await rpc.report_failure(ptype, rpc_url, error_type="network_error",
                                     error_message=error)
        logger.warning("balance read failed on %s (%s): %s — chain skipped",
                       chain, addr[:10], error)
        return None
    if native is None:
        return None

    tokens: Dict[str, float] = {}
    stable_usd: Optional[float] = 0.0  # None = unknown, which is not zero
    token_map = cfg.get("solana_tokens" if chain == "solana" else "evm_tokens", {})
    token_list = token_map.get(chain, []) if isinstance(token_map, dict) else []
    for t in token_list:
        try:
            if chain == "solana":
                bal = await br.solana_token_balance(session, rpc_url, addr, t["mint"])
            else:
                bal = await br.evm_erc20_balance(
                    session, rpc_url, t["address"], addr, int(t.get("decimals", 18)))
            if bal is None:
                raise ValueError("no balance in the response")
            tokens[t["symbol"]] = bal
            if t.get("stable") and stable_usd is not None:
                stable_usd += bal
        except Exception as exc:
            if t.get("stable"):
                stable_usd = None
            logger.warning("%s balance on %s unknown: %s", t.get("symbol"), chain,
                           redact_secrets(f"{type(exc).__name__}: {exc}")[:200])
    return {"native": native, "tokens": tokens, "stable_usd": stable_usd}


# ───────────────────────────── alert rules ──────────────────────────────────

def evaluate_alerts(wallet: dict, balances: dict, ledger: dict,
                    prev_stable_usd: Optional[float], cfg: dict) -> List[dict]:
    """Pure rule evaluation -> [{type, severity, message}]. No side effects."""
    alerts: List[dict] = []
    chain, addr = wallet["chain"], wallet["address"]
    native = balances["native"]
    floor = gas_floor_for(cfg, chain)
    sym = _NATIVE_SYMBOL.get(chain, "NATIVE")
    open_live = ledger["open_positions"]
    stable = balances["stable_usd"]

    if native < floor:
        sev = "error" if open_live > 0 else "warning"
        msg = (f"GAS_LOW {chain} {addr}: {native:.6f} {sym} < floor {floor:.6f}"
               + (f" with {open_live} open LIVE positions — exits at risk of "
                  f"gas starvation" if open_live > 0 else ""))
        alerts.append({"type": "gas_low", "severity": sev, "message": msg})

    ceiling = _cfg_float(cfg, "hot_wallet_ceiling_usd", 1000.0)
    if stable is not None and stable > ceiling:
        alerts.append({
            "type": "hot_wallet_high", "severity": "warning",
            "message": (f"HOT_WALLET_HIGH {chain} {addr}: "
                        f"{stable:.2f} USD in stables > ceiling "
                        f"{ceiling:.2f} — unswept profit sitting as hot-wallet risk"),
        })

    drift = _cfg_float(cfg, "reconcile_drift_usd", 250.0)
    if None not in (stable, prev_stable_usd) and abs(stable - prev_stable_usd) > drift:
        alerts.append({
            "type": "reconcile_drift", "severity": "warning",
            "message": (f"RECONCILE_DRIFT {chain} {addr}: stable balance moved "
                        f"{stable - prev_stable_usd:+.2f} USD since "
                        f"last snapshot (threshold {drift:.2f}) — reconcile vs ledgers"),
        })

    dust = _cfg_float(cfg, "native_dust", 0.0005)
    if open_live > 0 and native <= dust and stable is not None and stable <= 1.0:
        alerts.append({
            "type": "ledger_unbacked", "severity": "error",
            "message": (f"LEDGER_UNBACKED {chain} {addr}: ledgers imply "
                        f"{open_live} open LIVE positions "
                        f"({ledger['exposure_usd']:.2f} USD) but wallet is "
                        f"empty — ledger/on-chain mismatch"),
        })
    return alerts


# ───────────────────────────── persistence ──────────────────────────────────

async def _prev_stable_usd(conn, chain: str, address: str) -> Optional[float]:
    try:
        v = await conn.fetchval(
            "SELECT stable_usd FROM treasury_snapshots "
            "WHERE chain=$1 AND address=$2 AND stable_usd IS NOT NULL ORDER BY created_at DESC LIMIT 1",
            chain, address)
        return float(v) if v is not None else None
    except Exception:
        return None


async def _persist_snapshot(conn, wallet: dict, balances: dict,
                            ledger: dict, alerts: List[dict]) -> None:
    try:
        await conn.execute(
            "INSERT INTO treasury_snapshots "
            "(wallet_group, chain, address, native_balance, native_symbol, "
            " tokens, stable_usd, ledger_open_positions, ledger_exposure_usd, "
            " ledger_detail, alerts, created_at) "
            "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11, NOW())",
            wallet["group"], wallet["chain"], wallet["address"],
            float(balances["native"]),
            _NATIVE_SYMBOL.get(wallet["chain"], "NATIVE"),
            json.dumps(balances["tokens"], default=str),
            balances["stable_usd"],
            int(ledger["open_positions"]), float(ledger["exposure_usd"]),
            json.dumps(ledger["tables"], default=str),
            json.dumps(alerts, default=str),
        )
    except Exception as exc:
        logger.error("treasury_snapshots insert failed for %s/%s: %s",
                     wallet["chain"], wallet["address"][:10], exc)


# ───────────────────────────── tick + loop ──────────────────────────────────

async def run_tick(pool, cfg: dict) -> dict:
    """One observe cycle. Returns a summary dict for /status."""
    import aiohttp

    rpc = None
    try:
        from config.pool_engine import PoolEngine
        rpc = await PoolEngine.get_instance()
        if not rpc.initialized:
            await rpc.initialize(pool)
    except Exception as exc:
        logger.warning("pool_engine unavailable (tick degraded): %s", exc)
        rpc = None

    wallets = discover_wallets(cfg)
    summary: dict = {"wallets": len(wallets), "observed": 0,
                     "alerts": 0, "detail": {}}
    if not wallets:
        summary["note"] = ("no wallet address: neither a private key in the secrets manager "
                           "nor WALLET_ADDRESS / SOLANA_WALLET / SOLANA_MODULE_WALLET")
        _warn_once("no_wallets", "nothing to observe: %s", summary["note"])
        return summary

    ledger_cache: Dict[str, dict] = {}
    seen: Dict[tuple, dict] = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
        for wallet in wallets:
            chain = wallet["chain"]
            if (chain, wallet["address"]) in seen:
                continue  # two modules sharing one signer hold one balance
            rpc_url = None
            if rpc:
                try:
                    rpc_url = await rpc.get_endpoint(_provider_type(chain))
                except Exception as exc:
                    logger.warning("no endpoint for %s: %s", chain, redact_secrets(str(exc)))
            if not rpc_url:
                _warn_once(f"rpc:{chain}", "no RPC endpoint for %s — chain skipped", chain)
                continue
            balances = await _read_wallet(session, rpc, rpc_url, wallet, cfg)
            if balances is None:
                continue
            seen[chain, wallet["address"]] = balances

            async with pool.acquire() as conn:
                if chain not in ledger_cache:
                    ledger_cache[chain] = await collect_ledger(conn, chain)
                ledger = ledger_cache[chain]
                prev = await _prev_stable_usd(conn, chain, wallet["address"])
                alerts = evaluate_alerts(wallet, balances, ledger, prev, cfg)
                await _persist_snapshot(conn, wallet, balances, ledger, alerts)
            for a in alerts:
                _log_alert(chain, wallet["address"], a)
            summary["observed"] += 1
            summary["alerts"] += len(alerts)
            summary["detail"][f"{wallet['group']}:{chain}"] = {
                "native": round(balances["native"], 6),
                "stable_usd": balances["stable_usd"],
                "ledger_open": ledger["open_positions"],
                "alerts": [a["type"] for a in alerts],
            }
    return summary


_alert_logged_at: Dict[tuple, float] = {}


def _log_alert(chain: str, address: str, alert: dict) -> None:
    """A standing condition is logged once an hour, not on every tick."""
    key, now = (chain, address, alert["type"]), time.monotonic()
    if now - _alert_logged_at.get(key, -1e9) >= 3600:
        _alert_logged_at[key] = now
        log = logger.error if alert["severity"] == "error" else logger.warning
        log("TREASURY ALERT [%s] %s", alert["type"], alert["message"])


async def run_loop(pool, *, get_config=None) -> None:
    """Forever: load config, observe, sleep poll_interval_seconds."""
    cfg: dict = {}
    while True:
        try:
            if get_config:
                cfg = await get_config()
            if _KILLSWITCH.exists() or _PAUSE_FLAG.exists():
                logger.info("kill switch or pause is set: tick skipped")
            else:
                s = await run_tick(pool, cfg)
                logger.info("tick: observed=%d/%d wallets, alerts=%d",
                            s["observed"], s["wallets"], s["alerts"])
        except Exception as exc:
            logger.error("tick failed: %s", redact_secrets(str(exc)))
        await asyncio.sleep(int(_cfg_float(cfg, "poll_interval_seconds", 300)))


# ───────────────────────────── self-test (pure parts) ───────────────────────

if __name__ == "__main__":
    cfg = {"gas_floor_ethereum": 0.01, "gas_floor_default": 0.005,
           "hot_wallet_ceiling_usd": 1000.0, "reconcile_drift_usd": 250.0}
    w = {"group": "evm", "chain": "ethereum", "address": "0x" + "a" * 40}

    # gas low + open LIVE positions -> error severity
    a = evaluate_alerts(w, {"native": 0.001, "tokens": {}, "stable_usd": 0.0},
                        {"open_positions": 2, "exposure_usd": 50.0, "tables": {}},
                        None, cfg)
    assert [x["type"] for x in a] == ["gas_low"] and a[0]["severity"] == "error", a

    # healthy wallet -> no alerts
    a = evaluate_alerts(w, {"native": 0.5, "tokens": {}, "stable_usd": 100.0},
                        {"open_positions": 0, "exposure_usd": 0.0, "tables": {}},
                        100.0, cfg)
    assert a == [], a

    # unswept profit + drift
    a = evaluate_alerts(w, {"native": 0.5, "tokens": {}, "stable_usd": 1500.0},
                        {"open_positions": 0, "exposure_usd": 0.0, "tables": {}},
                        900.0, cfg)
    assert {x["type"] for x in a} == {"hot_wallet_high", "reconcile_drift"}, a

    # ledger says open LIVE but wallet empty -> unbacked (+ gas_low)
    a = evaluate_alerts(w, {"native": 0.0, "tokens": {}, "stable_usd": 0.0},
                        {"open_positions": 1, "exposure_usd": 80.0, "tables": {}},
                        None, cfg)
    assert {x["type"] for x in a} == {"gas_low", "ledger_unbacked"}, a

    # per-chain floor fallback
    assert gas_floor_for(cfg, "ethereum") == 0.01
    assert gas_floor_for(cfg, "base") == 0.005

    ws = discover_wallets({"extra_wallets": [
        {"chain": "Base", "address": "0x" + "b" * 40, "label": "cold"}]})
    assert any(x["group"] == "cold" and x["chain"] == "base" for x in ws), ws
    print("treasury_engine self-test OK")
