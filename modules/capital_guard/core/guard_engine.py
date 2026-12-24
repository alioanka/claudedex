"""Reads the live book, freezes and releases LIVE entries, stores edge verdicts."""
from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import asyncpg

from core.live_gate import clear_freeze, read_freeze, write_freeze
from modules.capital_guard.core import evidence
from modules.capital_guard.core.breaker import WINDOW, Anchors, Limits, measure, trips
from modules.capital_guard.core.sources import CLOSED, LiveBook, read_evidence, read_live_book

logger = logging.getLogger("capital_guard")

SOURCE = "capital_guard"
DEFAULTS: Dict[str, float] = {
    "breaker_enabled": True, "tick_interval_seconds": 30, "capital_base_usd": 400,
    "daily_loss_limit_usd": 0, "daily_loss_limit_pct": 5,
    "drawdown_7d_limit_usd": 0, "drawdown_7d_limit_pct": 10,
    "max_consecutive_losses": 8, "stale_alert_minutes": 10, "mark_max_age_minutes": 15,
    "edge_interval_minutes": 60, "edge_lookback_days": 90, "edge_min_trades": 50,
    "edge_min_trades_negative": 30, "edge_min_days": 14, "edge_min_profit_factor": 1.1,
    "bootstrap_resamples": 2000,
}
_POSITIVE = {"tick_interval_seconds", "edge_interval_minutes", "edge_lookback_days",
             "edge_min_trades", "edge_min_trades_negative", "bootstrap_resamples"}


def parse_config(rows: Dict[str, str]) -> Dict[str, Any]:
    """Defaults overlaid with the database. A nonsense value keeps its default."""
    cfg: Dict[str, Any] = dict(DEFAULTS)
    for key, raw in rows.items():
        if key.startswith("evidence_since_"):
            cfg[key] = raw
        elif key == "breaker_enabled":
            cfg[key] = raw.strip().lower() not in ("false", "0", "no", "off")
        elif key in DEFAULTS:
            try:
                value = float(raw)
                if not math.isfinite(value) or value < 0 or (key in _POSITIVE and value == 0):
                    raise ValueError
                cfg[key] = value
            except ValueError:
                logger.error("capital_guard.%s has the invalid value %r, using %s",
                             key, raw, DEFAULTS[key])
    if not cfg["capital_base_usd"] and cfg["breaker_enabled"]:
        logger.error("capital_guard.capital_base_usd is 0: only the USD limits work")
    return cfg


def _utc(value: Any) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class CapitalGuard:
    def __init__(self, pool: asyncpg.Pool, alert):
        """`alert(title, *lines)` is an awaitable that must not raise."""
        self.pool = pool
        self._alert = alert
        self.cfg: Dict[str, Any] = dict(DEFAULTS)
        self.anchors: Optional[Anchors] = None  # None until the state was loaded
        self.freeze: Optional[Dict[str, Any]] = None  # the freeze this module set
        self.healthy_at: Optional[datetime] = None
        self.started_at = datetime.now(timezone.utc)
        self.readings: Dict[str, Any] = {}
        self.verdicts: Dict[str, str] = {}
        self._warned: Dict[str, datetime] = {}

    # ---- loss breaker ---------------------------------------------------

    async def tick(self, now: Optional[datetime] = None) -> None:
        now = now or datetime.now(timezone.utc)
        async with self.pool.acquire() as conn:
            self.cfg = parse_config({r["key"]: r["value"] for r in await conn.fetch(
                "SELECT key, value FROM config_settings WHERE config_type = 'capital_guard'")})
            if self.anchors is None:
                await self._load_state(conn)
            book = await read_live_book(
                conn, now - WINDOW, now, timedelta(minutes=self.cfg["mark_max_age_minutes"]))
            await self._apply(conn, book, now)
            if not book.errors:
                self.healthy_at = now
            await conn.execute(
                "INSERT INTO capital_guard_state (id, updated_at, healthy_at, state) "
                "VALUES (1, $1, $2, $3::jsonb) ON CONFLICT (id) DO UPDATE SET "
                "updated_at = $1, healthy_at = $2, state = $3::jsonb", now, self.healthy_at,
                json.dumps({"anchors": self.anchors.to_json(), "freeze": self.freeze,
                            "readings": self.readings}))
        await self._report_blind_spots(book, now)

    async def _load_state(self, conn) -> None:
        row = await conn.fetchrow("SELECT healthy_at, state FROM capital_guard_state WHERE id = 1")
        state = json.loads(row["state"]) if row else {}
        self.healthy_at = row["healthy_at"] if row else None
        freeze, flag = state.get("freeze"), read_freeze()
        if freeze and flag is None:
            # Lost with the container or removed while nobody watched: only a
            # removal seen by a running guard counts as the operator's decision.
            logger.warning("restoring the freeze flag: %s", freeze["reason"])
            write_freeze(freeze)
        elif not freeze and flag and flag.get("source") == SOURCE:
            freeze = flag
        self.freeze = freeze
        self.anchors = Anchors.from_json(state.get("anchors") or {})

    async def _apply(self, conn, book: LiveBook, now: datetime) -> None:
        anchors = self.anchors
        anchors.roll(now, book.open_loss)
        if self.freeze and read_freeze() is None:
            reason, self.freeze = self.freeze["reason"], None
            anchors.clear(now, book.open_loss)
            await self._event(conn, "cleared_by_operator", reason)
            await self._say("LIVE entries released by the operator",
                            "The loss counters start again from zero.", f"Was: {reason}")
        over = self.freeze is not None and now >= (_utc(self.freeze.get("until")) or now)
        if over:
            anchors.streak_from = now

        readings = measure(book, anchors, now)
        limits = Limits.from_config(self.cfg)
        self.readings = {**asdict(readings), "daily_limit_usd": limits.daily_usd,
                         "drawdown_7d_limit_usd": limits.drawdown_usd,
                         "streak_limit": limits.streak, "open_loss_usd": round(book.open_loss, 2),
                         "open_live_positions": book.open_positions,
                         "unmarked_positions": book.unmarked, "unreadable": book.errors}
        hit = trips(readings, limits) if self.cfg["breaker_enabled"] else []
        if hit and (self.freeze is None or over):
            await self._freeze(conn, "; ".join(hit), now, extended=over)
        elif self.freeze and (over or not self.cfg["breaker_enabled"]):
            reason, self.freeze = self.freeze["reason"], None
            if (read_freeze() or {}).get("source") == SOURCE:  # not one the operator set
                clear_freeze()
            await self._event(conn, "released", reason)
            await self._say("LIVE entries are allowed again", f"Was frozen for: {reason}")

    async def _freeze(self, conn, reason: str, now: datetime, extended: bool) -> None:
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        info = {"source": SOURCE, "reason": reason, "frozen_at": now.isoformat(),
                "until": midnight.isoformat()}
        # A failed write raises: the check then counts as failed, healthy_at goes
        # stale and the live gate refuses entries on its own.
        existing = read_freeze()
        if existing is None or existing.get("source") == SOURCE:
            write_freeze(info)  # else keep the operator's own flag: we must not release that one
        self.freeze = info
        await self._event(conn, "frozen", reason)
        await self._say(
            "LIVE ENTRIES STILL FROZEN" if extended else "LIVE ENTRIES FROZEN", reason,
            f"Until {midnight:%Y-%m-%d %H:%M} UTC at least. Open positions keep being managed "
            "and can be closed. Delete logs/.entries_frozen to release earlier.")

    async def _event(self, conn, kind: str, reason: str) -> None:
        await conn.execute(
            "INSERT INTO capital_guard_events (kind, reason, details) VALUES ($1, $2, $3::jsonb)",
            kind, reason, json.dumps(self.readings))

    # ---- alerts ---------------------------------------------------------

    async def _say(self, title: str, *lines: str) -> None:
        logger.warning("%s: %s", title, " ".join(lines))
        await self._alert(title, *lines)

    async def _warn(self, key: str, every: timedelta, title: str, *lines: str) -> None:
        now = datetime.now(timezone.utc)
        if now - self._warned.get(key, now - every) >= every:
            self._warned[key] = now
            await self._say(title, *lines)

    async def _report_blind_spots(self, book: LiveBook, now: datetime) -> None:
        if book.errors:
            logger.error("live results unreadable: %s", book.errors)
        if book.unmarked:
            detail = ", ".join(f"{m} ({n})" for m, n in sorted(book.unmarked.items()))
            await self._warn(f"unmarked:{sorted(book.unmarked)}", timedelta(hours=6),
                             "Real positions without a current valuation", detail,
                             "Their losses count only once they are closed.")
        await self.check_stale(now)

    def is_stale(self, now: Optional[datetime] = None) -> bool:
        now = now or datetime.now(timezone.utc)
        return now - max(filter(None, (self.healthy_at, self.started_at))) > timedelta(
            minutes=self.cfg["stale_alert_minutes"])

    async def check_stale(self, now: Optional[datetime] = None) -> None:
        if self.is_stale(now):
            await self._warn("stale", timedelta(hours=1), "CAPITAL GUARD IS BLIND",
                             f"No complete loss check since {self.healthy_at or 'the start'}.",
                             "LIVE entries are refused until it works again.")

    # ---- edge verdicts --------------------------------------------------

    async def assess_all(self, now: Optional[datetime] = None) -> None:
        now = now or datetime.now(timezone.utc)
        for module in CLOSED:
            try:
                await self._assess(module, now)
            except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError) as e:
                # The old verdict stays and goes out of date by itself.
                logger.error("edge evidence of %s not updated: %s", module, e)

    async def _assess(self, module: str, now: datetime) -> None:
        since = now - timedelta(days=self.cfg["edge_lookback_days"])
        restart = self.cfg.get(f"evidence_since_{module}")
        if restart:
            start = _utc(restart)
            if start is None:
                logger.error("capital_guard.evidence_since_%s is not a date: %r", module, restart)
            else:
                since = max(since, start)
        async with self.pool.acquire() as conn:
            trades = await read_evidence(conn, module, since) or []
            ev = await asyncio.to_thread(evidence.assess, trades, self.cfg)
            previous = await conn.fetchval(
                "SELECT verdict FROM edge_verdicts WHERE module = $1 "
                "ORDER BY computed_at DESC LIMIT 1", module)
            await conn.execute(
                """
                INSERT INTO edge_verdicts (
                    module, day, verdict, basis, n, n_live, expectancy_usd, ci_low, ci_high,
                    profit_factor, max_drawdown_usd, psr, first_trade_at, last_trade_at,
                    evidence_since, reasons, computed_at)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17)
                ON CONFLICT (module, day) DO UPDATE SET
                    verdict=EXCLUDED.verdict, basis=EXCLUDED.basis, n=EXCLUDED.n,
                    n_live=EXCLUDED.n_live, expectancy_usd=EXCLUDED.expectancy_usd,
                    ci_low=EXCLUDED.ci_low, ci_high=EXCLUDED.ci_high,
                    profit_factor=EXCLUDED.profit_factor,
                    max_drawdown_usd=EXCLUDED.max_drawdown_usd, psr=EXCLUDED.psr,
                    first_trade_at=EXCLUDED.first_trade_at, last_trade_at=EXCLUDED.last_trade_at,
                    evidence_since=EXCLUDED.evidence_since, reasons=EXCLUDED.reasons,
                    computed_at=EXCLUDED.computed_at
                """, module, now.date(), ev.verdict, ev.basis, ev.n, ev.n_live, ev.expectancy_usd,
                ev.ci_low, ev.ci_high, ev.profit_factor, ev.max_drawdown_usd, ev.psr,
                ev.first_at, ev.last_at, since, "; ".join(ev.reasons), now)
        self.verdicts[module] = ev.verdict
        if ev.verdict != previous:
            line = f"{ev.n} trades ({ev.n_live} real)"
            if ev.ci_low is not None:
                line += (f", ${ev.expectancy_usd:+.3f} per trade, "
                         f"95% interval ${ev.ci_low:+.3f} to ${ev.ci_high:+.3f}")
            title = f"Edge verdict {module}: {previous or 'none'} -> {ev.verdict}"
            if previous is None and ev.verdict == evidence.INCONCLUSIVE:
                logger.info("%s: %s", title, line)
            else:
                await self._say(title, line)

    # ---- loops ----------------------------------------------------------

    async def run(self) -> None:
        await asyncio.gather(self._breaker_loop(), self._edge_loop())

    async def _breaker_loop(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception as e:
                logger.error("loss check failed: %s: %s", type(e).__name__, e)
                await self.check_stale()
            await asyncio.sleep(self.cfg["tick_interval_seconds"])

    async def _edge_loop(self) -> None:
        while True:
            try:
                await self.assess_all()
                logger.info("edge verdicts: %s", self.verdicts)
            except Exception:
                logger.exception("edge evaluation failed")
            await asyncio.sleep(self.cfg["edge_interval_minutes"] * 60)

    def status(self) -> Dict[str, Any]:
        return {"frozen": read_freeze(), "healthy_at": self.healthy_at and
                self.healthy_at.isoformat(), "stale": self.is_stale(),
                "breaker_enabled": self.cfg["breaker_enabled"], "readings": self.readings,
                "verdicts": self.verdicts}
