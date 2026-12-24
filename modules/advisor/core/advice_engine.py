"""
AdviceEngine: one advice cycle every run_interval_minutes. ADVICE-ONLY.

A cycle analyses every (market, symbol, horizon) of the watchlists, plus the
discovery candidates when they are due, and for each result: adds the Kronos,
composite-signal and KAP overlays, applies the ML recalibration and the risk
gate, stores it in advisor_advice and may open a simulated position. After that
it marks and closes the open simulations and tells the operator what changed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections import Counter
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Type

from modules.advisor.core.analyzers.universes import expand_bist_universe, expand_fx_universe
from modules.advisor.core.base_analyzer import BaseAnalyzer
from modules.advisor.core.kap.kap_store import get_recent_classified_for_ticker
from modules.advisor.core.kronos_forecaster import KronosForecaster
from modules.advisor.core.models import (
    AdviceResult,
    DataSourceStatus,
    Horizon,
    Market,
    derive_channel,
)
from modules.advisor.core.portfolio_engine import AdvisorPortfolioEngine, can_simulate
from modules.advisor.core.risk_engine import AdvisorRiskEngine
from modules.advisor.core.signal_engine import compute_composite_signal

logger = logging.getLogger("advisor.advice_engine")


def json_safe(value: Any) -> Any:
    """A copy that PostgreSQL's jsonb accepts: no NaN, no numpy, no datetime."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalar
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


class AdviceEngine:
    """
    config      : live advisor_config dict; the application refreshes it in place.
    analyzers   : one analyzer per market.
    kronos, telegram, advisor_ml : optional.
    """

    def __init__(
        self,
        config: dict,
        analyzers: Dict[Market, BaseAnalyzer],
        portfolio: AdvisorPortfolioEngine,
        risk: AdvisorRiskEngine,
        kronos: Optional[KronosForecaster] = None,
        telegram=None,
        db_pool=None,
        advisor_ml=None,
    ):
        self.config = config
        self.analyzers = analyzers
        self.portfolio = portfolio
        self.risk = risk
        self.kronos = kronos
        self.telegram = telegram
        self.db_pool = db_pool
        self.advisor_ml = advisor_ml

        self._cycle_count = 0
        self._last_cycle_at: Optional[datetime] = None
        self._last_advice_at: Optional[datetime] = None
        self._rejects: Counter = Counter()
        self._demotions: Counter = Counter()
        self._last_ml_tick_date: Optional[str] = None
        self._last_retention_date: Optional[str] = None
        self._last_discovery_at: Optional[datetime] = None
        # Newest direction per (market, symbol, horizon). Only a change is news.
        self._directions: Optional[Dict[tuple, str]] = None

    # ------------------------------------------------------------------
    # Cycle
    # ------------------------------------------------------------------

    async def run_once(self) -> List[AdviceResult]:
        """Run one advice cycle. Returns the published advice."""
        self._cycle_count += 1
        self._last_cycle_at = datetime.now(timezone.utc)
        self._rejects.clear()
        self._demotions.clear()
        if self._directions is None:
            self._directions = await self._load_directions()

        markets = self._enabled_markets()
        horizons = self._enabled_horizons()
        watch_list = await asyncio.to_thread(self._load_watchlist)  # may call Fonoloji
        logger.info(
            "[advice] Cycle #%d: markets=%s symbols=%d horizons=%s", self._cycle_count,
            [m.value for m in markets], sum(len(watch_list.get(m, [])) for m in markets),
            [h.value for h in horizons])

        # Each channel (a market, 'gems' or 'kap') has its own cap on open sims.
        open_sims = Counter(await self.portfolio.count_open_sims_by_channel())
        published: List[AdviceResult] = []
        for market in markets:
            analyzer = self.analyzers.get(market)
            if analyzer is None:
                logger.warning("[advice] no analyzer for market=%s", market.value)
                continue
            for symbol in watch_list.get(market, []):
                for horizon in horizons:
                    result = await self._run_symbol(analyzer, symbol, horizon, open_sims)
                    if result is not None:
                        published.append(result)
        try:
            published.extend(await self._run_discovery_pass(horizons, open_sims, watch_list))
        except Exception as exc:
            logger.warning("[advice] discovery pass failed: %s", exc, exc_info=True)

        await self.portfolio.update_open_sims(self._price)
        await self._ml_learning_tick()
        await self._delete_old_advice()
        for analyzer in self.analyzers.values():
            flush = getattr(analyzer, "flush_failure_summary", None)
            if callable(flush):
                flush()

        for label, counter in (("publish-gate rejects", self._rejects),
                               ("sim-cap demotions (advice published, sim skipped)",
                                self._demotions)):
            if counter:
                logger.info("[advice] Cycle #%d %s: %s", self._cycle_count, label,
                            ", ".join(f"{k} x{n}" for k, n in sorted(counter.items())))
        logger.info("[advice] Cycle #%d complete: %d advice(s) published.",
                    self._cycle_count, len(published))
        await self._notify(published)
        return published

    async def _price(self, symbol: str, market: str) -> Optional[float]:
        analyzer = self.analyzers.get(Market(market))
        return await analyzer.current_price(symbol) if analyzer else None

    @staticmethod
    def _reject_category(reason: str) -> str:
        """Collapse a per-symbol reject reason into a stable aggregation key."""
        if reason.startswith("confidence="):
            return "below_min_confidence"
        if "blocked_symbols" in reason:
            return "blocked_symbol"
        return reason

    async def _run_symbol(
        self,
        analyzer: BaseAnalyzer,
        symbol: str,
        horizon: Horizon,
        open_sims: Counter,
        origin: str = "watchlist",
        discovery: Optional[dict] = None,
    ) -> Optional[AdviceResult]:
        """Analyse, gate, store and maybe simulate one (symbol, horizon)."""
        try:
            result = await analyzer.analyze(symbol, horizon)
        except Exception as exc:
            logger.error("[advice] %s failed for %s/%s: %s", type(analyzer).__name__,
                         symbol, horizon.value, exc, exc_info=True)
            return None
        result.extra["origin"] = origin
        if discovery:
            result.extra["discovery"] = discovery

        klines = result.extra.get("klines_df")
        if self.kronos and klines is not None \
                and result.data_source_status == DataSourceStatus.AVAILABLE:
            result.kronos_signal = await self.kronos.predict(klines)
        if klines is not None and len(klines) >= 20:
            result.extra["signal"] = compute_composite_signal(
                ohlcv_df=klines, market=result.market.value, config=self.config,
                kronos_signal=result.kronos_signal)
        if result.market == Market.BIST:
            await self._overlay_kap_context(result)
        self._apply_disagreement(result)
        self._apply_ml(result)

        channel = derive_channel(
            result.market, origin=origin,
            kap_driven=bool(result.extra.get("kap_driven", False)))
        # Discovery has its own confidence floor (default 0.0): trending symbols
        # are shown even when the signal is weak.
        floor = None
        if origin == "discovery":
            floor = self._float("advisor_discovery_min_confidence", 0.0)
        if not can_simulate(result):
            result.sim_enabled = False
        passes, reason = self.risk.should_publish(
            result, open_sims[channel], min_confidence_override=floor, channel=channel)
        if not passes:
            logger.debug("[advice] %s/%s rejected: %s", symbol, horizon.value, reason)
            self._rejects[self._reject_category(reason)] += 1
            return None
        if result.extra.get("sim_skipped_reason"):
            self._demotions[channel] += 1

        advice_id = await self._persist_advice(result, origin)
        self._last_advice_at = datetime.now(timezone.utc)
        if result.sim_enabled and advice_id is not None:
            result.extra["advice_id"] = advice_id
            if await self.portfolio.open_sim_position(result) is not None:
                open_sims[channel] += 1
        return result

    def _apply_disagreement(self, result: AdviceResult) -> None:
        """Two LLM providers reading the signal in opposite ways is doubt."""
        if not result.extra.get("providers_disagree"):
            return
        result.extra["confidence_pre_disagree"] = result.confidence
        result.confidence = max(
            self._float("levels_conf_floor", 0.05),
            result.confidence - self._float("levels_conf_disagree_penalty", 0.20))

    def _apply_ml(self, result: AdviceResult) -> None:
        if self.advisor_ml is None or not self._ml_enabled():
            return
        prediction = self.advisor_ml.predict({
            "market": result.market.value, "horizon": result.horizon.value,
            "direction": result.direction.value, "confidence": result.confidence,
            "kronos_signal": result.kronos_signal, "entry_low": result.entry_low,
            "entry_high": result.entry_high, "target_price": result.target_price,
            "stop_price": result.stop_price})
        if prediction is not None:
            result.confidence = prediction.ml_confidence
            result.extra["ml"] = {
                "win_prob": prediction.win_prob,
                "raw_confidence": prediction.raw_confidence,
                "version": prediction.model_version,
            }

    async def _persist_advice(self, result: AdviceResult, origin: str) -> Optional[int]:
        """Insert into advisor_advice. Returns the id, or None on failure."""
        if self.db_pool is None:
            return None
        extra = {k: v for k, v in result.extra.items() if k != "klines_df"}
        try:
            return await self.db_pool.fetchval(
                """
                INSERT INTO advisor_advice
                  (market, symbol, horizon, direction, entry_low, entry_high,
                   target_price, stop_price, confidence, rationale, model_id,
                   kronos_signal, data_source_status, sim_enabled,
                   sim_amount_usd, extra, origin)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17)
                RETURNING id
                """,
                result.market.value, result.symbol, result.horizon.value,
                result.direction.value, result.entry_low, result.entry_high,
                result.target_price, result.stop_price, result.confidence,
                result.rationale, result.model_id, result.kronos_signal,
                result.data_source_status.value, result.sim_enabled,
                result.sim_amount_usd, json.dumps(json_safe(extra)), origin)
        except Exception as exc:
            logger.error("[advice] could not store advice for %s: %s", result.symbol, exc)
            return None

    # ------------------------------------------------------------------
    # Notification
    # ------------------------------------------------------------------

    async def _load_directions(self) -> Dict[tuple, str]:
        """Newest stored directions, so a restart does not repeat old news."""
        if self.db_pool is None:
            return {}
        rows = await self.db_pool.fetch(
            """
            SELECT DISTINCT ON (market, symbol, horizon)
                   market, symbol, horizon, direction
            FROM advisor_advice
            WHERE created_at > NOW() - INTERVAL '7 days'
            ORDER BY market, symbol, horizon, created_at DESC
            """)
        return {(r["market"], r["symbol"], r["horizon"]): r["direction"] for r in rows}

    async def _notify(self, published: List[AdviceResult]) -> None:
        """Tell the operator about advice whose direction changed."""
        news = []
        for result in published:
            key = (result.market.value, result.symbol, result.horizon.value)
            before = self._directions.get(key, "neutral")
            self._directions[key] = result.direction.value
            if before != result.direction.value:
                news.append(result)
        if self.telegram is None:
            return
        try:
            await self.telegram.send_cycle(news, published)
        except Exception as exc:
            logger.warning("[advice] Telegram notification failed: %s", exc)

    # ------------------------------------------------------------------
    # KAP context
    # ------------------------------------------------------------------

    async def _overlay_kap_context(self, result: AdviceResult) -> None:
        """
        Attach recent KAP disclosure context to a BIST AdviceResult.

        ADVICE-ONLY context overlay. Looks up the most recent CLASSIFIED
        disclosures for this ticker within advisor_kap_lookback_days (default 7)
        and stores them in result.extra['kap_context'].

        IMPORTANT — this is CONTEXT for the operator. It does NOT flip the
        action and does NOT mutate the numeric confidence/score. base_polarity
        is a documented PRIOR, not a quantitative impact estimate (impact stats
        require months of forward-return accumulation in kap_returns).

        No-op if KAP is disabled, db_pool is None, or no classified disclosures
        exist for the ticker. Fail-soft: any error is caught and logged at DEBUG.
        """
        if self.db_pool is None or str(self.config.get("advisor_kap_enabled", "false")).lower() != "true":
            return
        try:
            lookback_days = int(self._float("advisor_kap_lookback_days", 7))
            rows = await get_recent_classified_for_ticker(
                self.db_pool, result.symbol, lookback_days=lookback_days, limit=5
            )
            if not rows:
                return

            disclosures = []
            for r in rows:
                disclosed_at = r.get("disclosed_at")
                disclosures.append({
                    "event_type":       r.get("event_type"),
                    "base_polarity":    r.get("base_polarity"),
                    "classifier_stage": r.get("classifier_stage"),
                    "confidence":       float(r["confidence"]) if r.get("confidence") is not None else None,
                    "subject":          (r.get("subject") or "")[:200],
                    "disclosed_at":     disclosed_at.isoformat() if disclosed_at else None,
                    "url":              r.get("url") or "",
                })

            result.extra["kap_context"] = {
                "lookback_days": lookback_days,
                "count": len(disclosures),
                "disclosures": disclosures,
                "disclaimer": (
                    "KAP base_polarity is a documented PRIOR, NOT a price "
                    "prediction or market-impact score. Context only — the "
                    "advice action and confidence were NOT modified by KAP."
                ),
            }
            logger.debug(
                "[advice] KAP context overlay for %s: %d recent disclosure(s)",
                result.symbol, len(disclosures),
            )
        except Exception as exc:
            logger.debug(
                "[advice] _overlay_kap_context failed for %s: %s",
                result.symbol, exc,
            )

    # ------------------------------------------------------------------
    # Discovery ("New Gems") pass
    # ------------------------------------------------------------------

    async def _run_discovery_pass(
        self,
        horizons: List[Horizon],
        open_sims: Counter,
        watch_list: Dict[Market, List[str]],
    ) -> List[AdviceResult]:
        """
        Advice on trending symbols outside the watchlists, every
        advisor_discovery_refresh_hours (off unless advisor_discovery_enabled).
        All its simulations share the 'gems' channel. Only the first
        advisor_discovery_llm_max candidates get a paid LLM rationale.
        """
        if str(self.config.get("advisor_discovery_enabled", "false")).lower() != "true" \
                or not self._discovery_due():
            return []
        from modules.advisor.core.discovery import discover_candidates

        llm_left = int(self._float("advisor_discovery_llm_max", 0))
        blocklist = self._list("blocked_symbols")
        open_symbols: Dict[Market, List[str]] = {}
        for sim in await self.portfolio.list_open_sims():
            open_symbols.setdefault(sim.market, []).append(sim.symbol)
        rule_based = {**self.config, "_advisor_force_rule_based": "true"}

        published: List[AdviceResult] = []
        for market in self._parse(Market, "advisor_discovery_markets", "crypto,us_equities,bist"):
            analyzer = self.analyzers.get(market)
            if analyzer is None:
                continue
            candidates = await discover_candidates(
                market.value, self.config, watchlist=watch_list.get(market, []),
                open_sims=open_symbols.get(market, []), blocklist=blocklist)
            logger.info("[discovery] %s: %d new candidate(s): %s", market.value,
                        len(candidates), ", ".join(c.symbol for c in candidates))
            for candidate in candidates:
                details = {
                    "score": candidate.score, "source": candidate.source,
                    "change_pct_24h": candidate.change_pct_24h,
                    "quote_volume": candidate.quote_volume,
                }
                analyzer.config = self.config if llm_left > 0 else rule_based
                llm_left -= 1
                try:
                    for horizon in horizons:
                        result = await self._run_symbol(
                            analyzer, candidate.symbol, horizon, open_sims,
                            origin="discovery", discovery=details)
                        if result is not None:
                            published.append(result)
                finally:
                    analyzer.config = self.config
        await self._mark_discovery_ran()
        logger.info("[discovery] pass complete: %d advice(s) published.", len(published))
        return published

    def _discovery_due(self) -> bool:
        """True if the discovery cadence window has elapsed since last run."""
        refresh_hours = self._float("advisor_discovery_refresh_hours", 12.0)
        if refresh_hours <= 0:
            return True  # 0 = run every cycle (not recommended)

        last = self._last_discovery_at
        if last is None:
            # Seed from the persisted config row so a restart respects cadence.
            last = self._parse_iso(self.config.get("advisor_discovery_last_run_at", ""))
            self._last_discovery_at = last
        if last is None:
            return True
        elapsed_h = (datetime.now(timezone.utc) - last).total_seconds() / 3600.0
        return elapsed_h >= refresh_hours

    async def _mark_discovery_ran(self) -> None:
        """Persist the discovery last-run timestamp (in-memory + best-effort DB)."""
        now = datetime.now(timezone.utc)
        self._last_discovery_at = now
        if self.db_pool is None:
            return
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE config_settings
                       SET value = $1, updated_at = NOW()
                     WHERE config_type = 'advisor_config'
                       AND key = 'advisor_discovery_last_run_at'
                    """,
                    now.isoformat(),
                )
        except Exception as exc:
            logger.debug("[discovery] last-run persist failed (soft): %s", exc)

    @staticmethod
    def _parse_iso(raw) -> Optional[datetime]:
        """Parse an ISO-8601 timestamp; tz-aware UTC. None on any failure."""
        if not raw:
            return None
        try:
            dt = datetime.fromisoformat(str(raw))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except (ValueError, TypeError):
            return None

    # ------------------------------------------------------------------
    # Daily jobs
    # ------------------------------------------------------------------

    def _ml_enabled(self) -> bool:
        return str(self.config.get("advisor_ml_enabled", "false")).lower() == "true"

    async def _ml_learning_tick(self) -> None:
        """Let the ML model retrain, at most once a day."""
        today = datetime.now(timezone.utc).date().isoformat()
        if self.advisor_ml is None or not self._ml_enabled() \
                or self._last_ml_tick_date == today:
            return
        self._last_ml_tick_date = today
        try:
            await self.advisor_ml.run_daily_tick(db_pool=self.db_pool)
        except Exception as exc:
            logger.warning("[advice] ML daily tick error: %s", exc, exc_info=True)

    async def _delete_old_advice(self) -> None:
        """Daily: drop advice older than advisor_advice_retention_days that no
        simulation refers to. 0 keeps everything."""
        today = datetime.now(timezone.utc).date().isoformat()
        days = int(self._float("advisor_advice_retention_days", 90))
        if self.db_pool is None or days <= 0 or self._last_retention_date == today:
            return
        self._last_retention_date = today
        try:
            status = await self.db_pool.execute(
                """
                DELETE FROM advisor_advice a
                WHERE a.created_at < NOW() - make_interval(days => $1)
                  AND a.operator_notes IS NULL
                  AND NOT EXISTS (SELECT 1 FROM advisor_sim_positions s
                                  WHERE s.advice_id = a.id)
                """, days)
            logger.info("[advice] advice older than %d days removed: %s", days, status)
        except Exception as exc:
            logger.warning("[advice] could not remove old advice: %s", exc)

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def _float(self, key: str, default: float) -> float:
        try:
            value = float(self.config.get(key, default))
        except (TypeError, ValueError):
            return default
        return value if math.isfinite(value) else default

    def _list(self, key: str, default: str = "") -> List[str]:
        items = str(self.config.get(key, default) or "").split(",")
        return list(dict.fromkeys(i.strip() for i in items if i.strip()))

    def _parse(self, enum: Type, key: str, default: str) -> list:
        """Comma-separated enum values. A typo is reported and skipped."""
        out = []
        for item in self._list(key, default):
            try:
                out.append(enum(item.lower()))
            except ValueError:
                logger.warning("[advice] %s: unknown value %r ignored", key, item)
        return out

    def _enabled_markets(self) -> List[Market]:
        return self._parse(Market, "enabled_markets", "crypto,us_equities")

    def _enabled_horizons(self) -> List[Horizon]:
        return self._parse(Horizon, "enabled_horizons", "short,mid,long")

    def _load_watchlist(self) -> Dict[Market, List[str]]:
        """Watchlist per market. BIST and FX lists grow into a universe when
        advisor_bist_universe / advisor_fx_universe selects one."""
        out: Dict[Market, List[str]] = {}
        for market in Market:
            symbols = self._list(f"watchlist_{market.value}")
            expand = {Market.BIST: expand_bist_universe, Market.FX: expand_fx_universe}.get(market)
            if expand:
                try:
                    symbols = expand(self.config, symbols) or symbols
                except Exception as exc:
                    logger.warning("[advice] %s universe expansion failed, using the "
                                   "watchlist: %s", market.value, exc)
            if symbols:
                out[market] = symbols
        return out

    def get_diagnostics(self) -> dict:
        def iso(moment: Optional[datetime]) -> Optional[str]:
            return moment.isoformat() if moment else None

        return {
            "cycle_count": self._cycle_count,
            "last_cycle_at": iso(self._last_cycle_at),
            "last_advice_at": iso(self._last_advice_at),
            "registered_markets": [m.value for m in self.analyzers],
            "kronos_health": self.kronos.health() if self.kronos else None,
            "ml_enabled": self._ml_enabled(),
            "ml_health": self.advisor_ml.health() if self.advisor_ml else None,
            "ml_last_tick_date": self._last_ml_tick_date,
            "discovery_enabled":
                str(self.config.get("advisor_discovery_enabled", "false")).lower() == "true",
            "discovery_last_run_at": iso(self._last_discovery_at),
        }
