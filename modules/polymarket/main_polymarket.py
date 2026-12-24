#!/usr/bin/env python3
"""
Polymarket Module — prediction-market entry point (shadow-first).

Data source: Gamma REST API (read-only, free, no key, no on-chain risk).
Strategies: YES+NO and multi-outcome arbitrage on live CLOB asks, plus
event-momentum advice, all shadow-recorded to polymarket_signals / polymarket_trades
(is_simulated=true). LIVE CLOB execution is OFF by default and gated:
shadow_mode=false AND live_execution_enabled=true AND not should_skip_live
AND the built-in Polymarket risk gate (per-market/total exposure caps,
max open markets) — see modules/polymarket/executor.py.

Launched by main.py when POLYMARKET_MODULE_ENABLED=true (default false).
Health server: http://0.0.0.0:8089 (env override: POLYMARKET_HEALTH_PORT).
Config: DB-backed config_type='polymarket_config' (migration 101).
Kill switches: logs/.killswitch (global), logs/.pause_polymarket (per-module).
"""
import asyncio
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dotenv import load_dotenv  # noqa: E402
load_dotenv()

from aiohttp import web  # noqa: E402

# Setup logging
log_dir = Path("logs/polymarket")
log_dir.mkdir(parents=True, exist_ok=True)
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

logger = logging.getLogger("PolymarketModule")
logger.setLevel(logging.INFO)
main_handler = RotatingFileHandler(log_dir / 'polymarket.log', maxBytes=10*1024*1024, backupCount=5)
main_handler.setFormatter(log_formatter)
logger.addHandler(main_handler)
error_handler = RotatingFileHandler(log_dir / 'polymarket_errors.log', maxBytes=5*1024*1024, backupCount=3)
error_handler.setFormatter(log_formatter)
error_handler.setLevel(logging.ERROR)
logger.addHandler(error_handler)
console = logging.StreamHandler()
console.setFormatter(log_formatter)
logger.addHandler(console)
# Sub-loggers are children of "PolymarketModule" — records propagate to the
# parent's handlers automatically. Attaching the same handlers again wrote
# every sub-logger line TWICE (wave-F5 BUG-6); level-only setup is enough.
for sub in ("PolymarketModule.Gamma", "PolymarketModule.Executor"):
    logging.getLogger(sub).setLevel(logging.INFO)

from modules.polymarket.gamma_client import (  # noqa: E402
    DEFAULT_CLOB_BASE_URL, DEFAULT_GAMMA_BASE_URL, GammaClient, final_yes_price)
from modules.polymarket.pricing import Fee, net_direction_return, settle_legs  # noqa: E402
from modules.polymarket.strategies import (  # noqa: E402
    arb_candidates, detect_neg_risk_baskets, detect_risk_free_arb, parse_iso_ts,
    score_momentum)
from modules.polymarket.executor import PolymarketExecutor  # noqa: E402

# Forward-outcome horizons (label -> seconds). A horizon is marked from a price
# observed inside [horizon, horizon + tolerance], or from the market's payout if
# it resolved by then. Otherwise it stays NULL: a later price is not its price.
OUTCOME_HORIZONS = (("1h", 3600), ("6h", 21600), ("24h", 86400))
OUTCOME_TOLERANCE_S = 900
SETTLE_INTERVAL_S = 3600


async def load_config(db_pool) -> dict:
    """Load config_type='polymarket_config' rows (mirrors arbitrage loader)."""
    settings = {}
    if not db_pool:
        return settings
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT key, value FROM config_settings WHERE config_type = 'polymarket_config'"
            )
        for row in rows:
            val = row['value']
            if isinstance(val, str):
                low = val.lower()
                if low in ('true', 'false'):
                    val = low == 'true'
                else:
                    try:
                        val = float(val) if '.' in val else int(val)
                    except ValueError:
                        pass
            settings[row['key']] = val
    except Exception as e:
        logger.error(f"Failed to load polymarket settings from DB: {e}")
    return settings


class PolymarketEngine:
    """Poll Gamma -> run shadow strategies -> record signals/simulated trades."""

    def __init__(self, db_pool, config: dict, module_dry_run: bool):
        self.db_pool = db_pool
        self.config = config
        self.module_dry_run = module_dry_run
        self.gamma = GammaClient(
            str(config.get('gamma_base_url', DEFAULT_GAMMA_BASE_URL)),
            clob_base_url=str(config.get('clob_base_url', DEFAULT_CLOB_BASE_URL)),
            max_requests_per_minute=int(config.get('gamma_max_requests_per_minute', 30)),
        )
        self.executor = PolymarketExecutor(db_pool, config)
        self.running = False
        self._prev_yes_prices: dict = {}
        self._prev_seen_at = None
        self._last_recorded: dict = {}  # (signal_type, market_id) -> monotonic ts
        # market_id -> (direction, monotonic ts) of the last RECORDED momentum
        # signal; a direction flip inside the cooldown window is suppressed
        # (wave-F5: in-play books flip YES/NO within minutes — that is noise).
        self._last_momentum_dir: dict = {}
        self._last_snapshot_prune = 0.0
        self._last_settle = float('-inf')
        self.stats = {
            'cycles': 0, 'markets_seen': 0, 'arb_signals': 0,
            'momentum_signals': 0, 'snapshots_last_cycle': 0,
            'outcomes_marked': 0, 'trades_settled': 0,
            'best_pair_edge_bps': None, 'best_basket_edge_bps': None,
            'last_cycle_at': None, 'last_error': None,
        }

    def _throttled(self, signal_type: str, market_id: str) -> bool:
        """True if this (type, market) was recorded inside the throttle window."""
        interval = float(self.config.get('shadow_record_interval_s', 300))
        key = (signal_type, market_id)
        now = time.monotonic()
        last = self._last_recorded.get(key)
        if last is not None and (now - last) < interval:
            return True
        self._last_recorded[key] = now
        if len(self._last_recorded) > 5000:
            self._last_recorded = {k: t for k, t in self._last_recorded.items()
                                   if now - t < interval}
        return False

    def _flip_suppressed(self, market_id: str, direction: str) -> bool:
        """True if this momentum signal flips direction inside the cooldown.

        Cooldown counts from the last RECORDED signal, so a market that keeps
        flip-flopping stays suppressed until it holds one direction long enough.
        """
        cooldown_s = float(self.config.get('momentum_flip_cooldown_minutes', 30)) * 60.0
        now = time.monotonic()
        last = self._last_momentum_dir.get(market_id)
        if last is not None and last[0] != direction and (now - last[1]) < cooldown_s:
            return True
        self._last_momentum_dir[market_id] = (direction, now)
        if len(self._last_momentum_dir) > 5000:
            self._last_momentum_dir = {k: v for k, v in self._last_momentum_dir.items()
                                       if now - v[1] < cooldown_s}
        return False

    async def _save_signal(self, sig: dict) -> None:
        if not self.db_pool:
            return
        try:
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO polymarket_signals
                        (signal_type, market_id, market_question, direction,
                         yes_price, no_price, edge_bps, score, details, is_simulated)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,TRUE)
                    """,
                    sig['signal_type'], str(sig['market_id']), sig.get('question', ''),
                    sig.get('direction'), sig.get('yes_price'), sig.get('no_price'),
                    sig.get('edge_bps'), sig.get('score'),
                    json.dumps(sig.get('details') or {}, default=str),
                )
        except Exception as e:
            logger.error(f"polymarket_signals insert failed: {e}")

    async def _scan_arbs(self, markets: list) -> None:
        """Price YES+NO pairs and multi-outcome baskets on live CLOB asks."""
        cfg = self.config
        pairs = arb_candidates(markets, float(cfg.get('arb_min_liquidity_usd', 1000)))
        n_events = int(cfg.get('neg_risk_scan_events', 50))
        events = await self.gamma.fetch_neg_risk_events(n_events) if n_events > 0 else []
        tokens = [m[f'{side}_token_id']
                  for m in pairs + [m for e in events for m in e['markets']]
                  for side in ('yes', 'no') if m[f'{side}_token_id']]
        books = await self.gamma.fetch_books(tokens)
        limits = dict(
            size_usd=float(cfg.get('max_position_size_usd', 50)),
            min_edge_bps=float(cfg.get('min_arb_edge_bps', 100)),
            fee_gas_buffer_bps=float(cfg.get('fee_gas_buffer_bps', 100)),
            max_edge_bps=float(cfg.get('arb_max_edge_bps', 500)),
        )
        pair_sigs, best_pair = detect_risk_free_arb(pairs, books, **limits)
        basket_sigs, best_basket = detect_neg_risk_baskets(events, books, **limits)
        self.stats['best_pair_edge_bps'] = best_pair
        self.stats['best_basket_edge_bps'] = best_basket
        # Shows how far the market is from the bar when nothing fires.
        logger.info(
            "arb scan: %d books, best pair edge %s bps, best basket edge %s bps, need %.0f",
            len(books), *("n/a" if b is None else f"{b:.0f}" for b in (best_pair, best_basket)),
            limits['min_edge_bps'] + limits['fee_gas_buffer_bps'])
        for sig in pair_sigs + basket_sigs:
            if self._throttled(sig['signal_type'], sig['market_id']):
                continue
            self.stats['arb_signals'] += 1
            await self._save_signal(sig)
            result = await self.executor.execute_arb(sig, module_dry_run=self.module_dry_run)
            logger.info(
                f"[{sig['signal_type']}] {sig['market_id']} net edge={sig['edge_bps']}bps "
                f"cost=${sig['details']['cost_usd']} -> {result['status']} "
                f"({result['skip_reason']})")

    async def _settle_trades(self) -> None:
        """Book the realized PnL of recorded trades whose markets resolved."""
        if not self.db_pool or time.monotonic() - self._last_settle < SETTLE_INTERVAL_S:
            return
        self._last_settle = time.monotonic()
        async with self.db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT t.id, t.market_id, t.is_simulated, t.details->'legs' AS legs,
                       t.size_usd - COALESCE(u.cost, 0) AS exposure_usd,
                       COALESCE(u.shares, 0) AS sold_shares,
                       COALESCE(u.proceeds, 0) AS sold_usd
                FROM polymarket_trades t
                LEFT JOIN LATERAL (
                    SELECT SUM(s.size_usd) AS cost, SUM(x.shares) AS shares,
                           SUM(x.shares * s.price) AS proceeds
                    FROM polymarket_trades s
                    CROSS JOIN LATERAL (
                        SELECT (s.details->'unwind'->>'filled_shares')::float8 AS shares) x
                    WHERE s.status = 'live_unwound' AND s.market_id = t.market_id
                      AND s.details->>'unwind_of' = t.order_id) u
                  ON t.status = 'live_leg2_failed'
                WHERE t.settled_at IS NULL
                  AND t.status IN ('simulated', 'live_filled', 'live_leg2_failed')
                  AND jsonb_array_length(COALESCE(t.details->'legs', '[]'::jsonb)) > 0
                ORDER BY t.id
                """)
        trades = [(r, json.loads(r['legs'])) for r in rows]
        markets = await self.gamma.fetch_markets_by_id(
            leg['market_id'] for _, legs in trades for leg in legs)
        final = {}
        for market_id, market in markets.items():
            payout = final_yes_price(market)
            if payout is not None:
                final[market_id] = payout
        for row, legs in trades:
            pnl = settle_legs(legs, final)
            if pnl is None:
                continue
            if row['sold_shares']:  # part of a lone leg was sold back before resolution
                value = final[str(legs[0]['market_id'])]
                pnl += row['sold_usd'] - row['sold_shares'] * value
            await self.executor._settle_row(row['id'], pnl)
            if not row['is_simulated']:
                self.executor._reduce_exposure(row['market_id'], float(row['exposure_usd']))
            self.stats['trades_settled'] += 1
            logger.info("settled trade %s on %s: %s PnL $%.2f", row['id'], row['market_id'],
                        "simulated" if row['is_simulated'] else "LIVE", pnl)

    async def _cycle(self) -> None:
        self.config.update(await load_config(self.db_pool))
        self.executor.config = self.config
        if 'dry_run' in self.config:  # may force paper; LIVE needs the environment too
            from core.dry_run import resolve_module_dry_run
            self.module_dry_run = resolve_module_dry_run(
                'polymarket', db_row_value=str(self.config['dry_run']), default=True)

        markets = await self.gamma.fetch_active_markets(
            limit=int(self.config.get('max_markets_per_poll', 200)),
            category_filter=str(self.config.get('category_filter', '') or ''),
        )
        if not markets:
            logger.warning(f"No markets fetched (last_error={self.gamma.last_error})")
            return
        self.stats['markets_seen'] = len(markets)

        # (a) Arbitrage. Its failure must not stop the advice or the scorecard.
        try:
            await self._scan_arbs(markets)
            await self._settle_trades()
        except Exception as e:
            self.stats['last_error'] = f"arb: {type(e).__name__}: {e}"
            logger.exception("arb scan failed (continuing)")

        # (b) Event-momentum ADVICE signals (never traded automatically).
        exclude_raw = str(self.config.get('momentum_exclude_categories', '') or '')
        # After an outage or pause the old prices are no baseline for a
        # "short-window" move: start over instead of signalling the gap.
        if self._prev_seen_at and time.time() - self._prev_seen_at > 5 * self._poll_s():
            self._prev_yes_prices = {}
        moms = score_momentum(
            markets, self._prev_yes_prices, self._prev_seen_at,
            min_liquidity_usd=float(self.config.get('momentum_min_liquidity_usd', 10000)),
            min_volume_24h_usd=float(self.config.get('momentum_min_volume_24h_usd', 5000)),
            min_move_frac=float(self.config.get('momentum_min_move_frac', 0.05)),
            min_score=float(self.config.get('momentum_min_score', 0.3)),
            exclude_categories={c.strip() for c in exclude_raw.split(',') if c.strip()},
            new_market_max_age_hours=float(self.config.get('new_market_max_age_hours', 24)),
        )
        for sig in moms:
            if (sig['signal_type'] == 'momentum'
                    and self._flip_suppressed(sig['market_id'], sig['direction'])):
                continue
            if self._throttled(sig['signal_type'], sig['market_id']):
                continue
            self.stats['momentum_signals'] += 1
            await self._save_signal(sig)
            logger.info(
                f"[{sig['signal_type']}] {sig['market_id']} dir={sig['direction']} "
                f"score={sig['score']} yes={sig['yes_price']}"
            )

        # (c) Per-cycle price snapshots (dashboard charts + LATE outcome marks).
        await self._save_snapshots(markets)
        # (d) Forward-outcome marking for past signals (edge proof).
        marked, pending = await self._mark_outcomes(
            {m['market_id']: m for m in markets})
        logger.info(
            f"polymarket outcomes: {marked} marked, "
            f"{self.stats['snapshots_last_cycle']} snapshots written, "
            f"{pending} signals pending-horizon "
            f"(cumulative marked={self.stats['outcomes_marked']})"
        )

        self._prev_yes_prices = {m['market_id']: m['yes_price'] for m in markets}
        self._prev_seen_at = time.time()

    async def _save_snapshots(self, markets: list) -> None:
        """Write one polymarket_price_snapshots row per top-N watched market
        each cycle; prune old rows hourly. Fail-soft."""
        self.stats['snapshots_last_cycle'] = 0  # honest even when nothing writes
        if not self.db_pool:
            return
        top_n = int(self.config.get('snapshot_top_n_markets', 50))
        rows = sorted(markets, key=lambda m: m.get('volume_24h') or 0.0,
                      reverse=True)[:max(top_n, 0)]
        if not rows:
            return
        try:
            async with self.db_pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO polymarket_price_snapshots
                        (market_id, question, category, yes_price, no_price,
                         best_bid, best_ask, volume_24h, liquidity)
                    VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    """,
                    [(m['market_id'], m.get('question', ''), m.get('category', ''),
                      m.get('yes_price'), m.get('no_price'),
                      m.get('best_bid'), m.get('best_ask'),
                      m.get('volume_24h'), m.get('liquidity')) for m in rows],
                )
                self.stats['snapshots_last_cycle'] = len(rows)
                # Retention: prune at most once an hour (disk discipline).
                if time.monotonic() - self._last_snapshot_prune > 3600.0:
                    self._last_snapshot_prune = time.monotonic()
                    days = int(self.config.get('snapshot_retention_days', 14))
                    await conn.execute(
                        "DELETE FROM polymarket_price_snapshots "
                        "WHERE ts < NOW() - make_interval(days => $1)", max(days, 1))
        except Exception as e:
            logger.error(f"polymarket_price_snapshots insert failed: {e}")

    async def _mark_outcomes(self, markets_by_id: dict) -> tuple:
        """Mark past signals at 1h/6h/24h. Returns (rows marked, rows pending).

        fwd_return_* is mid to mid in probability points x100, signed by
        direction. net_return_* is a taker round trip: ask in, bid out, fees.
        """
        if not self.db_pool:
            return 0, 0
        try:
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT s.id, s.market_id, s.signal_type, s.direction,
                           s.yes_price, s.created_at, s.details,
                           o.yes_price_1h, o.yes_price_6h, o.yes_price_24h,
                           o.net_return_1h, o.net_return_6h, o.net_return_24h
                    FROM polymarket_signals s
                    LEFT JOIN polymarket_signal_outcomes o ON o.signal_id = s.id
                    WHERE s.created_at <= NOW() - INTERVAL '1 hour'
                      AND s.created_at >= NOW() - INTERVAL '7 days'
                      AND s.yes_price IS NOT NULL AND s.direction IS DISTINCT FROM 'BOTH'
                      AND (o.signal_id IS NULL OR NOT o.fully_marked)
                    ORDER BY s.created_at ASC
                    LIMIT 5000
                    """
                )
                # First snapshot inside each horizon's window, for marks that
                # fell due while this market was not in the current fetch.
                snaps = {(r['signal_id'], r['secs']): r for r in await conn.fetch(
                    """
                    SELECT s.id AS signal_id, h.secs, p.yes_price, p.best_bid, p.best_ask
                    FROM polymarket_signals s
                    CROSS JOIN unnest($2::int[]) AS h(secs)
                    CROSS JOIN LATERAL (
                        SELECT yes_price, best_bid, best_ask
                        FROM polymarket_price_snapshots
                        WHERE market_id = s.market_id
                          AND ts >= s.created_at + make_interval(secs => h.secs)
                          AND ts <= s.created_at + make_interval(secs => h.secs + $3)
                        ORDER BY ts LIMIT 1) p
                    WHERE s.id = ANY($1::bigint[])
                    """, [r['id'] for r in rows], [secs for _, secs in OUTCOME_HORIZONS],
                    OUTCOME_TOLERANCE_S)} if rows else {}
            now = time.time()

            def is_due(row, label, secs) -> bool:
                due = row['created_at'].timestamp() + secs
                return (row[f'yes_price_{label}'] is None
                        and due <= now <= due + OUTCOME_TOLERANCE_S
                        and (row['id'], secs) not in snaps)

            unseen = {r['market_id'] for r in rows if r['market_id'] not in markets_by_id
                      and any(is_due(r, *h) for h in OUTCOME_HORIZONS)}
            markets = {**markets_by_id, **await self.gamma.fetch_markets_by_id(unseen)}
            updates, pending = [], 0
            for r in rows:
                details = json.loads(r['details'] or '{}')
                fee = Fee(details.get('fee_rate') or 0.0, details.get('fee_exponent') or 1.0)
                sign = -1.0 if r['direction'] == 'NO' else 1.0
                entry = float(r['yes_price'])
                market = markets.get(r['market_id'])
                signal_ts = r['created_at'].timestamp()
                prices, returns, nets, changed, open_horizons = [], [], [], False, 0
                for label, secs in OUTCOME_HORIZONS:
                    price, net = r[f'yes_price_{label}'], r[f'net_return_{label}']
                    if price is None:
                        quote = snaps.get((r['id'], secs)) or self._mark_quote(
                            market, signal_ts + secs, now)
                        if quote is not None:
                            price, changed = float(quote['yes_price']), True
                            net = net_direction_return(
                                r['direction'], details.get('best_bid'), details.get('best_ask'),
                                quote['best_bid'], quote['best_ask'], fee)
                        elif now <= signal_ts + secs + OUTCOME_TOLERANCE_S:
                            open_horizons += 1
                    prices.append(price)
                    nets.append(net)
                    returns.append(None if price is None
                                   else round((price - entry) * 100.0 * sign, 4))
                pending += bool(open_horizons)
                if changed or not open_horizons:
                    updates.append((r['id'], r['market_id'], r['signal_type'], r['direction'],
                                    entry, *prices, *returns, *nets, not open_horizons))
            if updates:
                async with self.db_pool.acquire() as conn:
                    await conn.executemany(
                        """
                        INSERT INTO polymarket_signal_outcomes
                            (signal_id, market_id, signal_type, direction, yes_price_at_signal,
                             yes_price_1h, yes_price_6h, yes_price_24h,
                             fwd_return_1h, fwd_return_6h, fwd_return_24h,
                             net_return_1h, net_return_6h, net_return_24h,
                             fully_marked, updated_at)
                        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,NOW())
                        ON CONFLICT (signal_id) DO UPDATE SET
                            yes_price_1h   = EXCLUDED.yes_price_1h,
                            yes_price_6h   = EXCLUDED.yes_price_6h,
                            yes_price_24h  = EXCLUDED.yes_price_24h,
                            fwd_return_1h  = EXCLUDED.fwd_return_1h,
                            fwd_return_6h  = EXCLUDED.fwd_return_6h,
                            fwd_return_24h = EXCLUDED.fwd_return_24h,
                            net_return_1h  = EXCLUDED.net_return_1h,
                            net_return_6h  = EXCLUDED.net_return_6h,
                            net_return_24h = EXCLUDED.net_return_24h,
                            fully_marked   = EXCLUDED.fully_marked,
                            updated_at     = NOW()
                        """, updates)
                self.stats['outcomes_marked'] += len(updates)
            return len(updates), pending
        except Exception as e:
            logger.error(f"outcome marking failed (continuing): {type(e).__name__}: {e}")
            return 0, 0

    @staticmethod
    def _mark_quote(market: dict, due_ts: float, now: float):
        """Price of a market for a horizon due at due_ts, or None."""
        if market is None or now < due_ts:
            return None
        payout = final_yes_price(market)
        if payout is not None:
            closed_ts = parse_iso_ts(market.get('closed_at'))
            if closed_ts is not None and closed_ts <= due_ts + OUTCOME_TOLERANCE_S:
                return {'yes_price': payout, 'best_bid': payout, 'best_ask': payout}
        if market['closed'] or now > due_ts + OUTCOME_TOLERANCE_S:
            return None
        return market

    def _poll_s(self) -> float:
        return max(float(self.config.get('poll_interval_s', 60)), 10.0)

    async def run(self) -> None:
        from core.dry_run import is_global_kill_switch, is_module_paused
        paused = False
        self.running = True
        logger.info("Polymarket engine loop starting "
                    f"(shadow_mode={self.config.get('shadow_mode', True)}, "
                    f"live_execution_enabled={self.config.get('live_execution_enabled', False)})")
        # Startup reconciliation: no-op in shadow; with live gates open it lists
        # resting CLOB orders + rebuilds the exposure map from the trade ledger.
        try:
            await self.executor.reconcile_open_orders()
        except Exception as e:
            logger.error(f"Startup reconcile failed (continuing): {e}")
        while self.running:
            if is_module_paused('polymarket') or is_global_kill_switch():
                if not paused:
                    logger.warning("Paused or kill switch set — idling")
                paused = True
                await asyncio.sleep(5)
                continue
            paused = False
            try:
                self.stats['last_error'] = None
                await self._cycle()
                self.stats['cycles'] += 1
                self.stats['last_cycle_at'] = datetime.now(timezone.utc).isoformat()
            except Exception as e:  # fail-soft: the subprocess never dies on a cycle error
                self.stats['last_error'] = f"{type(e).__name__}: {e}"
                logger.exception("Cycle error (continuing)")
            await asyncio.sleep(self._poll_s())

    async def stop(self) -> None:
        self.running = False


class PolymarketHealthServer:
    """GET /health (liveness) + GET /status (stats). Port: POLYMARKET_HEALTH_PORT (8089)."""

    def __init__(self, engine: PolymarketEngine, host: str = "0.0.0.0", port: int = 8089):
        self.engine = engine
        self.host = host
        self.port = port
        self._runner = None

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_get("/status", self._health)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        logger.info(f"Health server running at http://{self.host}:{self.port}")

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()

    async def _health(self, request: web.Request) -> web.Response:
        body = {
            "status": "running" if self.engine.running else "stopped",
            "module": "polymarket",
            "shadow_mode": bool(self.engine.config.get('shadow_mode', True)),
            "live_execution_enabled": bool(self.engine.config.get('live_execution_enabled', False)),
            "dry_run": self.engine.module_dry_run,
            "gamma_last_error": self.engine.gamma.last_error,
            "live_orders": self.engine.executor.live_orders,
            "simulated_records": self.engine.executor.simulated_records,
            "live_exposure_usd": round(sum(self.engine.executor.live_exposure.values()), 2),
            "live_open_markets": len(self.engine.executor.live_exposure),
            "open_orders_at_start": self.engine.executor.open_orders_at_start,
            **self.engine.stats,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        return web.Response(text=json.dumps(body), content_type="application/json")


async def main():
    logger.info("=== Polymarket Module Starting (shadow-first) ===")
    logger.info(f"   Working dir: {Path.cwd()}")

    # Per-module DRY_RUN (POLYMARKET_DRY_RUN beats DRY_RUN; safe default True).
    module_dry_run = True
    try:
        from core.dry_run import resolve_module_dry_run, start_killswitch_poller
        module_dry_run = resolve_module_dry_run('polymarket', default=True)
        logger.info(f"   DRY_RUN (resolved per-module): {module_dry_run}")
        start_killswitch_poller()
    except Exception as e:
        logger.warning(f"   Could not resolve DRY_RUN / start killswitch poller: {e}")

    # DB connection
    try:
        from security.docker_secrets import get_database_url
        db_url = get_database_url()
    except ImportError:
        db_url = os.getenv('DATABASE_URL')
    if not db_url:
        logger.error("No database credentials (Docker secrets or DATABASE_URL). Exiting.")
        return
    try:
        import asyncpg
        db_pool = await asyncpg.create_pool(db_url, min_size=1, max_size=3)
        logger.info("   Database connected")
    except Exception as e:
        logger.error(f"   Database connection failed: {e}. Exiting.")
        return

    from core.heartbeat import start_heartbeat
    start_heartbeat()

    # Secrets manager (only needed if the operator later enables LIVE).
    try:
        from security.secrets_manager import secrets
        secrets.initialize(db_pool)
    except Exception as e:
        logger.warning(f"   Secrets manager init failed (live path degraded): {e}")

    config = await load_config(db_pool)
    engine = PolymarketEngine(db_pool, config, module_dry_run)
    health_port = int(os.getenv('POLYMARKET_HEALTH_PORT', '8089'))
    health = PolymarketHealthServer(engine, port=health_port)
    try:
        await health.start()
    except Exception as e:
        logger.warning(f"   Health server failed to start (continuing): {e}")

    loop_task = asyncio.ensure_future(engine.run())
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, loop_task.cancel)
    try:
        await loop_task
    except asyncio.CancelledError:
        logger.info("Shutdown requested")
    finally:
        await engine.stop()
        await health.stop()
        await db_pool.close()
        logger.info("Polymarket module stopped")


if __name__ == "__main__":
    asyncio.run(main())
