-- Polymarket: settlement of recorded trades and net-of-cost signal returns.
-- Advisor: trading costs and FX in simulated positions.
-- Additive and idempotent. No live flag is touched.
BEGIN;

ALTER TABLE polymarket_trades ADD COLUMN IF NOT EXISTS fees_usd         DOUBLE PRECISION;
ALTER TABLE polymarket_trades ADD COLUMN IF NOT EXISTS realized_pnl_usd DOUBLE PRECISION;
ALTER TABLE polymarket_trades ADD COLUMN IF NOT EXISTS settled_at       TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS idx_polymarket_trades_unsettled
    ON polymarket_trades (market_id, strategy) WHERE settled_at IS NULL;

-- fwd_return_* compares mid prices. net_return_* is what a taker would have
-- kept: buy at the ask, sell at the bid, fee on both sides.
ALTER TABLE polymarket_signal_outcomes ADD COLUMN IF NOT EXISTS net_return_1h  DOUBLE PRECISION;
ALTER TABLE polymarket_signal_outcomes ADD COLUMN IF NOT EXISTS net_return_6h  DOUBLE PRECISION;
ALTER TABLE polymarket_signal_outcomes ADD COLUMN IF NOT EXISTS net_return_24h DOUBLE PRECISION;

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
    ('polymarket_config', 'neg_risk_scan_events', '50', 'int',
     'Busiest multi-outcome events scanned per cycle for basket arbitrage (record-only). 0 = off')
ON CONFLICT (config_type, key) DO NOTHING;

-- Simulated advisor positions: round-trip cost, and the USDTRY rate at entry so
-- that a lira gain is not booked as a dollar gain.
ALTER TABLE advisor_sim_positions ADD COLUMN IF NOT EXISTS cost_bps NUMERIC(8, 2);
ALTER TABLE advisor_sim_positions ADD COLUMN IF NOT EXISTS entry_fx NUMERIC(20, 8);

-- The same idea was opened again every cycle until the cap was full. Keep the
-- first open position; 'duplicate' is outside every performance query.
UPDATE advisor_sim_positions s
   SET status = 'duplicate', close_reason = 'duplicate', closed_at = NOW(), updated_at = NOW()
 WHERE s.status = 'open'
   AND EXISTS (SELECT 1 FROM advisor_sim_positions o
                WHERE o.status = 'open' AND o.id < s.id
                  AND o.symbol = s.symbol AND o.market = s.market AND o.horizon = s.horizon
                  AND COALESCE(o.channel, o.market) = COALESCE(s.channel, s.market));
CREATE UNIQUE INDEX IF NOT EXISTS uq_advisor_sim_open
    ON advisor_sim_positions (symbol, market, horizon, (COALESCE(channel, market)))
 WHERE status = 'open';
CREATE INDEX IF NOT EXISTS idx_advisor_advice_created_at ON advisor_advice (created_at);

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
    ('advisor_config', 'sim_cost_bps_crypto', '20', 'float', 'Round-trip cost of a simulated crypto position, basis points'),
    ('advisor_config', 'sim_cost_bps_us_equities', '10', 'float', 'Round-trip cost of a simulated US equity position, basis points'),
    ('advisor_config', 'sim_cost_bps_bist', '40', 'float', 'Round-trip cost of a simulated BIST position, basis points'),
    ('advisor_config', 'sim_cost_bps_fx', '6', 'float', 'Round-trip cost of a simulated FX or metals position, basis points'),
    ('advisor_config', 'sim_cost_bps_midas_funds', '0', 'float', 'Round-trip cost of a simulated fund position, basis points'),
    ('advisor_config', 'advisor_advice_retention_days', '90', 'int', 'Advice rows older than this are deleted unless a simulated position refers to them'),
    ('advisor_config', 'advisor_telegram_max_alerts_per_cycle', '10', 'int', 'Full Telegram alerts per cycle; further direction changes are listed in one digest')
ON CONFLICT (config_type, key) DO NOTHING;

COMMIT;
