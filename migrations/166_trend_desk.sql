-- Trend desk: paper book of a daily trend + momentum + carry strategy. No live flags exist.
-- Idempotent.

BEGIN;

CREATE TABLE IF NOT EXISTS trend_desk_state (
    id                  SMALLINT PRIMARY KEY CHECK (id = 1),
    start_equity        DOUBLE PRECISION NOT NULL,
    equity              DOUBLE PRECISION NOT NULL,
    peak_equity         DOUBLE PRECISION NOT NULL,
    funding_through_ms  BIGINT NOT NULL,
    fees_usd            DOUBLE PRECISION NOT NULL DEFAULT 0,
    slippage_usd        DOUBLE PRECISION NOT NULL DEFAULT 0,
    funding_usd         DOUBLE PRECISION NOT NULL DEFAULT 0,
    decided_day         INTEGER NOT NULL DEFAULT 0,
    details             JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS trend_desk_positions (
    symbol          TEXT PRIMARY KEY,
    units           DOUBLE PRECISION NOT NULL,
    avg_price       DOUBLE PRECISION NOT NULL,
    last_price      DOUBLE PRECISION NOT NULL,
    unrealized_pnl  DOUBLE PRECISION NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS trend_desk_fills (
    id             BIGSERIAL PRIMARY KEY,
    symbol         TEXT NOT NULL,
    units          DOUBLE PRECISION NOT NULL,
    price          DOUBLE PRECISION NOT NULL,
    fee_usd        DOUBLE PRECISION NOT NULL,
    slippage_usd   DOUBLE PRECISION NOT NULL,
    realized_pnl   DOUBLE PRECISION NOT NULL,
    target_weight  DOUBLE PRECISION NOT NULL,
    is_simulated   BOOLEAN NOT NULL DEFAULT TRUE,
    skip_reason    TEXT NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_trend_desk_fills_created ON trend_desk_fills (created_at DESC);

CREATE TABLE IF NOT EXISTS trend_desk_equity (
    hour          TIMESTAMPTZ PRIMARY KEY,
    equity        DOUBLE PRECISION NOT NULL,
    gross_usd     DOUBLE PRECISION NOT NULL,
    net_usd       DOUBLE PRECISION NOT NULL,
    fees_usd      DOUBLE PRECISION NOT NULL,
    slippage_usd  DOUBLE PRECISION NOT NULL,
    funding_usd   DOUBLE PRECISION NOT NULL
);

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
('trend_desk', 'universe',
 'BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT,DOGEUSDT,ADAUSDT,AVAXUSDT,LINKUSDT,LTCUSDT,DOTUSDT,BCHUSDT,TRXUSDT,ATOMUSDT,UNIUSDT,NEARUSDT,FILUSDT,ETCUSDT,AAVEUSDT,XLMUSDT',
 'string', 'USDT perpetuals the desk ranks and holds. At least 8 need complete data. Removed symbols are closed at the next daily decision.'),
('trend_desk', 'sleeves', 'trend,xsmom,carry', 'string',
 'Strategy parts to combine: trend, xsmom (relative momentum), carry (funding).'),
('trend_desk', 'paper_capital_usd', '10000', 'float',
 'Starting equity of the paper book, USD. Read only when the book is created.'),
('trend_desk', 'target_vol', '0.15', 'float', 'Yearly volatility the whole book aims for (0.15 = 15%).'),
('trend_desk', 'max_gross', '2.0', 'float', 'Cap on long plus short exposure, as a multiple of equity.'),
('trend_desk', 'max_symbol_weight', '0.25', 'float', 'Cap on one symbol, as a fraction of equity.'),
('trend_desk', 'rebalance_band', '0.25', 'float',
 'Skip trades smaller than this fraction of the average position. Exits are never skipped.'),
('trend_desk', 'taker_fee_bps', '5', 'float', 'Fee charged on every paper fill, basis points.'),
('trend_desk', 'slippage_bps', '2', 'float', 'Slippage charged on every paper fill, basis points.'),
('trend_desk', 'poll_interval_s', '300', 'int', 'Seconds between price marks. Trading decisions happen once per UTC day.')
ON CONFLICT (config_type, key) DO NOTHING;

UPDATE config_settings
SET description = 'No effect: stat_arb has no live path. It loses to its trading costs in five years of data (research/RESULTS.md).'
WHERE config_type = 'stat_arb' AND key IN ('shadow_mode', 'live_execution_enabled');
UPDATE config_settings
SET description = 'Log an error each time an open pair has had no price for this many bars.'
WHERE config_type = 'stat_arb' AND key = 'retest_fail_exits';

COMMIT;
