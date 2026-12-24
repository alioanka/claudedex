-- capital_guard: portfolio loss breaker, edge verdicts and the live gate.
-- Every default can only prevent LIVE entries; nothing here enables trading.

BEGIN;

CREATE TABLE IF NOT EXISTS capital_guard_state (
    id          SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    healthy_at  TIMESTAMPTZ,               -- last check that could read everything
    state       JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE TABLE IF NOT EXISTS capital_guard_events (
    id          BIGSERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    kind        TEXT NOT NULL,             -- frozen, released, cleared_by_operator
    reason      TEXT,
    details     JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_capital_guard_events_created
    ON capital_guard_events (created_at DESC);

-- One row per module and UTC day; the newest row is the current verdict.
CREATE TABLE IF NOT EXISTS edge_verdicts (
    module            TEXT NOT NULL,
    day               DATE NOT NULL,
    verdict           TEXT NOT NULL CHECK (verdict IN ('PROVEN', 'INCONCLUSIVE', 'NEGATIVE')),
    basis             TEXT NOT NULL,       -- 'live', or 'all' for paper and live together
    n                 INTEGER NOT NULL,
    n_live            INTEGER NOT NULL,
    expectancy_usd    DOUBLE PRECISION,
    ci_low            DOUBLE PRECISION,
    ci_high           DOUBLE PRECISION,
    profit_factor     DOUBLE PRECISION,    -- NULL: no losing trade
    max_drawdown_usd  DOUBLE PRECISION,
    psr               DOUBLE PRECISION,
    first_trade_at    TIMESTAMPTZ,
    last_trade_at     TIMESTAMPTZ,
    evidence_since    TIMESTAMPTZ NOT NULL,
    reasons           TEXT NOT NULL DEFAULT '',
    computed_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (module, day)
);
CREATE INDEX IF NOT EXISTS idx_edge_verdicts_latest ON edge_verdicts (module, computed_at DESC);

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
    ('capital_guard', 'breaker_enabled', 'true', 'bool',
     'Freeze LIVE entries of all modules when a loss limit is hit. Exits always stay possible.'),
    ('capital_guard', 'tick_interval_seconds', '30', 'int', 'Seconds between loss checks.'),
    ('capital_guard', 'capital_base_usd', '400', 'float',
     'Capital at work across all modules. The percentage limits refer to it: set it to the real amount.'),
    ('capital_guard', 'daily_loss_limit_usd', '0', 'float',
     'Real loss per UTC day, open losses included, in USD. 0 = use only the percentage.'),
    ('capital_guard', 'daily_loss_limit_pct', '5', 'float',
     'The same limit as a percentage of capital_base_usd. The tighter one counts. 0 = off.'),
    ('capital_guard', 'drawdown_7d_limit_usd', '0', 'float',
     'Drop from the best point of the last 7 days, open losses included, in USD. 0 = use only the percentage.'),
    ('capital_guard', 'drawdown_7d_limit_pct', '10', 'float',
     'The same limit as a percentage of capital_base_usd. The tighter one counts. 0 = off.'),
    ('capital_guard', 'max_consecutive_losses', '8', 'int',
     'Losing real trades in a row over all modules. 0 = off.'),
    ('capital_guard', 'stale_alert_minutes', '10', 'int',
     'Alert when no complete loss check succeeded for this long.'),
    ('capital_guard', 'mark_max_age_minutes', '15', 'int',
     'A valuation of an open real position older than this is reported as unknown.'),
    ('capital_guard', 'edge_interval_minutes', '60', 'int', 'Minutes between edge evaluations.'),
    ('capital_guard', 'edge_lookback_days', '90', 'int', 'Trades older than this are not evidence.'),
    ('capital_guard', 'edge_min_trades', '50', 'int', 'Closed trades needed for PROVEN.'),
    ('capital_guard', 'edge_min_trades_negative', '30', 'int', 'Closed trades needed for NEGATIVE.'),
    ('capital_guard', 'edge_min_days', '14', 'int', 'Days the trades must span for PROVEN.'),
    ('capital_guard', 'edge_min_profit_factor', '1.1', 'float', 'Profit factor needed for PROVEN.'),
    ('capital_guard', 'bootstrap_resamples', '2000', 'int', 'Resamples behind the confidence interval.'),

    ('live_gate_config', 'require_edge_evidence', 'true', 'bool',
     'LIVE entries need a PROVEN edge verdict (or allow_unproven_<module>). A NEGATIVE verdict always refuses.'),
    ('live_gate_config', 'max_guard_age_minutes', '15', 'int',
     'Refuse LIVE entries when capital_guard has not completed a check for this long. 0 = do not require it.'),
    ('live_gate_config', 'verdict_max_age_hours', '48', 'int', 'An older verdict proves nothing.')
ON CONFLICT (config_type, key) DO NOTHING;

INSERT INTO config_settings (config_type, key, value, value_type, description)
SELECT 'live_gate_config', 'allow_unproven_' || m, 'false', 'bool',
       'Let ' || m || ' open LIVE positions although its edge is not proven. Never overrides a NEGATIVE verdict.'
FROM unnest(ARRAY['dex', 'futures', 'solana', 'sniper', 'arbitrage', 'copy_trading', 'ai',
                  'stat_arb', 'polymarket', 'options_vol']) AS m
ON CONFLICT (config_type, key) DO NOTHING;

-- These engines and their cost accounting are replaced in the same release as
-- this table. Results of the old code say nothing about the new code, so the
-- evidence starts now. Everyone starts INCONCLUSIVE, which refuses LIVE.
INSERT INTO config_settings (config_type, key, value, value_type, description)
SELECT 'capital_guard', 'evidence_since_' || m,
       to_char(NOW() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"+00:00"'), 'string',
       'Judge ' || m || ' by trades closed after this time. Set it to now after changing the strategy.'
FROM unnest(ARRAY['dex', 'futures', 'solana', 'sniper', 'arbitrage', 'copy_trading', 'ai',
                  'stat_arb', 'polymarket']) AS m
ON CONFLICT (config_type, key) DO NOTHING;

COMMIT;
