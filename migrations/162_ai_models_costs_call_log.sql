-- AI module: LLM call log, current default model, costs in closed-trade PnL.
-- Idempotent. No live flag changes. Only values still at a shipped default are updated.

BEGIN;

-- Until now the module created this table itself, in one of two shapes, or not at all.
CREATE TABLE IF NOT EXISTS ai_analysis_logs (
    id SERIAL PRIMARY KEY,
    timestamp TIMESTAMP DEFAULT NOW()
);
ALTER TABLE ai_analysis_logs
    ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS timestamp TIMESTAMP DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS provider VARCHAR(20),
    ADD COLUMN IF NOT EXISTS model VARCHAR(50),
    ADD COLUMN IF NOT EXISTS headlines JSONB,
    ADD COLUMN IF NOT EXISTS raw_response TEXT,
    ADD COLUMN IF NOT EXISTS sentiment_score DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS prompt_tokens INTEGER,
    ADD COLUMN IF NOT EXISTS completion_tokens INTEGER,
    ADD COLUMN IF NOT EXISTS total_tokens INTEGER,
    ADD COLUMN IF NOT EXISTS cost_usd DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS response_time_sec DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS success BOOLEAN,
    ADD COLUMN IF NOT EXISTS error_code VARCHAR(60);
CREATE INDEX IF NOT EXISTS idx_ai_analysis_logs_created ON ai_analysis_logs (created_at DESC);

-- The shipped defaults are retired models, which answer 404.
UPDATE config_settings SET value = 'claude-haiku-5-5', updated_at = NOW()
WHERE config_type = 'ai_config' AND key = 'claude_model'
  AND value IN ('claude-3-5-sonnet-20241022', 'claude-3-5-haiku-latest', 'claude-haiku-4-5-20251001');

-- Closed trades were booked without any cost, and ENGINE_STOP rows with a zero
-- percentage. Charge taker fee and slippage (0.07% per side) and derive the
-- percentage from the amount. New rows carry the 'accounting' tag already.
UPDATE ai_trades
SET profit_loss = net.pnl,
    profit_loss_pct = net.pnl / entry_usd * 100,
    metadata = COALESCE(ai_trades.metadata, '{}'::jsonb) || jsonb_build_object(
        'accounting', 'net-estimated', 'fees_usd', net.fees)
FROM (
    SELECT trade_id AS id, fees,
           CASE WHEN side IN ('sell', 'short') THEN entry_usd - exit_usd
                ELSE exit_usd - entry_usd END - fees AS pnl
    FROM (SELECT trade_id, side, entry_usd, exit_usd, (entry_usd + exit_usd) * 0.0007 AS fees
          FROM ai_trades) t
) net
WHERE net.id = ai_trades.trade_id
  AND ai_trades.status = 'closed' AND entry_usd > 0 AND exit_usd > 0
  AND NOT (COALESCE(ai_trades.metadata, '{}'::jsonb) ? 'accounting');

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
('ai_config', 'daily_budget_usd', '2.0', 'float',
 'LLM spend per UTC day after which no more paid calls are made.'),
('ai_config', 'analysis_interval', '15', 'int',
 'Minutes between news checks. Unchanged headlines do not cost an LLM call.'),
('ai_config', 'max_daily_trades', '10', 'int',
 'Positions the AI module may open per UTC day.'),
('ai_config', 'futures_exchange', 'binance', 'string',
 'Perpetuals venue for prices and orders: binance or bybit. Read at startup.')
ON CONFLICT (config_type, key) DO NOTHING;

UPDATE config_settings
SET description = 'Retired: adding to an open position was removed. Ignored.'
WHERE config_type = 'ai_config' AND key = 'ai_max_scale_ins';

COMMIT;
