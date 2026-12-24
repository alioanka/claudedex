-- Migration 153: rpc_api_usage_history holds totals, not one row per request
--
-- pool_engine now writes one row per (endpoint, module, outcome) every 30s and
-- puts the number of requests in request_count. Existing rows are single
-- requests, hence DEFAULT 1. Idempotent.

ALTER TABLE rpc_api_usage_history
    ADD COLUMN IF NOT EXISTS request_count INTEGER NOT NULL DEFAULT 1;

COMMENT ON COLUMN rpc_api_usage_history.request_count IS
    'Requests this row stands for; latency_ms is their average';

-- Earlier versions saved the runtime error penalty over the configured
-- priority, up to 1000. No seed or form default is above 210, so anything past
-- 250 is such a penalty: put it back in the fallback tier.
UPDATE rpc_api_pool SET priority = 200 WHERE priority > 250;
