-- param_tuner: paired-difference variance for the challenge significance test,
-- and drop a tunable no engine reads any more (futures dropped atr_tp_rr_ratio),
-- which the bandit would have "tuned" on pure noise.

ALTER TABLE param_variant_challenges
    ADD COLUMN IF NOT EXISTS diff_sq_sum DOUBLE PRECISION NOT NULL DEFAULT 0;

UPDATE config_settings c
SET value = (SELECT COALESCE(jsonb_agg(e ORDER BY i), '[]'::jsonb)::text
             FROM jsonb_array_elements(c.value::jsonb) WITH ORDINALITY AS t(e, i)
             WHERE NOT (e->>'config_type' = 'futures_risk' AND e->>'key' = 'atr_tp_rr_ratio')),
    updated_at = NOW()
WHERE config_type = 'param_tuner' AND key = 'tunable_registry'
  AND value LIKE '%"atr_tp_rr_ratio"%';

-- The tuner skips a tunable with no stored value; this is the ai module's own default.
INSERT INTO config_settings (config_type, key, value, value_type, description)
VALUES ('ai_config', 'confidence_threshold', '0.35', 'float',
        'Minimum absolute sentiment score to open a position (0-1)')
ON CONFLICT (config_type, key) DO NOTHING;
