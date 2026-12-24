-- Copy trading: protective exits, entry price guard, external discovery sources.
-- None of these can start a live trade.
BEGIN;

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
    ('copytrading_config', 'copy_stop_loss_pct', '50', 'float',
     'Close a mirrored position this far below its entry price (0 = off)'),
    ('copytrading_config', 'copy_max_hold_hours', '168', 'float',
     'Close a mirrored position the leader never sold after this many hours (0 = off)'),
    ('copytrading_config', 'copy_max_entry_premium_pct', '15', 'float',
     'Skip a copy whose quote is this far above the price the leader paid (0 = off)')
ON CONFLICT (config_type, key) DO NOTHING;

-- The seeded list held no source that finds wallets we do not already follow.
UPDATE config_settings
   SET value = 'smart_money,smart_money_scores,onchain,leader_scores,helius_tokens'
 WHERE config_type = 'copytrading_config'
   AND key = 'copy_v3_sources'
   AND value = 'smart_money,onchain,leader_scores,dexscreener';

COMMIT;
