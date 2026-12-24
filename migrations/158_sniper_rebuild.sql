-- Sniper rebuild: Solana only, quote-based paper fills, explicit LIVE opt-in.
--
-- Production 2026-07-07..09: about 89k "new pools" (nearly all of them swaps),
-- 0 passed, 0 trades. Paper results before this change came from a random model.

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
 ('sniper_config', 'sniper_live_enabled', 'false', 'bool', 'Allow REAL sniper entries (paper trading and exits ignore this)'),
 ('sniper_config', 'sniper_max_round_trip_pct', '10', 'float', 'Reject an entry when buying and selling straight back would lose more than this, %'),
 ('sniper_config', 'sniper_monitor_interval_s', '5', 'float', 'Seconds between position checks (one batched price request per check)'),
 ('sniper_config', 'sniper_paper_priority_fee_lamports', '200000', 'int', 'Paper fills: priority fee per transaction'),
 ('sniper_config', 'sniper_paper_failed_tx_rate', '0.15', 'float', 'Paper fills: share of transactions that fail but still cost their fee'),
 ('sniper_config', 'sniper_paper_latency_s', '2', 'float', 'Paper fills: delay between decision and the quote used as fill')
ON CONFLICT (config_type, key) DO NOTHING;

-- Was a fixed bid far too low to land; it is now an upper bound for the estimated fee.
UPDATE config_settings
   SET value = '1000000', description = 'Upper bound for the estimated priority fee, lamports'
 WHERE config_type = 'sniper_config' AND key = 'priority_fee' AND value = '5000';
