-- Solana spot: per-strategy LIVE gates default to off, paper-cost knobs, Drift retired.
--
-- Production paper results 2026-07-07..09 (754 closes, fees booked as ZERO):
--   jupiter  n=194  -1.20 SOL gross, average win +1.3 %, average loss -9.5 %
--   pumpfun  n=560  -0.09 SOL gross; a round trip on pump.fun costs about 2.5 % on top
-- Neither has shown an edge, so real entries need an explicit opt-in per strategy.
-- Exits never read these flags.

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
 ('solana_jupiter', 'jupiter_live_enabled', 'false', 'bool', 'Allow REAL Jupiter entries (paper trading and exits ignore this)'),
 ('solana_jupiter', 'jupiter_min_momentum_pct', '1.0', 'float', 'Buy signal: minimum price rise over 15 minutes, %'),
 ('solana_jupiter', 'jupiter_max_round_trip_pct', '1.5', 'float', 'Reject an entry when buying and selling straight back would lose more than this, %'),
 ('solana_pumpfun', 'pumpfun_max_round_trip_pct', '10.0', 'float', 'Same limit for pump.fun tokens, %'),
 ('solana_pumpfun', 'pumpfun_max_hold_seconds', '7200', 'int', 'Sell a pump.fun position after this many seconds'),
 ('solana_pumpfun', 'pumpfun_stale_timeout', '1800', 'int', 'Sell when the price stayed within 2 % for this many seconds'),
 ('solana_general', 'solana_monitor_interval_s', '5', 'float', 'Seconds between position checks (one batched price request per check)'),
 ('solana_general', 'solana_paper_latency_s', '2.0', 'float', 'Paper fills: delay between decision and the quote used as fill'),
 ('solana_general', 'solana_paper_priority_fee_lamports', '200000', 'int', 'Paper fills: priority fee per transaction'),
 ('solana_general', 'solana_paper_failed_tx_rate', '0.15', 'float', 'Paper fills: share of transactions that fail but still cost their fee'),
 ('solana_priority', 'priority_fee', '1000000', 'int', 'Upper bound for the estimated priority fee, lamports')
ON CONFLICT (config_type, key) DO NOTHING;

-- Only while still at the seeded defaults.
UPDATE config_settings SET value = 'false'
 WHERE config_type = 'solana_pumpfun' AND key = 'pumpfun_live_enabled' AND value = 'true';

-- Drift was exploited and halted in April 2026; the engine has no perp code any more.
UPDATE config_settings SET value = 'false', description = 'Unused: Drift support was removed'
 WHERE config_type = 'solana_drift' AND key = 'enabled' AND value = 'true';
