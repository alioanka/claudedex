-- Futures: daily trend + carry strategy, position persistence, trade accounting repair.
-- Idempotent. No live flag changes. Only values still at a shipped default are updated.

BEGIN;

-- Open positions now survive a restart; strategy state lives here.
ALTER TABLE futures_positions ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

-- The old engine stored pnl already net of fees and then subtracted the fees a
-- second time for net_pnl. Restore pnl = gross, net_pnl = gross - fees. New rows
-- carry an 'accounting' tag, so a re-run touches nothing.
UPDATE futures_trades
SET net_pnl = pnl,
    pnl = pnl + fees,
    metadata = COALESCE(metadata, '{}'::jsonb)
               || '{"accounting": "v1-corrected", "strategy": "momentum_retired"}'::jsonb
WHERE NOT (COALESCE(metadata, '{}'::jsonb) ? 'accounting')
  AND fees > 0
  AND abs(net_pnl - (pnl - fees)) < 0.000001;

INSERT INTO config_settings (config_type, key, value, value_type, description) VALUES
('futures_strategy', 'entries_suppressed', 'false', 'bool',
 'True: manage open futures positions but open none, paper included.'),
('futures_strategy', 'trend_lookback_days', '7,14,30,90', 'string',
 'Lookbacks (days) averaged into the trend score.'),
('futures_strategy', 'carry_lookback_days', '7', 'int',
 'Days of settled funding used to rank symbols for carry.'),
('futures_strategy', 'entry_score', '0.75', 'float',
 'Open when |score| reaches this. Scores range from -1.5 to 1.5. Closing happens when the sign flips.'),
('futures_strategy', 'stop_atr_multiplier', '3.0', 'float',
 'Stop distance in multiples of the 14-day average true range.'),
('futures_strategy', 'max_stop_pct', '30', 'float',
 'Skip entries whose stop would be further away than this percentage.'),
('futures_strategy', 'min_stop_cost_multiple', '10', 'float',
 'Skip entries whose stop distance is below this many round-trip costs.'),
('futures_strategy', 'min_universe', '8', 'int',
 'Symbols that must have complete data before a daily decision is made.'),
('futures_position', 'atr_risk_pct', '1.0', 'float',
 'Loss at the stop as a percentage of capital. Sets the size of every position.'),
('futures_position', 'max_position_usd', '500', 'float',
 'Hard cap on the notional of one position, USD.')
ON CONFLICT (config_type, key) DO NOTHING;

UPDATE config_settings
SET description = 'True (default): the futures engine opens no LIVE positions even when DRY_RUN is off. '
                  'Paper trading is not affected. Live entries need dry_run=false and this set to false.'
WHERE config_type = 'futures_config' AND key = 'entries_suppressed';

-- From the shipped four pairs to the universe the strategy was tested on.
UPDATE config_settings
SET value = 'BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT,XRP/USDT,DOGE/USDT,ADA/USDT,LINK/USDT,'
            'AVAX/USDT,BCH/USDT,LTC/USDT,AAVE/USDT,DOT/USDT,FIL/USDT,NEAR/USDT,ATOM/USDT,'
            'ETC/USDT,TRX/USDT,UNI/USDT,XLM/USDT'
WHERE config_type = 'futures_pairs' AND key = 'allowed_pairs'
  AND value = 'BTC/USDT,ETH/USDT,SOL/USDT,BNB/USDT';

-- These weights were fitted to one week of the retired intraday strategy.
UPDATE config_settings
SET value = '{}'
WHERE config_type = 'futures_risk' AND key = 'symbol_size_weights'
  AND value = '{"BCH/USDT": 1.0, "AAVE/USDT": 1.0, "ETH/USDT": 1.0, "ADA/USDT": 1.0, "DOGE/USDT": 1.0, "JUP/USDT": 1.0, "BNB/USDT": 1.0, "XRP/USDT": 1.0, "BTC/USDT": 1.0, "SOL/USDT": 1.0, "LINK/USDT": 1.0, "LTC/USDT": 1.0, "SUI/USDT": 0.0, "NEAR/USDT": 0.0, "ZEC/USDT": 0.0, "DOT/USDT": 0.0, "AVAX/USDT": 0.0, "FIL/USDT": 0.0}';

-- A pause must not trap an open live position: reduce-only closes stay allowed.
UPDATE config_settings
SET value = 'true',
    description = 'Real reduce-only closes stay allowed while the module is paused or the kill switch is on.'
WHERE config_type = 'futures_risk' AND key = 'reduce_only_close_when_paused' AND value = 'false';

COMMIT;
