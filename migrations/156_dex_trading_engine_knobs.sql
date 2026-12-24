-- DEX engine knobs. The engine reads these rows directly at start and before
-- every discovery cycle, so an edit takes effect without a restart.
-- Existing rows are never overwritten.

INSERT INTO config_settings
    (config_type, key, value, value_type, description, is_editable, requires_restart)
VALUES
    ('dex_trading', 'max_round_trip_cost_pct', '0.04', 'float',
     'Skip an entry when buying and selling back at an unchanged price would lose more than this fraction (LP fee, price impact, token tax, gas). 0.04 = 4%.',
     TRUE, FALSE),
    ('dex_trading', 'loss_reentry_cooldown_minutes', '360', 'int',
     'After a losing trade, do not buy the same token again for this long. Paper history to 2026-07: re-entries after a loss averaged -4.6% (17 trades).',
     TRUE, FALSE),
    ('dex_trading', 'min_token_age_minutes', '15', 'int',
     'Pairs younger than this, or of unknown age, are not bought.',
     TRUE, FALSE),
    ('dex_trading', 'max_price_outage_minutes', '30', 'int',
     'Minutes without a price before a position is treated as unpriceable: a pool that vanished while the price API works is closed at zero value; a live position is sold on-chain.',
     TRUE, FALSE),
    ('trading', 'min_vol_liq_ratio', '0.05', 'float',
     'Pairs with a 24h volume below this multiple of their liquidity are ghost pools and are skipped.',
     TRUE, FALSE)
ON CONFLICT (config_type, key) DO NOTHING;
