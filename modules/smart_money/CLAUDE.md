# Smart money

Advisory only: no keys, no broadcast code. EVM chains only.

Each tick (`poll_interval_seconds`, 300):
1. **Ingest** large swaps on the top DexScreener pairs per chain into
   `smart_money_wallet_events` (buyer = transaction sender).
2. **Mark** forward returns at `forward_horizons_minutes` for events and for our own signals.
3. **Score** wallets into `smart_money_wallet_scores`.
4. **Signal** when enough scored wallets buy the same token (`smart_money_signals`).

## Reading logs
- `eth_getLogs` spans adapt per endpoint: 450 blocks, halved on a range complaint
  down to 10, remembered for 6 h. An endpoint that refuses even that is skipped here
  for 6 h but not reported as failing. At most 60 log calls per chain and tick.
- The cursor moves only over blocks actually read.
- Tokens with unknown decimals are skipped. WETH and stablecoins are not signals.

## Scoring
- No look-ahead: a buy counts only after its longest horizon has passed. A mark is taken
  near its horizon or closed as missing, never filled in with a later price.
- Buys of one token on one UTC day are one bet. Hit rate and return shrink towards
  "no skill" (0.5) while the sample is small.
- Crowded clusters lose strength (`crowding_soft_cap_wallets`).
- Sender attribution also picks up bots and routers. Treat signals as research; their
  own forward returns are in `smart_money_signals.details`.

In production the older version scored 577 wallets and emitted no signal in 708 ticks.
There is no evidence of edge yet.

Settings: `config_type='smart_money'` (migration 133). Needs an endpoint per chain that
serves `eth_getLogs`. Health: `SMART_MONEY_HEALTH_PORT` (8105), 503 when ticks stop.
Stops for `logs/.killswitch` and `logs/.pause_smart_money`. Logs: `logs/smart_money/`.
Self-test: `python -m modules.smart_money.core.cluster_scorer`.
