# Strategy research: what the data says

**Short version**
- `stat_arb` (pairs) has no edge. Before costs a trade makes between -4 and +7 basis points; costs are 14. It lost in both periods, with or without repaired exits. Its live path was removed. Leave the module off.
- No strategy here is proven. The best one for perps, a blend of trend, momentum and funding carry, made money in both periods (Sharpe 0.92 and 0.98), but after correcting for how many ideas were tried the odds that this is skill are 30% to 72%, not the usual 95%.
- That blend now runs as `modules/trend_desk`, on paper only, to collect honest forward results. It has no code that can place an order.
- Nothing here promises a profit. If the blend's true Sharpe is 0.95, it takes about four years of results to show that at two standard errors. A good or bad quarter proves nothing.

## Data and method
- 20 USDT perpetuals on Binance, 1-hour candles and actual funding, 2022-01 to 2026-11, from the public archive. Spot candles for the same symbols for cash and carry.
- In sample: to 2024-12. Out of sample: 2025-01 to 2026-11. Results start 2022-04 because the signals need 84 days of history.
- Costs on every fill: 5 bp fee, 2 bp slippage. Spot fee 10 bp. Funding is charged at the rate and hour it was settled. The stat_arb module itself assumes 8.5 bp per fill, so its own ledger looks worse than the table.
- No look-ahead: a decision at 00:00 UTC sees closes up to the previous day and funding settled before 00:00; it fills at the next bar's open. A test rewrites the future and checks that past results do not move.
- `run_strategy` calls `target_weights` and `Book` from `modules/trend_desk/core`, the code the module runs. A test feeds the same market through the running engine and gets the same equity. A separate pandas calculation gave the same Sharpe to within 0.001.

## What was tried
Fixed before the first run, one parameter set each, no tuning afterwards:
1. stat_arb as shipped.
2. stat_arb with repaired exits: hedge ratio kept from entry, entry gates not used as exits.
3. Trend long/short: average sign of the 7, 28 and 84 day return, divided by volatility.
4. The same, long only.
5. Cross-sectional momentum: 28 day return, linear rank weights, equal money long and short.
6. Funding carry on perps: long low 7 day funding, short high, linear rank weights, equal money each side.
7. Equal-risk blend of 3, 5 and 6.
8. Cash and carry: long spot, short perp in up to five symbols whose 7 day funding is above 10% a year; closed when it turns negative.

Strategies 3 to 7 aim for 15% yearly volatility, at most 2x gross, at most 25% in one symbol.

**The selection rule failed, and the blend was picked after seeing the results.** The rule written into the code beforehand was "best in-sample Sharpe". It chose trend long only, which then lost out of sample (Sharpe -0.70); the runner-up, cross-sectional momentum, went to 0.03. The blend was third in sample. It is shipped because combining weak, different signals is the standard defence against exactly that, and because it held up in both periods. But that choice used the out-of-sample column, so 0.98 is not an unbiased estimate. Only new data can be.

## Results

Data: 20 symbols, 2022-01-01 to 2026-11-30

### stat_arb

Per-trade columns are basis points of the pair's $200 notional.

| version | sample | trades | win rate | gross | funding | cost | net | net PnL | Sharpe | max DD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| as shipped | in | 1629 | 54.2% | -3.6 | 0.6 | -14.0 | -17.0 | -$554 | -2.01 | -66.9% |
| as shipped | out | 1200 | 56.5% | 7.0 | 0.3 | -14.0 | -6.7 | -$161 | -1.20 | -28.4% |
| repaired exits | in | 1715 | 47.3% | 0.1 | 0.4 | -14.0 | -13.5 | -$463 | -1.81 | -65.7% |
| repaired exits | out | 1302 | 48.2% | 5.5 | 0.2 | -14.0 | -8.3 | -$217 | -1.64 | -36.9% |

| version | sample | exit | trades | avg hours | gross PnL | net PnL |
| --- | --- | --- | --- | --- | --- | --- |
| as shipped | in | hard_z_stop | 360 | 12 | -$1065 | -$1163 |
| as shipped | in | mean_revert | 1092 | 28 | $1372 | $1080 |
| as shipped | in | pair_retest_fail | 80 | 22 | -$81 | -$101 |
| as shipped | in | time_stop | 97 | 96 | -$343 | -$370 |
| as shipped | out | hard_z_stop | 221 | 14 | -$614 | -$675 |
| as shipped | out | mean_revert | 880 | 27 | $1004 | $763 |
| as shipped | out | pair_retest_fail | 25 | 22 | -$39 | -$46 |
| as shipped | out | time_stop | 74 | 96 | -$183 | -$203 |
| repaired exits | in | hard_z_stop | 856 | 18 | -$1770 | -$2006 |
| repaired exits | in | mean_revert | 775 | 23 | $1748 | $1543 |
| repaired exits | in | time_stop | 84 | 96 | $26 | $0 |
| repaired exits | out | hard_z_stop | 617 | 20 | -$1003 | -$1174 |
| repaired exits | out | mean_revert | 648 | 24 | $1157 | $978 |
| repaired exits | out | time_stop | 37 | 96 | -$11 | -$21 |

### Portfolio candidates, net of all costs

| candidate | IS Sharpe | IS CAGR | IS vol | IS max DD | OOS Sharpe | OOS CAGR | OOS vol | OOS max DD | turnover/yr | costs/yr | funding/yr | avg gross |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| trend long/short | 0.36 | 5.0% | 18.1% | -26.1% | 0.33 | 4.0% | 15.8% | -14.7% | 96x | 6.8% | -1.1% | 0.47 |
| trend long only | 1.16 | 19.6% | 16.5% | -13.9% | -0.70 | -10.4% | 14.2% | -22.6% | 46x | 3.2% | -0.9% | 0.26 |
| cross-sectional momentum | 1.16 | 19.3% | 16.4% | -15.7% | 0.03 | -0.9% | 17.2% | -24.6% | 92x | 6.4% | -0.2% | 0.95 |
| funding carry, perps | 0.13 | 0.7% | 17.3% | -27.9% | 0.75 | 12.2% | 17.3% | -18.4% | 101x | 6.9% | 7.6% | 1.20 |
| blend of the three | 0.92 | 15.8% | 17.7% | -22.5% | 0.98 | 17.4% | 18.0% | -15.6% | 114x | 7.9% | 3.2% | 0.89 |
| cash and carry, spot vs perp | 4.65 | 5.7% | 1.2% | -1.6% | 3.07 | 0.9% | 0.3% | -0.5% | 8x | 0.8% | 4.3% | 0.84 |

### Return by calendar year (Sharpe)

| candidate | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | --- | --- | --- | --- |
| trend long/short | 10.3% (0.91) | 6.1% (0.39) | -2.2% (-0.06) | -3.1% (-0.13) | 11.2% (0.79) |
| trend long only | -10.6% (-0.81) | 32.4% (1.86) | 38.3% (1.98) | -11.9% (-0.83) | -7.9% (-0.55) |
| cross-sectional momentum | 18.6% (1.55) | 31.0% (1.71) | 4.7% (0.35) | 18.0% (1.08) | -16.8% (-1.03) |
| funding carry, perps | -10.5% (-0.79) | -13.4% (-0.78) | 31.7% (1.61) | 13.6% (0.80) | 9.7% (0.69) |
| blend of the three | 10.4% (0.93) | 6.3% (0.41) | 27.6% (1.49) | 36.1% (1.77) | -0.1% (0.08) |
| cash and carry, spot vs perp | 1.6% (1.06) | 5.3% (10.27) | 9.0% (12.85) | 1.4% (3.89) | 0.4% (1.89) |

### Deflated Sharpe

Trials here: 8. Trials including the futures work on the same files: 118.
Dispersion across trials: pure sampling noise 0.46, observed 1.75 (inflated by the two pairs-trading losers).

| strategy | Sharpe, full period | P(SR>0) | DSR noise, N=8 | DSR noise, N=118 | DSR observed, N=8 | DSR observed, N=118 | P(SR>0), out of sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stat_arb as shipped | -1.72 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.046 |
| stat_arb repaired exits | -1.73 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.011 |
| trend long/short | 0.35 | 0.770 | 0.244 | 0.036 | 0.000 | 0.000 | 0.674 |
| trend long only | 0.47 | 0.843 | 0.326 | 0.057 | 0.000 | 0.000 | 0.168 |
| cross-sectional momentum | 0.68 | 0.930 | 0.507 | 0.133 | 0.000 | 0.000 | 0.518 |
| funding carry, perps | 0.38 | 0.797 | 0.263 | 0.039 | 0.000 | 0.000 | 0.854 |
| blend of the three | 0.95 | 0.978 | 0.717 | 0.297 | 0.000 | 0.000 | 0.913 |
| cash and carry, spot vs perp | 3.87 | 1.000 | 1.000 | 1.000 | 0.961 | 0.186 | 0.999 |
| *Sharpe that luck alone would reach* |  | 0.00 | 0.68 | 1.20 | 2.55 | 4.53 | 0.00 |

The rule (best in-sample Sharpe) selects `trend long only`: out-of-sample Sharpe -0.70.

### Stress tests of `blend of the three`

| case | IS Sharpe | IS max DD | OOS Sharpe | OOS max DD |
| --- | --- | --- | --- | --- |
| base | 0.92 | -22.5% | 0.98 | -15.6% |
| double costs (14 bps) | 0.51 | -23.5% | 0.50 | -18.5% |
| slippage 10 bps | 0.45 | -23.6% | 0.43 | -18.9% |
| fills one hour late | 0.92 | -21.3% | 0.94 | -16.1% |
| fills twelve hours late | 0.96 | -21.9% | 0.74 | -16.7% |
| no rebalance band | 0.78 | -22.7% | 0.89 | -15.4% |
| without the most helpful symbol | 0.80 | -25.5% | 0.51 | -19.4% |
| target vol 10% | 0.92 | -15.5% | 0.99 | -10.7% |
| target vol 25% | 0.95 | -34.3% | 0.90 | -24.7% |

Twelve random halves of the universe: in-sample Sharpe median 0.58 (-0.14 to 1.16), out-of-sample median 0.57 (-0.67 to 0.99).

Daily correlation of `blend of the three` with BTC: -0.26. Worst day -10.5%, best day 6.1%, positive months 57.1%.

### Futures engine replay (`research/futures_replay.py`)

The futures module's own code, hour by hour, on $10k fixed capital. Taker fee 5 bp, slippage as in the engine, actual funding.

| Period | Max positions | Trades | Net | PF | Sharpe | Max DD | Best five trades' share |
|---|---|---|---|---|---|---|---|
| 2022-04 to 2024-12 (in sample) | 5 | 156 | +$8,006 | 2.73 | 1.50 | 6.8% | 70% |
| 2025-01 to 2026-11 (out of sample) | 5 | 144 | +$3,537 | 1.78 | 1.54 | 8.6% | 68% |
| 2025-01 to 2026-11 (out of sample) | 10 | 364 | +$2,948 | 1.29 | 1.02 | 15.4% | 95% |

Few trades carry the result, the symbols are today's survivors and the later period was viewed more than once. Promising, not proven.

## Reading the tables
- **stat_arb.** Mean-reverting exits win often and small; hard stops take it all back. Repairing the exits moves losses between rows without creating an edge. No threshold was tuned to look for one.
- **Cash and carry is real but no longer pays.** Almost no risk in the test, yet 0.9% a year out of sample on locked capital is less than cash earns. Its very high Sharpe ignores that, and ignores exchange failure, which is the actual risk. Worth watching (`modules/basis_desk`) for years like 2023 and 2024; not worth running now.
- **The blend depends on low costs.** At double costs or 10 bp slippage its Sharpe halves. It depends on breadth: random halves of the universe range from -0.67 to 0.99. In 2026 it made nothing. Its worst day was -10.5%, far beyond what a 15% volatility target suggests.
- **Survivorship.** The universe is perps that still trade in 2026. Long/short books suffer less from that bias than long-only ones, but it flatters every row.
- **Overlap.** `modules/futures_trading` trades a discrete version of trend plus carry, developed on the same files with about 110 variants looked at. The columns with N=118 include them. The two books are not independent evidence and will lose money at the same time.

## Decisions
| strategy | decision |
| --- | --- |
| stat_arb | Park. Paper only, live code deleted, keep `STAT_ARB_MODULE_ENABLED=false`. |
| blend | Shadow measurement in `modules/trend_desk`. No live path. |
| cash and carry | Not built. Funding is too low to beat cash. |
| the others alone | Rejected: each fails in at least one period. |

Reconsider trend_desk for real money only after at least a year of paper results whose Sharpe, costs and funding are in line with this table, and then small.

## Run it again
```
python -m research.data --dir research/data          # about 220 MB on disk
python -m research.run  --dir research/data          # about two minutes; prints every table above
```
`--kinds 1h,fund` with `--no-spot` skips the spot files.
