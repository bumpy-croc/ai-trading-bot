# Trading with or against the crowd on Binance futures: results

**Date**: 2026-12-01
**Status**: COMPLETE at the design stage. No candidate qualified, so the exam was not run and the 2025-01..2026-10 window was not touched by this idea. H0.
**Prereg**: [2026-12-01_crowd-positioning-prereg.md](2026-12-01_crowd-positioning-prereg.md), pushed as `f1092ce` before the script existed; Amendment 1 pushed as `ab49ee6` after the first design run and before the second. Thresholds unchanged.
**Script**: `experiments/strategy_search/positioning.py download --raw DIR`, then `design --raw DIR` (pandas, numpy).
**Raw output**: `experiments/strategy_search/results/positioning_design.json`, `positioning_shortlist.json` (empty). The first design run, before the amendment, is in the repository history at `ab49ee6`.
**Determinism**: each design run was made twice, output byte-identical.
**Data**: 174,766 contract-days from Binance's `metrics` archive for the 254 contracts that were ever among the 30 most liquid; no file missing or failed.

## Verdict in plain words

1. **No rule built on how Binance's customers are positioned cleared the bar.** Twenty candidates were run (five scores, each as written and reversed, each with and without the effect of coin size removed). The shortlist needed a Sharpe ratio of 0.7 in the fit period and 0.3 in 2024. None had both.
2. **"Bet against the crowd" is mostly "own large coins, short small ones".** Small-coin accounts are always more one-sidedly long, so ranking coins by the crowd's lean ranks them by size. With size taken out, betting against the crowd made 13.5% a year over 2022-2024, all of it in 2023 (-1.5%, +38.8%, +5.9% by year), and its 2024 Sharpe ratio was 0.19.
3. **Following the large traders worked in one year.** Size-neutral, it made +52.7% in 2023 and about nothing in 2022 and 2024.
4. **One signal does carry information, and too little of it.** Coins with more aggressive buying than selling over the past week did slightly better the following week in all three years (rank correlation 0.07, t-statistic 3.6 to 4.0). Traded as a long-short book it earned 9.0% a year after costs and funding, which is a Sharpe ratio of 0.42 and 0.22 over idle dollars. Costs take 4.6 points a year and the long side pays 3.2 points in funding, because the coins being bought aggressively are the ones whose futures are expensive to hold.
5. **The data is only three years long.** Binance's archive has positioning files from September 2020, but the ratios are filled in for BTC alone until December 2021.

## Design stage (data cut at 2024-12-31)

Sharpe ratios are after costs and funding and in excess of idle dollars (4% a year). "n" marks the size-neutral form (Amendment 1), which is the only form that could be shortlisted. "Return a year" and "largest fall" run from the first position to the end of 2024, at 15% target volatility.

| Id | Score | First position | Fit Sharpe | 2024 Sharpe | Return a year | Largest fall | Worst day | Sharpe before costs | Long / short liquidity rank | Qualifies |
|---|---|---|---|---|---|---|---|---|---|---|
| C1+ | crowd level | 2022-02-01 | -1.60 | -1.25 | -20.7% | 58.6% | -4.7% | -0.66 | 17.3 / 12.6 | no |
| C1- | crowd level | 2022-02-01 | +0.75 | +0.38 | +14.1% | 14.5% | -5.9% | +0.73 | 12.6 / 17.3 | not eligible |
| C1n+ | crowd level | 2022-02-01 | -1.66 | -1.08 | -20.1% | 57.8% | -5.1% | -0.49 | 15.0 / 16.0 | no |
| C1n- | crowd level | 2022-02-01 | +0.80 | +0.19 | +13.5% | 16.6% | -5.9% | +0.56 | 16.0 / 15.0 | no |
| C2+ | crowd change | 2022-02-22 | -0.78 | -2.81 | -20.2% | 53.2% | -5.8% | -0.81 | 14.2 / 15.4 | no |
| C2- | crowd change | 2022-02-22 | -0.28 | +1.73 | +9.0% | 17.1% | -3.9% | +0.89 | 15.4 / 14.2 | no |
| C2n+ | crowd change | 2022-02-22 | -1.15 | -2.75 | -23.3% | 55.9% | -6.6% | -1.08 | 14.7 / 15.5 | no |
| C2n- | crowd change | 2022-02-22 | +0.11 | +1.71 | +14.0% | 13.4% | -3.5% | +1.17 | 15.5 / 14.7 | no |
| C3+ | large traders against the crowd | 2022-06-14 | +0.60 | +0.18 | +10.7% | 15.7% | -4.9% | +0.54 | 12.2 / 18.3 | no |
| C3- | large traders against the crowd | 2022-06-14 | -1.41 | -1.10 | -18.0% | 51.8% | -6.8% | -0.50 | 18.3 / 12.2 | no |
| C3n+ | large traders against the crowd | 2022-06-14 | +1.53 | -0.12 | +20.4% | 10.0% | -4.4% | +0.96 | 15.6 / 16.4 | no |
| C3n- | large traders against the crowd | 2022-06-14 | -2.36 | -0.78 | -24.7% | 58.4% | -7.1% | -0.90 | 16.4 / 15.6 | no |
| C4+ | build-up of bets | 2022-02-01 | +0.14 | -0.57 | +1.1% | 17.1% | -4.7% | +0.48 | 15.7 / 15.9 | no |
| C4- | build-up of bets | 2022-02-01 | -1.37 | -0.88 | -17.3% | 44.4% | -8.3% | -0.45 | 15.9 / 15.7 | no |
| C4n+ | build-up of bets | 2022-02-01 | +0.26 | -0.15 | +4.9% | 15.7% | -5.3% | +0.73 | 16.1 / 15.8 | no |
| C4n- | build-up of bets | 2022-02-01 | -1.56 | -1.32 | -20.8% | 50.5% | -7.3% | -0.70 | 15.8 / 16.1 | no |
| C5+ | aggressive buying | 2022-05-24 | +0.13 | +0.52 | +7.2% | 24.0% | -5.3% | +0.85 | 18.5 / 12.8 | no |
| C5- | aggressive buying | 2022-05-24 | -0.98 | -1.57 | -17.1% | 39.9% | -8.8% | -0.80 | 12.8 / 18.5 | no |
| C5n+ | aggressive buying | 2022-05-24 | +0.42 | +0.22 | +9.0% | 15.7% | -5.4% | +0.92 | 17.0 / 14.1 | no |
| C5n- | aggressive buying | 2022-05-24 | -1.31 | -1.28 | -18.8% | 45.2% | -8.8% | -0.90 | 14.1 / 17.0 | no |

C1- meets the numbers (0.75 and 0.38) and is excluded by Amendment 1 as a bet on large coins against small ones (average liquidity rank 12.6 long, 17.3 short). Its size-neutral form C1n- does not meet them.

The nearest misses by year: C1n- (-1.5%, +38.8%, +5.9%); C3n+ (+4.3%, +52.7%, +0.8%); C2n- (-0.5%, +8.7%, +34.5%); C5n+ (+15.2%, +2.2%, +6.4%). Three of the four made their money in a single year.

## Does the score predict next week's ranking?

Average rank correlation across the universe between the score on Monday and the return from Tuesday's close to the next Tuesday's close.

| Score | Average | t-statistic | Weeks | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|
| C1 crowd level | -0.037 | -2.0 | 153 | -0.060 | -0.028 | -0.023 |
| C1 size-neutral | -0.017 | -1.0 | 153 | -0.046 | -0.010 | +0.002 |
| C2 crowd change | -0.012 | -0.8 | 150 | +0.020 | -0.002 | -0.051 |
| C2 size-neutral | -0.019 | -1.2 | 150 | +0.006 | -0.013 | -0.048 |
| C3 large traders against the crowd | +0.017 | 0.8 | 110 | +0.040 | +0.026 | +0.005 |
| C3 size-neutral | -0.003 | -0.2 | 110 | +0.087 | +0.009 | -0.026 |
| C4 build-up of bets | 0.000 | 0.0 | 151 | -0.016 | +0.022 | -0.008 |
| C4 size-neutral | +0.006 | 0.4 | 151 | -0.004 | +0.019 | +0.001 |
| C5 aggressive buying | +0.070 | 3.6 | 137 | +0.072 | +0.054 | +0.084 |
| C5 size-neutral | +0.075 | 4.0 | 137 | +0.089 | +0.065 | +0.077 |

The crowd's lean stops predicting anything once size is removed. Aggressive buying is the only score with a steady relationship, and it is one of ten looked at.

## How the prereg and the amendment were implemented

- Seven-day averages need five of the seven days; the 28-day average in C2 needs 20.
- A coin needs 35 days of account-ratio data before it can be ranked.
- Size-neutral: each Monday, a straight-line fit of the score on the logarithm of the coin's trailing 30-day median traded value across the universe coins with a score (at least six), keeping the residual.
- The fit period starts on the candidate's first position (the volatility scaling needs 60 days of the rule's own returns first). All twenty candidates had more than 52 weeks of fit period.
- Mechanics checked before the first run: every score computed on data cut at mid-2023 equals the same score computed on the full design data up to that date (no look-ahead).

## Caveats

- **Three years, one exchange.** 2022 was a bear market, 2023 a recovery, 2024 a rise. Each rule has roughly 150 weekly decisions.
- **Twenty candidates.** One clearing a 0.7 Sharpe bar in a two-year fit period by chance is expected; that is what the 2024 check was for, and it did its job on C3n+ (1.53, then -0.12).
- **The aggressive-buying result is a lead, not a finding.** It is the best of ten scores on 137 weeks. A daily version or a longer history might show more; neither was preregistered and neither was run.
- **The exam was not run.** Nothing here says what these did in 2025-26.

## Decision implied by the prereg

- No shortlist: **H0**. Idea closed on historical data. The exam window stays at 18 candidates.
- Nothing is built. The bot stays paused.
