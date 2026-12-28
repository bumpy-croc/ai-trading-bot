# Selling weekly option insurance on BTC and ETH: results

**Date**: 2026-12-01
**Status**: COMPLETE at the design stage. No book qualified, so the exam was not run and the 2025-01..2026-10 window was not touched by this idea. H0.
**Prereg**: [2026-12-01_option-selling-prereg.md](2026-12-01_option-selling-prereg.md), pushed as `42f164a` before the script existed. Rules, costs and thresholds unchanged.
**Script**: `experiments/strategy_search/options.py download --raw DIR`, then `design --raw DIR`. Standard library only.
**Raw output**: `experiments/strategy_search/results/options_design.json`, `options_shortlist.json` (empty).
**Determinism**: the design stage was run twice, output byte-identical.
**Data**: 1,111,282 Deribit option trades in the Friday 08:05-10:05 UTC window, 2019-12-27 to 2026-11-27; daily 08:00 UTC delivery prices. Only entries from 2020-01-03 to 2024-12-20 were priced.

## Verdict in plain words

1. **Selling one-week options lost money in 2020-2024 in all three forms tested.** The premium collected was not larger than the moves it insured against. On BTC the average straddle premium was 6.46% of the coin's price and the average weekly move was 6.46%. On ETH the premium was 7.61% and the move 8.24%.
2. **There was no insurance premium to collect at this horizon, at prices a seller could actually get.** The volatility implied by the prices sellers were paid averaged 58.6% on BTC and 69.1% on ETH. The volatility that followed, measured from the weekly moves, was 65.5% and 83.0%. The published premium is measured on one-month options against day-to-day volatility at mid prices; at one week, at the bid, held to settlement, it was absent.
3. **The losses come from the large weeks.** The week of 6 March 2020 cost a BTC straddle 37% of its notional (price fell 42%, premium 5%). ETH had a 65% weekly move in the period.
4. **Hedging daily removes most of the damage and leaves little.** A BTC straddle hedged once a day earned 7.5% a year on full notional (Sharpe 0.45, largest fall 26.5%, positive in four of five years). ETH hedged lost 11.1% a year. The two-coin hedged book made nothing (-0.5% a year at its size).

## Design stage: entries 2020-01-03 to 2024-12-20 (260 Fridays)

Books hold half their notional in each coin. "Size" is the notional sold each week as a multiple of the account, set so the book's weekly returns have 15% annual volatility in this period.

| Book | Size | Return a year | Sharpe | Largest fall | Worst week | Losing weeks | 2020 | 2021 | 2022 | 2023 | 2024 | Qualifies |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O1 straddle held | 0.31 | -7.0% | -0.40 | 41.0% | -12.4% | 42% | -25.3% | -6.0% | +13.9% | -8.5% | -4.9% | no |
| O2 straddle hedged daily | 0.70 | -0.5% | 0.04 | 27.8% | -11.0% | 44% | -16.4% | +1.9% | +2.9% | +4.0% | +7.0% | no |
| O3 strangle held | 0.44 | -10.6% | -0.66 | 46.0% | -16.1% | 30% | -26.7% | -10.0% | +2.5% | -12.7% | -3.1% | no |

Qualifying needed a Sharpe ratio of at least 0.5 and four positive years of five. Shortlist: empty.

Per coin, on one unit of notional (not decisive):

| Structure | Coin | Return a year | Sharpe | Largest fall | Worst week |
|---|---|---|---|---|---|
| O1 | BTC | -14.7% | -0.08 | 75.4% | -37.4% |
| O1 | ETH | -43.5% | -0.63 | 94.7% | -55.5% |
| O2 | BTC | +7.5% | 0.45 | 26.5% | -10.3% |
| O2 | ETH | -11.1% | -0.29 | 63.0% | -26.2% |
| O3 | BTC | -17.1% | -0.38 | 67.2% | -35.0% |
| O3 | ETH | -35.8% | -0.81 | 89.8% | -50.1% |

## Implied against realised, by year

Implied is the average volatility at which sellers were filled. Realised is from the Friday-to-Friday moves, and from the daily 08:00 prices inside each week.

| Coin | Year | Implied | Realised, weekly moves | Realised, daily | Premium | Average move |
|---|---|---|---|---|---|---|
| BTC | 2020 | 57.9 | 78.7 | 74.6 | 6.38% | 7.53% |
| BTC | 2021 | 82.6 | 82.3 | 82.7 | 9.10% | 8.57% |
| BTC | 2022 | 59.7 | 52.4 | 63.2 | 6.58% | 5.18% |
| BTC | 2023 | 41.1 | 54.9 | 44.2 | 4.53% | 5.17% |
| BTC | 2024 | 51.4 | 51.3 | 51.2 | 5.66% | 5.77% |
| ETH | 2020 | 66.9 | 95.0 | 93.3 | 7.37% | 9.83% |
| ETH | 2021 | 99.5 | 113.4 | 103.3 | 10.96% | 11.83% |
| ETH | 2022 | 75.7 | 79.4 | 85.8 | 8.33% | 7.83% |
| ETH | 2023 | 43.4 | 50.2 | 46.3 | 4.78% | 5.01% |
| ETH | 2024 | 58.9 | 62.1 | 63.9 | 6.49% | 6.80% |

Sellers were paid more than the move in one year of five on BTC (2022) and one on ETH (2022).

## How the prereg was implemented

- **Prices**: in all 260 BTC weeks the at-the-money price came from taker-sell trades. ETH: 233 weeks from taker-sell trades, 20 from all trades less the haircut, 7 skipped for too few trades (all in 2020). In BTC the gap between the median buy and median sell volatility was about half a point in 2022, so the price used is close to mid.
- **Mechanics checked on synthetic paths before the real run**: put-call parity; with realised volatility equal to implied the held straddle loses only its fees (7.5 bp a week) and the hedged one its fees and hedge costs (21 bp), with less than half the spread of outcomes; with realised at 40% against implied 60% the straddle earns the expected third of its premium.
- **Daily prices before March 2020** are missing on some days (Deribit had no daily settlement then); the hedge is held unchanged across a missing day.

## Caveats

- **One horizon.** One-week options sold on Friday morning and held to settlement. The premium that the literature reports is for one-month options hedged continuously. BTC hedged daily was the only positive cell here, which points the same way, but it was not a preregistered candidate, earns 7.5% a year on full notional with a 26.5% fall, and is one cell of six.
- **Losses inside the week are not modelled**, so the real experience would have been worse than shown in the large weeks.
- **The exam was not run.** Nothing here says how option selling did in 2025-26.

## Decision implied by the prereg

- No shortlist: **H0**. Idea closed on historical data. The exam window stays at 18 candidates.
- Nothing is built. The bot stays paused.
