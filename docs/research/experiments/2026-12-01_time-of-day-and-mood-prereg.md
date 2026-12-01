# Time of day, and mood gauges for timing Bitcoin: preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script exists. The data sources were checked for coverage only; no return or signal has been computed. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 12:43 UTC, project thread: "Let's get back to the trading bot - I want to try a bit harder to find a way to make it profitable. What else can we test? Please do some thorough research and let's try some new ideas". Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first".
**Script**: `experiments/strategy_search/quick_checks.py` (`design`, `exam`), outputs `experiments/strategy_search/results/quick_design.json`, `quick_shortlist.json`, `quick_exam.json`.

Two small, cheap checks of claims that are easy to find and that the earlier tests did not cover. Both are expected to fail; they are run so the answer is on record.

## Part 1. Time of day

**Claim**: Bitcoin's gains cluster around 22:00 to 23:00 UTC, when the large stock markets are shut (Quantpedia, on 2015-2022 data from one exchange, costs not reported). Baur and co-authors (2019), on seven exchanges, find such effects do not persist.

**Data**: hourly bars for the BTCUSDT and ETHUSDT perpetuals on Binance. Design 2020-01-01 to 2024-12-31 (halves split at 2022-06-30); exam 2025-01-01 to 2026-10-31.

**Rules**:

- **H1**: every day, buy BTC at 21:00 UTC and sell at 23:00 UTC.
- **H2**: the same in ETH.

Cost: 12 basis points for the round trip (5 bp fee and 1 bp slippage each way). No funding is paid, since the position is closed before the 00:00 settlement. Also reported, never decisive: the same at a 4 bp round trip (resting orders that always fill, which they would not).

**Descriptive**: average return for each of the 24 hours with t-statistics, for each coin and each half, and how many are beyond 2 against the 1.2 expected by chance.

**Shortlist**: Sharpe ratio after the 12 bp cost at least 0.7 over the design period and a profit after costs in both halves.

## Part 2. Mood gauges for timing Bitcoin

**Claim**: buy when others are fearful; buy when new dollars are flowing into crypto; buy when holders are sitting on losses. One doctoral thesis (Sanhueza, 2026) found 4 of 67 such predictors beat a coin flip out of sample.

**Data**: the Fear and Greed index (alternative.me, daily from 2018-02-01); total stablecoins in circulation (DefiLlama, daily); the ratio of Bitcoin's market value to the value at which coins last moved, "MVRV" (Coin Metrics community data, daily from 2011); Bitcoin's daily price (Coin Metrics, 00:00 UTC). Design 2018-03-01 to 2024-12-31; exam 2025-01-01 to 2026-10-31.

**Rules**: each is either fully in Bitcoin or fully in dollars earning 4% a year. A reading on day t sets the position from the close of day t+1. 10 basis points per switch.

- **G1, buy fear**: go into Bitcoin when the index is 25 or below ("extreme fear"); stay until it is 75 or above ("extreme greed"); then dollars until it is 25 or below again.
- **G2, new dollars**: in Bitcoin while the stablecoin total is above its level 30 days earlier.
- **G3, holders' losses**: go into Bitcoin when MVRV is below the lowest fifth of all its readings up to that day (from 2011); stay until it is above the highest fifth of all its readings up to that day.

**Yardstick**: holding Bitcoin throughout.

**Shortlist**: over the design period a rule must (a) have made at least 8 switches into Bitcoin, since fewer decisions than that cannot be told from luck, (b) have a Sharpe ratio at least 0.2 above holding Bitcoin, and (c) have a largest fall of at most 50%.

## Exam (both parts), one look at 2025-01-01 to 2026-10-31

At most two candidates go forward from each part. The window has faced 18 candidates; with n shortlisted in this file the bar is shared across 18 + n.

**PASS**: t-statistic of the mean daily return in excess of idle dollars at or above the bar; at least 10% a year; largest fall at most 20%; positive in 2025 and in 2026. **PROVISIONAL**: everything but the t-statistic. **FAIL**: anything else.

**If nothing is shortlisted the exam is not run and the answer is H0.**

## Decision per outcome

- **No shortlist, or FAIL**: H0, closed.
- **PROVISIONAL or PASS**: forward paper record only.

The bot stays paused in every case.

## Risks of a false result

- **Time of day**: one daily round trip at 12 bp costs 44% a year, so only a very large effect could pass. The effect was published on data that overlaps the design period.
- **Mood gauges**: the design period holds two full Bitcoin cycles. A rule that switches a handful of times has a handful of observations, whatever the number of days. That is why (a) is in the shortlist rule.
- **Revisions**: MVRV and stablecoin totals are today's figures and may have been revised.
- **Not blind**: the author knows Bitcoin fell through most of 2026 and that the Fear and Greed index is at 12 today.
- **Determinism**: each stage is run twice; outputs must match.
