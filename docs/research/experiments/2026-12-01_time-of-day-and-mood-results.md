# Time of day, and mood gauges for timing Bitcoin: results

**Date**: 2026-12-01
**Status**: COMPLETE at the design stage. Nothing qualified, so the exam was not run and the 2025-01..2026-10 window was not touched by these ideas. H0 for both parts.
**Prereg**: [2026-12-01_time-of-day-and-mood-prereg.md](2026-12-01_time-of-day-and-mood-prereg.md), pushed as `1174d49` before the script existed. Rules, costs and thresholds unchanged.
**Script**: `experiments/strategy_search/quick_checks.py design --raw DIR` (pandas, numpy).
**Raw output**: `experiments/strategy_search/results/quick_design.json`, `quick_shortlist.json` (empty).
**Determinism**: run twice, output byte-identical.

## Verdict in plain words

1. **The time-of-day effect is real and is smaller than the fee.** From February 2020 to December 2024, buying at 21:00 UTC and selling at 23:00 earned 8.3 basis points a day in BTC and 9.3 in ETH before costs, which is 33% and 37% a year. A round trip costs 12 basis points. After costs the rule lost 13.9% a year in BTC and 11.8% in ETH.
2. **It has been shrinking.** The 21:00 hour averaged 9.6 bp in BTC up to mid-2022 and 0.4 bp afterwards; the 22:00 hour went from 2.4 to 4.6. The two hours together fell from about 12 bp a day to about 5.
3. **Even with resting orders that always filled** (4 bp for the round trip, which no real account gets, because resting orders fill least often when the price is running away), the Sharpe ratio is 0.68, under the 0.7 needed.
4. **Mood gauges: nothing that can be told from luck.** Buying extreme fear and selling extreme greed did worse than holding. Holding Bitcoin only while stablecoins are growing was slightly better than holding (Sharpe 0.90 against 0.75) but not by the margin required, and still fell 65%. The holders'-losses gauge looks excellent (60% a year, largest fall 36%) on three decisions in seven years, which is three observations.

## Part 1. Time of day (2020-02-01 to 2024-12-31)

| Rule | Coin | Before costs, bp a day | Before costs, a year | After 12 bp, a year | Sharpe after 12 bp | After 4 bp, a year | Sharpe after 4 bp | Qualifies |
|---|---|---|---|---|---|---|---|---|
| H1 | BTC | 8.3 | +33.4% | -13.9% | -0.99 | +15.3% | 0.68 | no |
| H2 | ETH | 9.3 | +36.7% | -11.8% | -0.61 | +18.2% | 0.68 | no |

By year, after the 12 bp cost: BTC +14.4%, -1.3%, -44.4%, -19.4%, -5.6% (2020 to 2024); ETH +8.8%, +24.4%, -53.4%, -21.2%, +8.9%. Before costs BTC was positive in four of the five years (+71%, +53%, -14%, +25%, +46%).

Average return by hour, basis points, whole period (t-statistic in brackets), the hours beyond 2 only: BTC 21:00 +4.9 (2.7), 22:00 +3.5 (2.2); ETH 21:00 +5.0 (2.4), 22:00 +4.3 (2.1). Two of 24 hours are beyond 2 in each coin where chance gives 1.2, and they are the two the published study named, so this is a replication, not a coincidence. The hour after (23:00) averages -3.1 bp in BTC.

The hourly bars start on 2020-02-01, a month later than the prereg states.

## Part 2. Mood gauges (2018-03-01 to 2024-12-31)

| Rule | Return a year | Sharpe over idle dollars | Largest fall | Switches into Bitcoin | Days in Bitcoin | Qualifies |
|---|---|---|---|---|---|---|
| Holding Bitcoin | 36.7% | 0.75 | 76.7% | 0 | 100% | yardstick |
| G1 buy fear, sell greed | 0.5% | 0.22 | 72.9% | 5 | 71% | no |
| G2 stablecoins growing | 47.3% | 0.90 | 65.0% | 25 | 69% | no (edge 0.15, fall over 50%) |
| G3 holders' losses | 60.4% | 1.31 | 35.5% | 3 | 43% | no (three decisions) |

G1 bought the fear of 2018 and of 2022 early and sat through both falls (-65% in each year). G3 made three purchases, in late 2018, in the 2020 crash and in 2022, each near a low; three well-timed purchases in two cycles is what the folklore around this gauge was built on, and it is not more evidence than that.

## Caveats

- **The time-of-day effect before costs is the strongest regularity this programme has found** (t-statistic about 3.5 on the two hours together, in both coins, replicating a published result). It is not tradable at retail fees. An account paying under about 3 bp for a round trip could not be ruled out by this test; no retail account pays that for an order that must fill at a set time.
- **G3 could not be tested, not "failed on returns".** The shortlist rule excluded it for too few decisions, as the prereg said it would be for any rule that rarely switches.
- **The exam was not run**, so nothing here says what these did in 2025-26.

## Decision implied by the prereg

- No shortlist: **H0** for both parts. The exam window stays at 18 candidates.
- Nothing is built. The bot stays paused.
