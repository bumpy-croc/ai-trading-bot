# Following traders with a proven record (Hyperliquid vaults): results

**Date**: 2026-12-01
**Status**: COMPLETE at the design stage. No rule qualified, so the exam was not run. H0.
**Prereg**: [2026-12-01_vault-following-prereg.md](2026-12-01_vault-following-prereg.md), pushed as `f1092ce` before the script existed. Rules and thresholds unchanged.
**Script**: `experiments/strategy_search/vaults.py download --raw DIR`, then `design --raw DIR`. Standard library only.
**Raw output**: `experiments/strategy_search/results/vaults_design.json` (every month, with the vaults each rule chose), `vaults_shortlist.json` (empty).
**Determinism**: the design stage was run twice, output byte-identical.
**Data**: the list of 9,481 vaults taken on 2026-12-01 (6,438 closed) and the history of the 3,310 that ever reached $1,000 of value or profit. 3,302 are ordinary vaults with at least three samples; 1,703 of them ever held $10,000.

## Verdict in plain words

1. **None of the three ways of choosing vaults made money for a depositor in the design months, and neither did the average vault.** Over the fifteen months from April 2024 to June 2025 the average vault holding at least $10,000 lost 45% a year for its depositors. The ten with the best last three months lost 21% a year; the ten with the steadiest records lost 45% a year; the ten biggest lost 79% a year.
2. **A vault month is close to a coin toss with large stakes.** Across 1,026 vault-months the median result was 0.0% and 49% were losses. 22% of vault-months lost more than a fifth of the money; 16% gained more than a fifth. The depositor gives up a tenth of the gains and keeps all of the losses.
3. **Past results barely predict the next month.** The rank correlation between a vault's last 90 days and its next month averaged 0.06 (t-statistic 1.4, positive in 9 of 15 months).
4. **Size is not safety.** The largest vaults did worst. Money arrives after a good run, the trader's bets grow with it, and the next fall is taken on the larger sum.

## Design stage: decision dates 2024-03-31 to 2025-05-31 (15 months)

After the trader's 10% share of gains.

| Rule | Return a year | Positive months | Largest fall | Worst month | Qualifies |
|---|---|---|---|---|---|
| V0 every eligible vault | -45.0% | 33% | 56.1% | -30.7% | yardstick |
| V1 hot hands | -21.3% | 53% | 48.6% | -32.0% | no |
| V2 steady record | -45.4% | 47% | 53.8% | -38.5% | no |
| V3 biggest | -79.2% | 40% | 88.2% | -64.3% | no |

Qualifying needed 15% a year, 60% of months positive, a largest fall of at most 25%, and a result ahead of V0. Shortlist: empty.

Eligible vaults per month rose from 28 (March 2024) to 126 (May 2025). Holding periods averaged 26 to 38 days.

## How much the return arithmetic matters

Vault histories are sampled about every 14 days, and deposits and withdrawals between two samples have to be allowed for. The prereg fixed one way (half the net flow added to the starting value). A second way, not preregistered, assumes withdrawals leave at the end of the interval:

| Rule | Preregistered | Withdrawals at the end |
|---|---|---|
| V0 | -45.0% a year | -26.6% |
| V1 hot hands | -21.3% | +142.7% |
| V2 steady record | -45.4% | -41.4% |
| V3 biggest | -79.2% | -71.2% |
| Persistence (rank correlation) | 0.06 (t 1.4) | 0.08 (t 1.9) |

V0, V2 and V3 lose under both. V1 swings from a loss to a very large gain, which means its result is set by a handful of vault-months in which money flowed in or out heavily; the largest single holding-period return under the second method is +1,859%. A figure that changes sign with a bookkeeping assumption is not evidence of anything. Under the preregistered method V1 fails, and under the other it has a largest fall of 40%, which fails the 25% limit as well.

## How the prereg was implemented

- An interval with no change in profit and almost no money in the vault (a closed vault) counts as a return of zero, so a vault that closes inside a holding period stays in the result with whatever it lost before closing.
- An unusable interval (profit changed while the denominator was under $100) breaks a past record, as the prereg says. Inside a holding period it is counted as zero instead of removing the vault, because removing it would use knowledge of the future. There were 7 such intervals in 1,026 vault-months.
- V2 uses the longest unbroken run of usable intervals up to the decision date, which must span 180 days.

## Caveats

- **Coarse data.** Fourteen-day samples and unknown timing of flows inside them. The losses of the average, the steadiest and the biggest are robust to the treatment; the hot-hands result is not measurable with this data.
- **Fifteen months, 28 to 126 vaults.** Small.
- **This says nothing about the exchange's own vault (HLP)**, which is a market-making pool and was measured earlier (about 8% in 2026).
- **The exam was not run**, so nothing here says how vaults did after mid-2025.

## Decision implied by the prereg

- No shortlist: **H0**. Idea closed.
- Nothing is built. The bot stays paused.
