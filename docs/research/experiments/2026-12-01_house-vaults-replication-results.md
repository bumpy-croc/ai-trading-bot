# Being the house, part two: a repeat on unseen pools, and the price of the risk. Results

**Date**: 2026-12-01
**Status**: COMPLETE. Part A: the basket HA of twelve unseen pools **PASSES** its one look at 2025-26. Part B: money left on venues of this kind has lost about 5% a year to exploits. The 2025-01..2026-10 window has now faced 24 candidates.
**Prereg**: [2026-12-01_house-vaults-replication-prereg.md](2026-12-01_house-vaults-replication-prereg.md), pushed as `995fa0c` before the script was extended and before any of these pools' prices was downloaded. Rules, costs and thresholds unchanged.
**Scripts**: `experiments/strategy_search/house.py alt-download | alt-design | alt-exam --raw DIR` and `house_risk.py download | run --raw DIR` (both committed as `a3f3f53` before their first run; design result `cb5d9cc` before the exam). The first test's output is byte-identical after the script was extended.
**Raw output**: `experiments/strategy_search/results/house_alt_design.json`, `house_alt_shortlist.json`, `house_alt_exam.json`, `house_risk.json` (with every event).
**Determinism**: every stage run twice, output identical.

## Verdict in plain words

1. **The result repeats.** Twelve other pools on GMX, none of them looked at before, hedged by the same rule: 13.1% a year in 2025-26, largest fall 3.1%, +13.4% in 2025 and +10.5% in the first ten months of 2026, 20 of 22 months positive. The t-statistic is 3.58 against a bar of 2.87. Every one of the twelve made money over the window. The earnings come from the mechanism, not from two lucky pools.
2. **The risk now has a measured price: about 5% of deposits a year.** Across every futures venue DefiLlama tracks, money left on a venue holding at least $20m lost 5.2% a year to exploits from 2021 to 2026 (4.0% weighted by size; 3.7% leaving out one doubtful entry). It does not arrive as 5% a year. It arrives as nothing for years and then most of the money: Mango in 2022 (all of it), Drift in April 2026 (91%), Ostium in July 2026 (44%).
3. **Put together: about 9 points a year over idle dollars before the risk, about 4 after it, in an average period.** 13% earned, less 5% expected loss, is about 8% against 4% for idle dollars.
4. **Right now the pay does not cover the risk.** The pace over the 60 days to the end of October was 7.2% a year for the first basket and 5.9% for this one. Less the 5% risk, that is under what idle dollars pay.
5. **A simple switch on recent pay did not help in the past.** Holding the first basket only when its last 60 days ran above 12% a year would have held it half the time and made 9.5% a year instead of 12.8%. Recent pay is a weak guide to next month's pay. The switch is recorded forward anyway, as preregistered, but it is not a discovery.

## Part A. Design stage (first usable day to 2024-12-31)

Sixteen pools met the data rules (one, LINK/USD [ETH-USDC], had no prices before 2024-07 and was left out). Twelve qualified:

| Pool | From | Return a year | Volatility | Sharpe | Largest fall | Qualifies |
|---|---|---|---|---|---|---|
| NEAR | 2024-04-01 | 29.2% | 6.5% | 3.36 | 1.4% | yes |
| OP | 2024-04-15 | 44.5% | 12.2% | 2.76 | 5.3% | yes |
| ARB | 2023-10-30 | 27.2% | 8.6% | 2.38 | 2.1% | yes |
| DOGE | 2023-11-20 | 28.2% | 8.9% | 2.39 | 3.0% | yes |
| XRP | 2023-11-20 | 10.6% | 12.7% | 0.55 | 17.6% | no |
| LINK | 2023-10-30 | 38.3% | 7.7% | 3.76 | 2.3% | yes |
| UNI | 2023-10-30 | 14.7% | 10.5% | 0.98 | 7.8% | no |
| GMX | 2024-07-01 | -1.7% | 7.5% | -0.72 | 6.2% | no |
| AAVE | 2024-04-01 | 17.6% | 12.0% | 1.08 | 4.2% | yes |
| BNB | 2024-04-15 | 21.4% | 4.8% | 3.22 | 1.9% | yes |
| LTC | 2023-11-20 | 15.5% | 7.1% | 1.51 | 5.3% | yes |
| AVAX | 2024-04-15 | 42.8% | 7.5% | 4.27 | 1.7% | yes |
| ETH, single coin | 2024-05-13 | 15.4% | 5.7% | 1.85 | 2.1% | yes |
| BTC, single coin | 2024-05-13 | 16.0% | 4.9% | 2.26 | 1.7% | yes |
| ATOM | 2024-04-01 | 15.1% | 10.6% | 1.01 | 12.0% | no |
| SOL | 2023-10-30 | 24.5% | 10.2% | 1.82 | 8.6% | yes |

HA over the design period: 26.3% a year, largest fall 1.9%. As with the first test these are months of a boom and are not what the pools pay.

## Part A. Exam (2025-01-01 to 2026-10-31), HA, one look

| | Return a year | Volatility | Largest fall | Worst day | Worst month | t-statistic, monthly (bar 2.87) | 2025 | 2026 | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **HA, twelve pools** | **13.1%** | 6.7% | 3.1% | -2.7% | -0.7% | **3.58** | +13.4% | +10.5% | **PASS** |

By pool, return a year in the window: AVAX 25.8%, ARB 18.7%, LINK 17.5%, LTC 16.8%, SOL 15.5%, OP 12.7%, DOGE 12.3%, ETH single 9.7%, NEAR 6.9%, BTC single 6.4%, BNB 5.9%, AAVE 5.0%. All positive over the window; AAVE lost 6.4% in 2026. Single pools are rough (falls of up to 22%); the basket is smooth because their bad months do not coincide.

By quarter, HA: 2025 +3.9%, +2.4%, +4.8%, +1.8%; 2026 +2.9%, +5.1%, +0.4%, and +1.8% for October alone.

Where it came from (average across the twelve, sums of daily returns before dividing by capital): 2025 pools +5.6%, hedges +7.5%, funding +2.1%; 2026 pools +7.8%, hedges +3.0%, funding +1.0%. An equal-weight holding of the same coins lost 45% in 2025. HA's monthly returns have a slope of -0.03 against those coins: the hedge removed the market, and slightly more than removed it. Across the crash of 9 to 12 October 2025 HA lost 1.5%.

Half in each basket (description only, not a candidate): 13.0% a year, largest fall 2.0%.

## Part B. What exploits have cost

358 futures protocols have a deposit history; 61 ever held $20m. Between 2021-01 and 2026-11 they add up to 67 protocol-years at risk, with 13 exploit events.

| Measure | A year |
|---|---|
| Loss rate, each protocol counted equally | 5.2% |
| The same, ignoring returned funds | 5.6% |
| Weighted by deposits | 4.0% |
| Leaving out the Mirror entry of May 2022 (see below) | 3.7% |
| Protocols under two years old (46 protocol-years, 9 events) | 5.5% |
| Protocols over two years old (21 protocol-years, 4 events) | 4.4% |
| Chance in a year of losing 40% or more | about 1 in 17 to 1 in 22 |

| Date | Venue | Taken | Returned | Deposits before | Loss |
|---|---|---|---|---|---|
| 2021-10 | Mirror | $90m | 0 | $1,666m | 5.4% |
| 2022-05 | Mirror | $2m | 0 | $0.3m | counted 100% |
| 2022-09 | GMX v1 | $0.6m | 0 | $389m | 0.1% |
| 2022-10 | Mango Markets | $115m | 0 | $110m | 100% |
| 2023-05 | Level | $1.1m | 0 | $41m | 2.7% |
| 2023-06 | Keep3r | $0.2m | 0 | $27m | 0.8% |
| 2023-11 | dYdX v3 | $9m | 0 | $384m | 2.3% |
| 2024-07 | dYdX v3 | about 0 | 0 | $463m | 0.0% |
| 2025-04 | KiloEx | $7.5m | $6.8m | $42m | 1.8% |
| 2025-07 | GMX v1 | $42m | $40m | $482m | 0.4% |
| 2026-04 | Drift | $295m | 0 | $323m | 91% |
| 2026-07 | Ostium | $24m | 0 | $55m | 44% |
| 2026-11 | Arcus | $2.2m | $2.2m | $64m | 0.0% |

What to hold against these figures:

- **The Mirror entry of May 2022 is an artefact of the rule.** Mirror's deposits collapsed with the Terra stablecoin days before a small exploit, so the rule divides $2m by $0.3m. The depositors did lose nearly everything, but to the stablecoin, not the exploit. With it the rate is 5.2%; without it 3.7%.
- **Being old did not protect.** Drift was over four years old and held $323m.
- **Three events are nearly the whole rate.** Mango, Drift and Ostium. A measure built on three events is a rough price.
- **Missed by the matching**: Lighter's exploit of November 2026 ($10m, about 1% of its deposits) is in DefiLlama's list under a protocol entry outside the "Derivatives" class. Small.
- **Not in the measure at all**: a stablecoin failing (the Mirror case), a venue's own token collapsing, and losses on a third venue where a pool token was parked (the JLP taken from Drift).
- **GMX specifically**: two exploits in four years, 0.1% and 8.7% of deposits taken, the second almost all returned. HA is entirely on GMX; the twelve pools share one set of contracts, so for this risk they are one pool.

## What follows from the two parts

- Earned in 2025-26: 12.8% (first basket), 13.1% (this one). Idle dollars: 4%. Measured risk: about 4% to 5%.
- **Worth holding when the pace is above about 12% a year** (idle dollars 4, plus risk 5, plus a margin of 3), which was the preregistered rule.
- Pace over the last 60 days of October 2026: 7.2% and 5.9%. **Not worth holding now.**
- The same rule applied to the past (description only): the first basket would have been held 49% of the days and made 9.5% a year instead of 12.8%. In a period with no exploit at these three venues, stepping aside cost money. Its value is the exposure it avoids, which the past sample cannot show.

## Forward record

No money. Nothing is deposited anywhere.

- **HA** joins the forward record of the first basket: `house.py` as committed at `a3f3f53`, the twelve pools in `house_alt_shortlist.json`, from 2026-11-01, interim 2027-02-08, verdict 2027-05-26, read the same way (holds = annual pace at least 7%, largest fall at most 5%, no loss event at the venue).
- **The pay rule** is recorded beside both baskets as a second line: in the basket while its trailing 60-day pace is at least 12.2% a year, otherwise idle dollars at 4%.
- **Before any money**: Alex's decision on whether about 4 points a year over idle dollars, on average, is worth a risk that arrives as a rare large loss, and on how much of the account any one venue may hold.

## Not tested, and why

A basket across more venues is what would actually reduce the risk, and it cannot be tested on past data today: Lighter's pool has history only from 2025 and rationed deposits; dYdX's public vault history covers 90 days; Gains Network's price series is wrong; the pools that failed (Mango, Level, Drift's vaults) left no usable price series, which is the survivorship problem in one sentence. Part B is the substitute: it counts the failures the price series cannot.

## Decision implied by the prereg

HA PASS: reported to Alex with the measured risk beside it; forward paper record. The bot stays paused.
