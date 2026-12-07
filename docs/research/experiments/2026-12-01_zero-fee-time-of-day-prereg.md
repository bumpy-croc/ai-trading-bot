# Time of day on a zero-fee venue: preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script exists. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 15:20 UTC, project thread: "Try harder"; 15:21 UTC: "Think outside the box, Do actual research online. Think like an expert trader". These came after the last-round report said the search on past data was complete, so that statement is withdrawn at Alex's instruction. Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first".
**Script**: `experiments/strategy_search/zero_fee.py` (`design`, `exam`), outputs `experiments/strategy_search/results/zero_fee_design.json`, `zero_fee_shortlist.json`, `zero_fee_exam.json`.
**Follows**: [2026-12-01_time-of-day-and-mood-results.md](2026-12-01_time-of-day-and-mood-results.md), [2026-12-01_time-of-day-patient-results.md](2026-12-01_time-of-day-patient-results.md).

## 0. Why

About 75 candidates have failed. Looking back over them as a trader would, the programme found exactly two things that are clearly real before costs, and both were killed by fees and nothing else:

- BTC and ETH gain about 8 basis points between 21:00 and 23:00 UTC on an average day (2020-24, t about 3.5, replicating Padysak and Vojtko 2022). A market round trip on Binance costs 12 bp; resting orders cost 4 bp and left a Sharpe ratio of 0.59.
- Aggressive buying predicts next days' ranking of coins (Sharpe 1.1 before costs); costs were 17% a year.

Every test so far assumed Binance's retail fees. That assumption is no longer forced. Online research on 2026-12-01 (sources in the results file) found perpetual-futures venues that charge retail accounts nothing:

- **Lighter**, standard account: 0 maker and 0 taker on perpetuals, in exchange for a 300 ms delay on taker orders (its own fee page and its public API, both read today: `taker_fee 0.0000`, `maker_fee 0.0000` for BTC and ETH).
- **Paradex**: zero fees on retail web orders since June 2026, but a far thinner book.
- Binance itself ran a zero-fee BTC pair from April to July 2026; that has ended.

Measured on Lighter's live book today at 15:25 UTC (four snapshots): top-of-book spread 0.0 to 0.9 bp in BTC and ETH, and the cost of taking $5,000 at market 0.1 to 0.9 bp from the mid price; $50,000 costs 0.3 to 1.1 bp.

A two-hour trade does not care about 300 ms. So the time-of-day rule, which could never work at 12 bp, costs about 1 to 2 bp here. The buying-pressure rule does not benefit enough (fees were about a third of its costs; the rest is slippage in small coins) and is not retested.

## 1. Hypotheses

**H1**: with costs of 1 bp a side, the time-of-day rule earns at least 10% a year in 2025-01..2026-10 with a largest fall of at most 20%, by enough to tell apart from luck.

**H0**: the effect has kept fading (11.7 bp a day before mid-2022, 4.9 bp after) and is too small or negative in 2025-26 even at near-zero cost, or it lives only in rising markets.

## 2. Data

Hourly bars of the Binance BTCUSDT and ETHUSDT perpetuals (the programme's hourly store) and daily funding from the market panel. Binance prices stand in for the zero-fee venue's, which did not exist for most of the period; its book tracks Binance within the spread. Design 2020-02-01 to 2024-12-31 (halves split at 2022-06-30). Exam 2025-01-01 to 2026-10-31.

## 3. Rules (fixed)

**Costs for every candidate**: no fee; 1 bp of the traded amount each time a position is opened, closed or reversed (about twice the cost measured above, as an allowance for the delay and for busier moments). Funding at one twenty-fourth of that day's Binance funding for each hour held, paid by longs and received by shorts when positive.

- **ZB**: buy BTC at the 21:00 UTC open, sell at the 23:00 UTC open, every day. One unit of the account, no leverage.
- **ZE**: the same in ETH.
- **ZX**: half the account in each.
- **ZN** (night minus day, BTC): long one unit at all times except the New York session, short one unit during it. The session is 10:00 to 16:00 New York time, Monday to Friday (public holidays are not treated specially). The published finding it rests on: since 2021 most of Bitcoin's return has come outside New York hours and over weekends (Quantpedia, "How to profitably trade Bitcoin's overnight sessions"). It is included because at zero fees a rule that trades four units a day is no longer absurd.

**Reported for each**: return a year, volatility, Sharpe ratio over idle dollars (4% a year), each year, largest fall, average gross and net bp a day, and the same at 0.5 bp and 2 bp a side (reported only).

## 4. Design stage and shortlist

A candidate qualifies if, over the design period, its Sharpe ratio after costs over idle dollars is at least 0.7 and it is profitable after costs in both halves. At most one of ZB, ZE, ZX goes to the exam (the highest Sharpe ratio), plus ZN if it qualifies. **If none qualifies, the exam is not run and the answer is H0.**

## 5. Exam (2025-01-01 to 2026-10-31), one look

The window has faced 21 candidates; with n run the bar is the normal quantile of 1 - 0.05/(21 + n) (n = 1: 2.84; n = 2: 2.85).

**PASS**: t-statistic of the mean daily return in excess of idle dollars at or above the bar; at least 10% a year; largest fall at most 20%; positive in 2025 and in 2026. **PROVISIONAL**: everything but the t-statistic. **FAIL**: anything else.

## 6. Decision per outcome

- **No shortlist, or FAIL**: H0. Time of day is closed at any fee.
- **PROVISIONAL or PASS**: proposed to Alex: a forward paper record that reads the zero-fee venue's real bid and ask at the two times each day, so that the record uses prices that could actually have been traded. No money, and nothing is opened on any venue, until that record exists and Alex decides. The report states which countries' residents the venue accepts only as a fact to check, not as advice.

The bot stays paused in every case.

## 7. Risks of a false result

- **Not blind on the design period.** The author has seen the design figures of the same rule at 12 bp and 4 bp (8.3 bp a day gross in BTC; 11.7 before mid-2022 and 4.9 after) and the hourly table. ZB is expected to qualify at the design stage for that reason alone; the design stage is a formality here and the exam is the test. No intraday data after 2024-12-31 has been looked at by any script.
- **What the author knows about 2025-26**: Bitcoin trades near $60,700 today, well below its 2025 prices, so 2026 was a falling market, and the published work says the rule does badly in falling markets. Expectation: 2026 negative, verdict FAIL.
- **Proxy prices.** The venue's own prices are not used. The forward record in section 6 exists to close that gap.
- **Zero fees are a business decision** that the venue can reverse; a rule that needs them is exposed to that.
- **Venue risk.** A zero-fee venue is a younger venue. Money on it carries custody and outage risk that the backtest cannot price.
- **Determinism**: each stage is run twice; outputs must match.
