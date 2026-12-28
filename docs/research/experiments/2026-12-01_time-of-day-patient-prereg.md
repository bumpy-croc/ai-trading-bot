# Time of day with patient limit orders: preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script exists and before any one-minute data was downloaded. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 12:43 UTC, project thread: "Let's get back to the trading bot - I want to try a bit harder to find a way to make it profitable. What else can we test? Please do some thorough research and let's try some new ideas". Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first".
**Script**: `experiments/strategy_search/tod_patient.py` (`download`, `design`, `exam`), outputs `experiments/strategy_search/results/tod_patient_design.json`, `tod_patient_shortlist.json`, `tod_patient_exam.json`.
**Follows**: [2026-12-01_time-of-day-and-mood-results.md](2026-12-01_time-of-day-and-mood-results.md).

## 0. Why

Today's time-of-day test found the one regularity in this programme that is clearly there before costs: BTC and ETH gain about 8 to 9 basis points between 21:00 and 23:00 UTC on an average day (2020-2024), replicating a published result. Buying and selling at market costs 12 bp, so the rule loses. The only way to keep any of it is to trade with resting orders, which pay a lower fee and do not pay the spread, but which fill only when the price comes to them. The earlier file showed that at a flat 4 bp the rule would still fall just short (Sharpe 0.68); that figure assumed every resting order fills at the price on the clock. This test replaces the assumption with a fill model.

## 1. Hypotheses

**H1**: entering and leaving with patient resting orders, the time-of-day rule earns at least 10% a year after fees in 2025-01..2026-10, with a largest fall of at most 20%, by enough to tell apart from luck.

**H0**: the fee saved is given back in worse fills (a resting buy order is filled when the price is falling), or the effect is too small after 2022.

## 2. Data

One-minute bars for the BTCUSDT and ETHUSDT perpetuals on Binance (`data.binance.vision`, monthly files), 20:00 to 23:59 UTC each day. Design 2020-02-01 to 2024-12-31 (halves split at 2022-06-30); exam 2025-01-01 to 2026-10-31.

## 3. The rule (fixed)

- **Entry.** From the minute starting 20:30 UTC, a buy order rests at the previous minute's closing price. It is filled, at that price, if the current minute trades strictly below it. If not, it is moved to the latest closing price for the next minute. If it has not filled by the end of the 21:29 minute, the position is bought at the opening price of the 21:30 minute at market.
- **Exit.** From the minute starting 23:00 UTC, a sell order rests at the previous minute's closing price and is filled if the current minute trades strictly above it; otherwise it is moved each minute. If it has not filled by the end of the 23:58 minute, the position is sold at the opening price of the 23:59 minute at market. Nothing is held across the 00:00 funding settlement.
- **Fees.** Resting fill: 2 bp. Market fill: 5 bp fee plus 1 bp slippage.
- **Candidates**: **P1** in BTC, **P2** in ETH. One unit of the account each day, no leverage.

"Strictly through" is the conservative fill rule: an order is counted as filled only when the market traded at a worse price than the order's, which guarantees a real order there would have been filled.

**Reported**: return a year, Sharpe ratio over idle dollars, each year, largest fall; share of entries and exits filled resting; the average entry price against the 21:00 opening price and exit price against the 23:00 opening price, in basis points; the result before fees.

## 4. Design stage and shortlist

A candidate goes to the exam if, over the design period, its Sharpe ratio after fees and in excess of idle dollars (4% a year) is at least 0.7 and it is profitable after fees in both halves. **If neither qualifies, the exam is not run and the answer is H0.**

## 5. Exam (2025-01-01 to 2026-10-31), one look

The window has faced 18 candidates; with n shortlisted the bar is shared across 18 + n.

**PASS**: t-statistic of the mean daily return in excess of idle dollars at or above the bar; at least 10% a year; largest fall at most 20%; positive in 2025 and in 2026. **PROVISIONAL**: everything but the t-statistic. **FAIL**: anything else.

## 6. Decision per outcome

- **No shortlist, or FAIL**: H0. The time-of-day effect is closed as a trading rule.
- **PROVISIONAL or PASS**: a forward paper test on the bot's staging environment with real resting orders simulated against the live order book, proposed to Alex before anything is built. No money.

The bot stays paused in every case.

## 7. Risks of a false result

- **One-minute bars cannot show queue position.** The strict fill rule errs against the strategy on fills; it errs for the strategy if, in reality, the order would often have been cancelled and replaced at a worse price within the minute. Only a live test can settle that.
- **The design period is the one in which the effect was found**, so it flatters the rule. The exam and the shared bar are the check.
- **Not blind.** The author has seen the hourly design results: the two-hour effect fell from about 12 bp a day before mid-2022 to about 5 bp after. Expectation: fails the both-halves rule or falls short of 0.7.
- **Determinism**: each stage is run twice; outputs must match.
