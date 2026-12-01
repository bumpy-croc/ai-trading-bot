# Trading with or against the crowd on Binance futures: preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script exists. The positioning files were being downloaded while this was written; no signal or return has been computed from them. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 12:43 UTC, project thread: "Let's get back to the trading bot - I want to try a bit harder to find a way to make it profitable. What else can we test? Please do some thorough research and let's try some new ideas". Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first".
**Script**: `experiments/strategy_search/positioning.py` (`download`, `design`, `exam`), outputs `experiments/strategy_search/results/positioning_design.json`, `positioning_shortlist.json`, `positioning_exam.json`.
**Follows**: `2026-11-10` wide strategy search (same simulator, same universe, same costs).

## 0. Why this idea

Earlier rules used prices and funding rates. Binance also publishes, for every futures contract and every five minutes since September 2020, how its customers are positioned: the ratio of accounts that are long to accounts that are short, the same for its largest traders (by account and by size of position), the ratio of aggressive buying to aggressive selling, and the open interest. Traders treat a one-sided crowd as a signal to bet the other way. A search found commentary making that claim and no published test of it.

## 1. Hypotheses

**H1**: at least one simple rule that ranks coins by how the crowd is positioned earned, market-neutral and after costs and funding, at least 10% a year in 2025-01..2026-10 with a largest fall of at most 20%, by enough to tell apart from luck.

**H0**: positioning data does not predict which coins do better by more than the cost of acting on it.

## 2. Data

- **Positioning**: Binance USD-M `metrics` archive (`data.binance.vision/data/futures/um/daily/metrics`), one file per contract per day, 288 five-minute readings. Each day is reduced to the mean of the readings for the four ratios, and the last reading for open interest (in contracts).
  - A: accounts long / accounts short, all accounts (`count_long_short_ratio`).
  - TP: long / short by size of position among the largest traders (`sum_toptrader_long_short_ratio`).
  - K: aggressive buy volume / aggressive sell volume (`sum_taker_long_short_vol_ratio`).
  - OI: open interest (`sum_open_interest`).
- **Prices, funding, universe**: the daily panel of all Binance USDT perpetuals built on 2026-11-10 (`experiments/strategy_search/data.py`), including delisted contracts. Universe: the 30 most liquid contracts on each day, known that day, as in every earlier test.
- **Periods**: fit 2020-10-12 to 2023-12-31; validation 2024; exam 2025-01-01 to 2026-10-31. For the design stage every series is cut at 2024-12-31 before anything is computed.

## 3. Rules (all of them; nothing is added after the design stage)

Each Monday close, each coin in the universe with at least 35 days of positioning data gets a score. The fifth of coins with the highest score is held long and the fifth with the lowest is held short, equal weight, half the book on each side (`_quintile_legs`, at least three coins a side). Filled at Tuesday's close, held one week.

| Id | Score |
|---|---|
| C1 | crowd level: average of ln A over the last 7 days |
| C2 | crowd change: average of ln A over the last 7 days, less its average over the 28 days before that |
| C3 | large traders against the crowd: average over the last 7 days of (ln TP − ln A) |
| C4 | build-up of bets: ln(OI today / OI 7 days ago) |
| C5 | aggressive buying: average of ln K over the last 7 days |

Each is run as written ("+", long the high scores) and reversed ("−"), because either direction would count as a pattern. Ten candidates.

**Simulator** (`engine.py`, unchanged): fee 5 bp a side plus slippage of 5 bp (liquidity rank 1-10) or 10 bp (11-30); real funding charged daily; each rule scaled to 15% annual volatility from its own trailing 60 days, gross exposure capped at 2.

**Also reported, descriptive only**: for each score, the average rank correlation across coins between the score and the next week's return, by year.

## 4. Design stage

For each candidate: Sharpe ratio in excess of idle dollars (4% a year), return, largest fall and worst day, for fit and validation.

**Shortlist**: Sharpe at least 0.7 in the fit period, at least 0.3 in validation, largest fall over 2020-2024 at most 25%, worst day no worse than −10%. At most two go forward (highest fit Sharpe first); a rule and its opposite cannot both. **If none qualifies, the exam is not run and the answer is H0.**

## 5. Exam (2025-01-01 to 2026-10-31), one look

The window has faced 18 candidates. With n shortlisted the bar is shared across 18 + n (n = 2: t-statistic 2.81).

**PASS**, all of: t-statistic of the mean daily return in excess of idle dollars at or above the bar; at least 10% a year; largest fall at most 20%; positive in 2025 and in 2026; worst day no worse than −10%.

**PROVISIONAL**: everything except the t-statistic.

**FAIL**: anything else.

## 6. Decision per outcome

- **No shortlist, or FAIL**: H0. Idea closed on historical data.
- **PROVISIONAL or PASS**: recorded forward as a paper book beside the trend book (weekly positions written down before they are taken), no money. Nothing goes into the bot on a backtest.

The bot stays paused in every case.

## 7. Risks of a false result

- **Ten candidates on four years.** One or two will look good by chance. That is what the validation year, the exam and the shared bar are for.
- **Short sides in small coins.** A single short that multiplies can decide a year (the funding-carry rule lost 48% a year this way in 2025-26). The worst-day gate is there for that; no stop is modelled.
- **The data is one exchange's customers**, as that exchange chooses to count them. Each account counts once whatever its size.
- **Not blind.** The author knows that small coins fell about 70% against a 17% fall in BTC in 2025-26, and that market-neutral rules that happened to be short small coins did well there for that reason alone. A rule whose short side is persistently the smaller coins will be flagged in the results.
- **Determinism**: each stage is run twice; outputs must match.

## Amendment 1 (2026-12-01, after the first design run, before any exam)

Written after seeing the design output of the ten candidates as specified above (file `positioning_design.json` at this commit's parent run; summarised in the results file). Two things in that output make the test as written uninformative. Both changes below tighten the test. Nothing in the exam window has been computed.

**What the first run showed.**

1. **The data starts later than section 2 says.** Binance's archive has positioning files from September 2020, but before December 2021 the ratios are filled in for BTC only. For other coins the account ratio (A) and open interest start in early 2022, aggressive buying (K) in mid-2022, and the large-trader ratio (TP) in 2023. Every candidate therefore held nothing until 2022, and the fit-period figures were diluted by fifteen empty months (which also count against a Sharpe ratio measured over idle dollars).
2. **The two best candidates are a bet on large coins against small ones.** C1− (fit Sharpe 0.46, validation 0.38 as first run) is long coins of average liquidity rank 12.6 and short coins of average rank 17.3; C3+ is 12.2 against 18.3. Small-coin accounts are always more one-sidedly long, so ranking by the crowd's lean ranks by size. Section 7 said such a rule would be flagged. The author knows large coins beat small ones by a wide margin in 2025-26, so sending these to the exam would test nothing about positioning, and "BTC against smaller coins" was already tested on 2020-11-10.

**Changes.**

- **Fit period**: for each candidate, from the first day it holds a position to 2023-12-31. A candidate with less than 52 weeks of fit period is reported as not testable and cannot be shortlisted. Validation (2024), the thresholds and the exam are unchanged.
- **Size-neutral scores**: each Monday, each score is replaced by what is left of it after removing the part explained by the coin's liquidity (the residual of a straight-line fit of the score on the logarithm of the coin's trailing 30-day median traded value, across the universe coins that day). The ten candidates are rerun in this form (C1n+ ... C5n−). **Only size-neutral candidates can be shortlisted.** The figures for the original forms are reported for the record with the corrected fit period and go no further.

**Correction to the paragraph above**: the earlier test of BTC against smaller coins was on 2026-11-10, not 2020-11-10.
