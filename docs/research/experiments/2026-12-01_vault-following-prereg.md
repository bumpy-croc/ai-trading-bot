# Following traders with a proven record (Hyperliquid vaults): preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script exists. The vault histories were being downloaded while this was written; no return has been computed from them. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 12:43 UTC, project thread: "Let's get back to the trading bot - I want to try a bit harder to find a way to make it profitable. What else can we test? Please do some thorough research and let's try some new ideas".
**Script**: `experiments/strategy_search/vaults.py` (`download`, `design`, `exam`), outputs `experiments/strategy_search/results/vaults_design.json`, `vaults_shortlist.json`, `vaults_exam.json`.

## 0. Why this idea

A Hyperliquid vault is an account run by one trader into which anyone can deposit; the trader keeps a share of depositors' profits (usually 10%). Every vault's history is public, including the ones that closed. If skill exists and persists, last quarter's best vaults should keep doing well and a depositor could simply follow them. If results are mostly luck, last quarter's best will be no better than average next month. This uses information none of the earlier tests had: other traders' results.

## 1. Hypotheses

**H1**: a fixed rule for choosing ten vaults from their past record earned a depositor at least 10% a year after the trader's share, with a largest fall of at most 20%, and more than the average vault, in months after the rule was fixed.

**H0**: past vault results do not predict future ones well enough to pay.

## 2. Data

- The list of all vaults from `stats-data.hyperliquid.xyz/Mainnet/vaults` taken on 2026-12-01: 9,481 vaults, of which 6,438 are closed.
- For each of the 3,310 vaults whose value or cumulative profit ever reached $1,000 in that list's summary: `vaultDetails`, which gives the account value and cumulative profit at up to about 70 sample times over the vault's life.
- Excluded: the exchange's own vault (HLP) and its sub-vaults.

**Return between two samples** = change in cumulative profit / (account value at the first sample + half the net deposits in between), where net deposits = change in account value − change in profit. If the denominator is under $100 the interval is unusable and the vault is not eligible across it. A return is floored at −100%.

**No interpolation across a decision date.** A record up to date D uses only samples at or before D. A holding period from D starts at the vault's first sample at or after D and ends at its first sample at or after D + 30 days. If the vault has no sample after D + 30 days because it closed, the period ends at its last sample.

## 3. Rules (fixed)

Decision dates: the last day of each month. A vault is **eligible** on D if it was created at least 90 days earlier, has samples on both sides of D, and its account value at the last sample at or before D is at least $10,000.

| Id | Ten vaults chosen on D |
|---|---|
| V1 hot hands | highest return over the trailing 90 days (from the last sample at or before D − 90 to the last sample at or before D) |
| V2 steady record | highest (return since the vault's start) / (largest fall since its start, counted as at least 5%), among vaults at least 180 days old |
| V3 biggest | largest account value |
| V0 all | every eligible vault (the average vault; a yardstick, not a candidate) |

Equal weight. Each month's result is the average of the chosen vaults' holding-period returns, after the trader's share: a vault's gain is reduced by its profit share (its `leaderCommission`, 10% where not stated), a loss is taken in full. Monthly results are compounded.

**Also reported**: each month, the rank correlation across all eligible vaults between trailing 90-day return and the next holding-period return, with its average and t-statistic. This is the direct measure of whether records persist.

## 4. Design stage (decision dates 2024-03-31 to 2025-05-31, 15 months)

For V0 to V3: annual return, share of months positive, largest fall, worst month.

**Shortlist**: a rule goes to the exam if in the design months it returned at least 15% a year after the trader's share, was positive in at least 60% of months, had a largest fall of at most 25%, and beat V0. At most one goes forward (highest return divided by volatility). **If none qualifies, the exam is not run and the answer is H0.**

## 5. Exam (decision dates 2025-06-30 to 2026-10-31, 17 months), one look

**PASS**, all of: at least 10% a year after the trader's share; largest fall at most 20%; ahead of V0 over the period; t-statistic of the monthly return in excess of idle dollars (4% a year) at least 2.0.

**PROVISIONAL**: everything except the t-statistic.

**FAIL**: anything else.

## 6. Decision per outcome

- **No shortlist, or FAIL**: H0. Idea closed.
- **PROVISIONAL or PASS**: a forward paper record (the ten vaults named on the last day of each month before the month starts), no money, and a note to Alex on whether Hyperliquid is open to him. Seventeen months of coarse data cannot justify a deposit on their own.

The bot stays paused in every case.

## 7. Risks of a false result

- **Coarse samples.** Older vaults are sampled roughly every twelve days. Records and holding periods are built from samples on each side of the decision date and never share an interval, so a result cannot leak across the date, but holding periods are 30 to about 45 days and differ by vault.
- **Deposits distort returns.** A large deposit between two samples changes the denominator. The half-flow adjustment is approximate.
- **Small survivorship gap.** Closed vaults are included. Vaults that never reached $1,000 of value or profit in the list's summary are not downloaded; a vault that held more than $10,000 and made or lost almost nothing before closing would be missing from V0.
- **Whether a deposit was possible** on a given past date is not recorded. Some vaults do not accept deposits.
- **A vault's record is the trader's to shape.** A trader can take large hidden risk (selling insurance, martingale sizing) that shows as steady gains until it does not. V2 is exposed to this by construction; the largest-fall limit is the guard.
- **Short history**: most vaults date from 2024. Thirty-two months in all.
- **Not blind.** The author knows the exchange's own vault earned about 8% in 2026 and has read one vendor's claim that most followers of copied traders lose. Expectation: weak or no persistence.
- **Determinism**: each stage is run twice; outputs must match.
