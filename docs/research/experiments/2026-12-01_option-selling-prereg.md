# Selling weekly option insurance on BTC and ETH: preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script exists. The trade files were being downloaded while this was written; no price, premium or return has been computed from them. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 12:43 UTC, project thread: "Let's get back to the trading bot - I want to try a bit harder to find a way to make it profitable. What else can we test? Please do some thorough research and let's try some new ideas". Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first" (each new idea may be tested once on 2025-01..2026-10, prereg first).
**Script**: `experiments/strategy_search/options.py` (`download`, `design`, `exam`), outputs `experiments/strategy_search/results/options_design.json`, `options_shortlist.json`, `options_exam.json`.

## 0. Why this idea

Every rule tested so far (about 43) tried to predict price from past price or funding. This one predicts nothing. A seller of options is paid a premium for carrying the risk of a large move, as an insurer is. Published work using Deribit data finds that the premium in Bitcoin options is larger than in share-index options (Almeida, Grith, Miftachov and Wang, "Risk Premia in the Bitcoin Market", 2024). Exchange commentary describes the premium as large in late 2025 and slightly negative at times in 2026. Whether it survives real prices, fees and the crashes is the question.

## 1. Hypotheses

**H1**: selling one-week options on BTC and ETH every Friday, at prices that were actually traded, earned at least 10% a year in 2025-01..2026-10 after costs, with a largest fall of at most 20%, by enough to tell apart from luck.

**H0**: the premium collected does not cover the losses in large moves plus costs, or cannot be told apart from luck.

## 2. Data

- **Option prices**: every option trade on Deribit (history API, `get_last_trades_by_currency_and_time`) for BTC and ETH between 08:05 and 10:05 UTC on each Friday from 2019-12-27 to 2026-11-27. Each trade carries the price, the implied volatility of that price, the exchange's mark price, the index price at that moment, and which side was the taker.
- **Settlement**: Deribit's daily delivery prices for `btc_usd` and `eth_usd` (the 08:00 UTC settlement). The same series is the daily price used for hedging.
- **Periods**: design, entries from 2020-01-03 to 2024-12-20 (the last one settles 2024-12-27); exam, entries from 2025-01-03 to 2026-10-23 (settling by 2026-10-30). November 2026 entries are reported separately and decide nothing.

## 3. The trade (fixed)

Each Friday the options expiring the following Friday at 08:00 UTC have just under seven days left.

- **Reference price S0 and time**: the median index price and median time of that week's qualifying trades (below).
- **Price actually obtainable when selling**: the median implied volatility of trades in which the taker was a seller, among trades in the next-Friday expiry whose strike is within 3% of the index price at the time of the trade. At least five such trades are required. If there are fewer, the median of all trades in that band less a haircut (1.5 volatility points for BTC, 2.5 for ETH) is used, widening the band to 5% if there are still fewer than five. If that fails too the week is skipped and counted.
- **Wing prices** (for the strangle): the put strike is S0·exp(−s) and the call strike S0·exp(+s), where s is the at-the-money volatility over the remaining time (one expected weekly move away). The volatility for each wing is the median over taker-sell trades with strikes within 2% of the target strike (at least three; otherwise all trades within 4% less a haircut of 2.5 points for BTC and 4 for ETH; otherwise the at-the-money figure, which understates what the wing would have fetched).
- **Premium**: Black's formula with zero interest at those volatilities, in dollars. Options are treated as dollar-settled (Deribit lists both coin-settled and dollar-settled; the premium is assumed converted on receipt).
- **Fees**: 0.03% of the underlying per option sold, capped at 12.5% of the option's price; 0.015% of the underlying at settlement for any option that finishes in the money, with the same cap.
- **Three structures**, each on one unit of notional:
  - **O1, straddle held**: sell a call and a put struck at S0, hold to settlement. Result = premium − |S_T − S0| − fees.
  - **O2, straddle hedged**: the same, with the price exposure hedged with the perpetual future once at entry and once a day at the 08:00 settlement price (Saturday to Thursday), using Black's delta at the entry volatility and the time remaining. Each hedge trade costs 5 basis points of the amount traded. Funding on the hedge is ignored (the hedge is long as often as short).
  - **O3, strangle held**: sell the put and the call one expected weekly move away, hold to settlement.
- **Book**: each structure is run as a book with half its notional in BTC and half in ETH. In a week when one coin is skipped the other carries its half only.
- **Size**: the notional sold each week is L times the account's value at entry, compounding weekly. L is one number per book, fixed from the design period so that the book's weekly returns have an annual volatility of 15% there, and capped at 1.0. L is not changed for the exam.
- **Interest on collateral** is not credited. Returns are over nothing, so 4% (idle dollars) is the comparison.

The strike is taken as S0 exactly. Listed strikes are discrete; a straddle at the nearest listed strike is worth nearly the same.

## 4. Design stage (entries 2020-01-03 to 2024-12-20)

For O1, O2 and O3: annual return, annual volatility, Sharpe ratio from weekly returns, each calendar year, largest fall, worst week, share of weeks that lose, and the average premium against what the move turned out to be.

**Shortlist**: a book goes to the exam if its design Sharpe ratio is at least 0.5 and it is positive in at least four of the five calendar years. At most two go forward (highest Sharpe first). **If none qualifies, the exam is not run and the answer is H0.**

## 5. Exam (entries 2025-01-03 to 2026-10-23), one look

The window has faced 18 candidates. With n shortlisted the bar is shared across 18 + n (n = 2 gives a t-statistic of 2.81, which over 95 weeks is a Sharpe ratio of about 2.1).

**PASS**, all of: t-statistic of the mean weekly return at or above the shared bar; at least 10% a year; largest fall at most 20%; positive in 2025 and in 2026.

**PROVISIONAL**: at least 10% a year, largest fall at most 20%, positive in both years, t-statistic below the bar.

**FAIL**: anything else.

Per-coin results are reported beside the books and decide nothing.

## 6. Decision per outcome

- **No shortlist, or FAIL**: H0. Idea closed on historical data.
- **PROVISIONAL or PASS**: a forward paper record (each Friday's sale written down before it is made, settled the next Friday), no money. A PASS additionally gets a costed note on what a small real account would need (minimum sizes, margin, which venues are open to Alex). Nothing is built into the bot on a backtest.

The bot stays paused in every case.

## 7. Risks of a false result

- **One crash can decide it.** A seller of options earns small amounts most weeks and loses a large amount rarely. The design period contains March 2020 and May 2021; the exam contains 10 October 2025. A period without a crash would flatter the rule, which is why a largest-fall limit and both-years rule are in the bar.
- **Losses inside the week are not modelled.** Results are settled weekly. A real account is marked every second and can be closed out by the exchange in the middle of a move that later reverses. The worst adverse daily price inside each week is reported.
- **Traded prices are for small size at that moment.** Fine for a small account; it says nothing about size.
- **Not blind.** The author knows BTC fell from above $100,000 to about $60,000 during 2026 and that commentary called the premium thin in 2026. Expectation: a positive design period, and an exam result at PROVISIONAL at best.
- **Access.** Deribit and similar venues do not accept customers from every country, and the UK regulator has banned the sale of crypto derivatives to retail customers. Alex's country is not confirmed. A positive result would be a paper record first in any case.
- **Determinism**: each stage is run twice; outputs must match.
