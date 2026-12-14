# Being the house, part two: a repeat on unseen pools, and the price of the risk. Preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script is extended and before any price of any pool below was downloaded. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 17:11 UTC, decision card "Choose what happens next with the house-pool basket that passed": chose "Keep searching in this direction" ("The paper record runs anyway, and I test more ways of being the house: other pools, and rules for when the pay is worth the risk."). Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first".
**Script**: `experiments/strategy_search/house.py` (new modes `alt-download`, `alt-design`, `alt-exam`) and `experiments/strategy_search/house_risk.py` (new), outputs `results/house_alt_design.json`, `house_alt_shortlist.json`, `house_alt_exam.json`, `house_risk.json`.
**Follows**: [2026-12-01_house-vaults-results.md](2026-12-01_house-vaults-results.md).

## 0. Why

The basket HB passed, but with two weaknesses that more data can address. One: it was three pools, one of whose results the author already knew, and the t-statistic only just cleared. Two: the risk that decides whether the return is worth having, a venue being drained, was priced with a count done from memory.

## Part A. The same rule on pools it has not seen

**Pools**: every market on GMX (Arbitrum) that (a) was listed before 2024-07-01 according to GMX's own market list, (b) is a trading market, not swap-only, (c) is not one of the two already used (ETH/USD [ETH-USDC], BTC/USD [WBTC.b-USDC]), (d) has daily prices in DefiLlama's feed starting before 2024-07-01, and (e) whose coins have Binance perpetuals in the panel. From GMX's list today that is at most 17 pools: NEAR, OP, ARB, DOGE, XRP, LINK (two pools), UNI, GMX, AAVE, BNB, LTC, AVAX, ATOM, SOL, and the single-coin ETH and BTC pools.

**Rule for each pool**: as HG in the first test. One dollar in the pool; short perpetuals in the coin the pool holds and, where different, the coin its customers trade; amounts set every Monday from a 60-day regression (at least 30 days), each between 0 and 1. Costs as before, except hedge trades cost 12 bp of the change (these are smaller coins). Returns on the pool holding plus 30% idle margin.

**Design stage** (first usable day to 2024-12-31): a pool qualifies with at least 10% a year, largest fall at most 10%, Sharpe ratio over idle dollars at least 1.0. **HA** is the equal-weight basket of the qualifying pools, reset monthly, 10 bp on amounts moved. HA goes to the exam if at least three pools qualify. Otherwise the exam is not run.

**Exam** (2025-01-01 to 2026-10-31), one look. The window has faced 23 candidates; HA makes 24 (bar 2.87), t-statistic on monthly returns. PASS / PROVISIONAL / FAIL as in the first test.

**What it can and cannot show.** These pools are on the same venue as HG, so they share its contract risk and add no safety. They are a test of whether the earnings come from the mechanism (customers lose to the pool) or from two lucky pools. They are also small (a few million dollars each), which suits a small account and nobody else.

**Not tested, and why**: Lighter's pool (history only from 2025, deposits were rationed), dYdX's vault (its public history covers 90 days), Gains Network's vault (the public price series is wrong), and pools that no longer exist. A basket that adds venues therefore cannot be tested on past data today.

## Part B. What the risk has cost (a measurement, not a strategy)

**Question**: for money sitting on a futures venue of this kind, what fraction has been lost to exploits per year?

**Method, fixed before the data is read**:
- Universe: every protocol DefiLlama classes as "Derivatives", with its daily history of deposits.
- A protocol is *at risk* in a month if its deposits were at least $20m at the start of that month. Period: 2021-01 to 2026-11.
- Loss events: every entry in DefiLlama's hacks list matched to an at-risk protocol (by DefiLlama's identifier, including its parent protocol). Loss fraction = (amount taken minus amount returned) divided by deposits 7 days before, capped at 1. A second figure ignores returned funds, since a depositor cannot count on them.
- **Reported**: protocol-years at risk, number of events, the equal-weighted annual loss rate (sum of loss fractions divided by protocol-years), the same weighted by deposits, the list of events, and how the rate differs between the first two years of a protocol's life and later.
- Not counted, and said so: losses to traders that are part of a pool's normal results (they are already in the returns), slow drains, and losses on other protocols where a pool token had been deposited (the Drift case), which a holder avoids by not doing that.

**Use**: the results file restates HB's return net of this measured rate, and defines the rule for "when the pay is worth the risk" as: hold only while the basket's trailing 60-day annual pace exceeds idle dollars plus the measured loss rate plus 3 points. That rule cannot be tested on 2025-26 (the author has seen HB's quarters there); it is added to the forward record as a second line, and its effect on the past is shown as description only.

## Risks of a false result

- **Part A is not independent of the first test**: same venue, same period, same hedging method. A pass confirms the mechanism on that venue, nothing more.
- **Not blind in general terms**: the author knows HG (the two large GMX pools) made 9.9% a year in the exam window.
- **Part B depends on DefiLlama's hack list being complete** and on deposits being a fair denominator. Order-book venues hold traders' margin rather than a pool; they are included because the question is about money left on such a venue.
- **Small numbers**: a handful of events decide the loss rate. It is a rough price, to be shown with its events.
- **Determinism**: each stage is run twice; outputs must match.
