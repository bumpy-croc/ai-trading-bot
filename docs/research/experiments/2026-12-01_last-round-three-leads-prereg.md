# Last round on past data: three remaining leads. Preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before any of the three is coded or run. Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 12:43 UTC, project thread: "Let's get back to the trading bot - I want to try a bit harder to find a way to make it profitable. What else can we test? Please do some thorough research and let's try some new ideas". A decision card offering this round was posted at about 13:20 UTC with this option recommended; the work starts on the recommended option as the thread's rules allow, and stops if Alex chooses otherwise. Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first".
**Scripts**: `experiments/strategy_search/options.py` (new `monthly-design`, `monthly-exam`), `positioning.py` (new `daily-design`, `daily-exam`), `listing_news.py` (new).

Each of today's five tests left one thing that was neither a pass nor nothing. These are followed up once each, with rules fixed here. After this round the author will report that the search on free historical data is finished, whatever the results.

## Lead 1. One-month options, hedged daily

**Why**: today's weekly test found no premium for sellers except in one cell, BTC hedged daily (+7.5% a year on full notional, Sharpe 0.45). The published premium is measured on one-month options against day-to-day volatility, which is this structure.

**Data**: the Deribit trades already downloaded (every Friday 08:05-10:05 UTC) and daily 08:00 delivery prices.

**Rule**: on the last Friday of each month, after that morning's settlement, sell a call and a put struck at the reference price in the expiry of the last Friday of the following month (four or five weeks). Price as in the weekly test: median implied volatility of taker-sell trades with strikes within 3% of the index (at least five; otherwise all trades less 1.5 points for BTC, 2.5 for ETH; band widened to 5%; otherwise skipped). Hedge with the future at entry and at every daily 08:00 price, using Black's delta at the entry volatility and the time remaining; 5 bp of each hedge trade. Fees as in the weekly test. Held to settlement.

**Candidates**: **MB** (BTC), **ME** (ETH), **MX** (half each). Notional each month = L times the account, L fixed so the design-period monthly returns have 15% annual volatility, capped at 1.

**Periods** (by settlement date): design 2020-01-31 to 2024-12-27 (60 months); exam 2025-01-31 to 2026-10-30 (22 months).

**Shortlist**: design Sharpe ratio at least 0.5 and at least four positive calendar years of five. At most one goes forward (highest Sharpe).

**Not blind**: the author has seen the weekly design figures, including that ETH lost and BTC hedged gained.

## Lead 2. Buying pressure, traded daily

**Why**: of ten positioning scores, last week's ratio of aggressive buying to aggressive selling was the only one that predicted next week's ranking (rank correlation 0.07, t about 4, steady across 2022, 2023 and 2024). Rebalanced weekly it earned too little after costs (Sharpe 0.42 and 0.22). A signal that decays within days is wasted by a weekly rule and may be drowned by costs in a daily one; this settles which.

**Data**: as in the positioning test.

**Rule**: every day at the close, rank the universe coins by the size-neutral buying-pressure score; long the top fifth, short the bottom fifth, equal weight, filled at the next day's close. Same simulator, costs, funding and volatility scaling as the weekly test.

**Candidates**: **B7** (average of ln K over 7 days, at least 5), **B3** (3 days, at least 2), **B1** (yesterday only). Long high scores only; the reverse is not a candidate.

**Periods**: fit from the first position to 2023-12-31; validation 2024; exam 2025-01-01 to 2026-10-31.

**Shortlist**: fit Sharpe (over idle dollars) at least 0.7, validation at least 0.3, largest fall to end-2024 at most 25%, worst day no worse than -10%. At most one goes forward (highest fit Sharpe).

**Not blind**: the author has seen the weekly version's design figures.

## Lead 3. Coins that Binance announces it will delist

**Why**: an announcement is information that is not in the price history, and the forced selling that follows it is mechanical. The first minutes belong to fast bots; the question is whether anything is left for a rule that acts at the next daily close. The earlier idea of testing new listings as well is dropped: only 6 listing announcements before 2025 concern a coin that already had a Binance future.

**Data**: Binance's announcement list, catalog "Delisting", titles of the form "Binance Will Delist X, Y on DATE" (38 announcements from 2022-02 to 2026-11, 149 coin-events), matched to USDT perpetuals that had traded for at least 7 days before the announcement and were still trading the day after it. That leaves 63 coin-events: 1 in 2023, 12 in 2024, 17 in 2025, 33 in 2026. Counted before any return was computed.

**There is no design period**, because 13 events before 2025 are too few to design anything on. The rule is therefore fixed from reasoning alone and gets **one look at all events** (first daily close after the announcement between 2023-01-01 and 2026-10-24). This uses the 2025-26 window once.

**Rule**: enter at the first daily close (00:00 UTC) after the announcement. Exit at the close 5 days later, or at the close of the day before the perpetual's last traded day if that comes first. Each coin-event takes 10% of the account; if more than ten are open they share the account equally. Costs: 5 bp fee plus 20 bp slippage a side (these are thin markets after the news). Real funding is charged or paid. A position that has lost 30% is closed inside the day at a further 2% loss.

**Candidates**: **N-** short the coin; **N+** long the coin (the bounce, and the funding that shorts pay). Both unhedged: the holding period is days and the moves are large against the market's.

**Reported**: per coin-event return for each side with a t-statistic clustered by announcement, the share of the result that is funding, each year, the account's return a year, largest fall and worst day.

## Exam bars

The window has faced 18 candidates. This file adds at most one from Lead 1, at most one from Lead 2, and two from Lead 3: the bar is the normal quantile of 1 - 0.05/N with N = 18 plus the number actually run (N = 22: t-statistic 2.84).

- **Leads 1 and 2**: **PASS** = t-statistic at or above the bar, at least 10% a year, largest fall at most 20%, positive in 2025 and in 2026 (Lead 2 also: worst day no worse than -10%). **PROVISIONAL** = everything but the t-statistic. **FAIL** otherwise.
- **Lead 3**: **PASS** = clustered t-statistic of the per-event return at or above the bar, at least 10% a year on the account over 2025-01..2026-10, largest fall at most 20%, positive in 2025 and in 2026. **PROVISIONAL** = everything but the t-statistic. **FAIL** otherwise.

## Decision per outcome

- **Nothing shortlisted, or FAIL**: H0 for that lead. Closed.
- **PROVISIONAL or PASS**: a forward paper record of that rule, no money. For Lead 1 also a note on which option venues are open to Alex.
- In every case the report to Alex says the search on free historical data is complete, and lists what is running forward.

The bot stays paused.

## Risks of a false result

- **These are follow-ups chosen after seeing results**, which is why each has its own bar and why Leads 1 and 2 keep a design stage.
- **Lead 3 has 63 events in about 25 announcements** and no design stage. A handful of events can decide it. Daily bars hide what happens inside the day; the stop is modelled, queueing and halts are not. Delisting announcements have become much more frequent (33 of 63 in 2026), so a result is mostly about one year.
- **Lead 1** keeps the limits of the weekly test: settlement-to-settlement marking, no margin calls inside the month, and 60 monthly observations.
- **Determinism**: each stage is run twice; outputs must match.
