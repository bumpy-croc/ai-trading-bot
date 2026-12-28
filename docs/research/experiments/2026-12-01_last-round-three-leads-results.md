# Last round on past data: three remaining leads. Results

**Date**: 2026-12-01
**Status**: COMPLETE. Lead 1 FAIL at the exam, Lead 2 H0 at the design stage, Lead 3 short side PROVISIONAL and long side FAIL. Three candidates used the 2025-01..2026-10 window, which has now faced 21.
**Prereg**: [2026-12-01_last-round-three-leads-prereg.md](2026-12-01_last-round-three-leads-prereg.md), pushed as `d3901f7` before any of the three was coded or run. Rules, costs and thresholds unchanged.
**Scripts**: `experiments/strategy_search/options.py monthly-design | monthly-exam --n-run 3`, `positioning.py daily-design`, `listing_news.py download | run --n-run 3`. Each script was committed before its run (`f676c6a`, `759c8f7`, `93bd976`).
**Raw output**: `experiments/strategy_search/results/options_monthly_design.json`, `options_monthly_shortlist.json` (`["MB"]`), `options_monthly_exam.json`, `positioning_daily_design.json`, `positioning_daily_shortlist.json` (empty), `delisting_news.json` (with every trade).
**Determinism**: every stage run twice, output identical.
**Exam bar**: three candidates were run (MB, N-, N+), so N = 21 and the bar is a t-statistic of 2.82.

## Verdict in plain words

1. **Selling one-month Bitcoin options and hedging daily is the nearest miss of the whole programme, and it still fails.** It made money in every calendar year from 2020 to 2026, but 7.7% a year in 2025-26 against the 10% required, and the result cannot be told apart from luck (t 1.3 against 2.8 needed).
2. **Daily buying pressure is closed.** The signal is real before costs and trading it daily costs more than it earns.
3. **Shorting coins that Binance announces it will delist is PROVISIONAL.** It made 18% a year on the account in 2025-26 with a largest fall of 12%, positive in both years. It rests on 63 events in 25 announcements, the statistics are weak (t 0.8), three announcements carry most of the profit, and it does not survive a tighter stop or a shorter holding period. Under the prereg this earns a forward paper record and nothing more.
4. **Buying the same coins for a bounce loses**: 22% a year lost, half the account gone at the worst point.
5. **The search on free historical data is finished.** About 75 preregistered candidates, none passes. What remains is forward records.

## Lead 1. One-month options, hedged daily

Design, 60 months settled 2020-01-31 to 2024-12-27, sized to 15% volatility (capped at full notional):

| Rule | Size | Return a year | Volatility | Sharpe | Largest fall | Positive years of 5 | Qualifies |
|---|---|---|---|---|---|---|---|
| MB (BTC) | 1.00 | 9.4% | 14.2% | 0.70 | 16.6% | 5 | yes |
| ME (ETH) | 0.72 | 1.8% | 15.0% | 0.20 | 16.8% | 2 | no |
| MX (half each) | 0.93 | 5.5% | 15.0% | 0.44 | 17.3% | 4 | no |

MB by year: +16.8%, +10.7%, +3.7%, +3.1%, +13.2%. BTC options were priced at 61.8 volatility points on average against 64.7 realised day to day, so the seller was not paid a premium on average; the profit came from hedging at the entry volatility through large trending months. All 60 BTC months could be priced, 52 from taker-sell trades.

Exam, MB only, 22 months settled 2025-01-31 to 2026-10-30, one look:

| Return a year | Volatility | Sharpe | t-statistic (bar 2.82) | Largest fall | Worst month | 2025 | 2026 | Verdict |
|---|---|---|---|---|---|---|---|---|
| 7.7% | 8.1% | 0.95 | 1.29 | 5.8% | -3.2% | +11.1% | +3.1% | **FAIL** |

It fails on the 10% a year requirement, and it is also far from the t-statistic. All 22 months were priced from taker-sell trades. Implied volatility averaged 43.0 against 42.5 realised: a premium of half a point. The figures exclude any interest on the collateral; nothing was preregistered about adding it, so the verdict stands as measured.

## Lead 2. Buying pressure, traded daily

Fit from the first position (May 2022) to 2023-12-31, validation 2024, 15% target volatility:

| Rule | Sharpe before costs | Costs a year | Fit Sharpe | Validation Sharpe | Qualifies |
|---|---|---|---|---|---|
| B7 (7-day average) | 0.82 | 11.2% | 0.89 | -0.91 | no |
| B3 (3-day average) | 1.10 | 17.2% | -0.58 | -0.39 | no |
| B1 (yesterday) | -0.04 | 35.0% | -1.19 | -3.64 | no |

Nothing shortlisted, so the exam was not run. The three-day score is the strongest thing before costs in the positioning data (Sharpe 1.1) and costs take all of it. The seven-day score passed the fit period and lost in 2024. H0.

## Lead 3. Coins that Binance announces it will delist

63 coin-events in 25 announcements with an entry close between 2023-01-01 and 2026-10-24 (1 in 2023, 12 in 2024, 17 in 2025, 33 in 2026). One look, both sides.

| | N- short | N+ long |
|---|---|---|
| Mean return per event after costs | +5.6% | -0.9% |
| Median | +7.4% | -16.3% |
| Events with a profit | 60% | 22% |
| Stopped out at -30% | 19 of 63 | 19 of 63 |
| Worst / best event | -32.5% / +63.4% | -32.5% / +538.7% |
| Funding per event | -0.5% | +2.7% |
| t-statistic clustered by announcement (bar 2.82) | 0.84 | 0.54 |
| Mean per event: 2023 / 2024 / 2025 / 2026 | +3.3% / -2.7% / +12.3% / +5.2% | -4.8% / +1.2% / +12.7% / -8.6% |
| Account, 2025-01..2026-10: return a year | +18.2% | -21.9% |
| Largest fall | 12.3% | 50.3% |
| Worst day | -5.0% | -6.4% |
| Account by year: 2024 / 2025 / 2026 | -3.2% / +20.8% / +12.5% | +1.3% / -5.1% / -33.1% |
| Verdict | **PROVISIONAL** | **FAIL** |

The long side's mean is held up by one event (ALPACA, April 2025: +539% in five days, of which 104 points were funding paid by shorts). The same event stopped the short out.

### How much weight the short side can bear

The prereg warned that a handful of events could decide this lead. They do.

- **Five events are 78% of the total profit.** Without the three best announcements the mean falls from +5.6% to +0.9% per event.
- **The announcement means are scattered**: average +3.8%, standard deviation 22%, across 25. That is why the t-statistic is 0.84 with a mean that looks large. On the 2025-26 events alone (50 events, 17 announcements) it is 1.2.
- **A third of the shorts were stopped out at a loss of 32.5%.** The rule pays by winning a little more often than it loses, and winning about as much as it loses.
- **2024 lost.** The profit is two years, mostly events in 2025.

Sensitivity, **not preregistered**, run after the result was known and shown only to say how fragile it is. Nothing here changes the verdict or the rule.

| Change to the rule | Mean per event | Clustered t | Account a year 2025-26 | Largest fall | 2025 | 2026 |
|---|---|---|---|---|---|---|
| As preregistered | +5.6% | 0.84 | +18.2% | 12.3% | +20.8% | +12.5% |
| Stop slips 10% instead of 2% | +3.2% | 0.26 | +10.0% | 15.8% | +17.0% | +1.8% |
| 55 bp a side instead of 25 | +5.0% | 0.71 | +16.3% | 12.7% | +19.5% | +10.2% |
| Hold 3 days | +1.8% | 0.45 | +5.8% | 12.0% | +10.0% | +0.7% |
| Hold 10 days | +4.3% | 0.40 | +13.6% | 13.8% | +12.2% | +12.5% |
| Stop at 15% | +0.5% | -0.07 | -0.4% | 17.9% | +10.5% | -10.3% |
| Stop at 60% | +8.0% | 0.63 | +28.0% | 11.3% | +21.6% | +29.3% |

It is not sensitive to costs. It is sensitive to the stop and to the holding period: half the stop or three days instead of five and the profit is gone. A rule that depends on where the stop sits, in markets that move 30% inside a day, depends on exactly the thing daily bars cannot show.

### What the test cannot see

- **Whether the short could be opened.** After a delisting announcement Binance commonly cuts leverage and position limits on the coin's future and sometimes closes it to new positions. The test only knows that the future was still printing prices the next day.
- **Inside the day.** A stop at 30% is assumed to fill 2 points worse. In a squeeze like ALPACA's (the price multiplied several times in days) a real stop could fill much worse; the 10% row above is a mild version of that.
- **Funding spikes.** Funding is charged at the recorded rate. On crowded shorts it reached the cap repeatedly; the record includes it, but a short with a small account can be liquidated between funding marks.
- **Size.** These are small coins on their way out. Fine for a small account, not for a large one.
- **Access.** Binance futures are not open to retail customers in every country.

## Forward record for N- (what the prereg calls for)

No money and nothing built into the bot.

- **Rule**: `listing_news.py` exactly as at commit `93bd976`, short side, every parameter unchanged.
- **Events**: every coin-event whose entry close is on or after 2026-10-25. No return for any of them has been computed; the price panel ends 2026-10-31.
- **Scored once on 2027-05-26**, with the other forward verdicts, on entries up to 2027-05-19. Reported: events, announcements, mean and median per event, share stopped, account return, and the same figures with the stop slipping 10%.
- **Reading**: *still alive* if there are at least 15 events, the mean per event is positive under both stop assumptions and the account return is positive. Otherwise closed. Fewer than 15 events: extended to 2027-11-26, once.
- **Even if alive, money is not discussed** until two things are settled: whether a short could in fact be opened after each announcement (to be checked by hand against Binance's notices for the forward events), and whether the pooled clustered t-statistic over all events reaches the bar. At the current scatter that needs roughly ten times the events, which is years. This is a record, not a path to a trade next spring.

## Decision implied by the prereg

- **Lead 1**: FAIL. Closed. No venue note is written.
- **Lead 2**: H0. Closed.
- **Lead 3**: N+ FAIL, closed. N- PROVISIONAL: forward paper record as above.
- **The search on free historical data is complete.** Running forward: the slow trend book (paper, checkpoints 2027-01-20, 2027-05-26 and 2027-11-22), hedged LINK staking (2027-01-20 and 2027-05-26), the Polymarket underdog test (2027-02-08), the paper portfolio against a world index fund (2027-05-26), the delisting short (2027-05-26), and the daily funding watcher that says when carry is worth retesting.

The bot stays paused.
