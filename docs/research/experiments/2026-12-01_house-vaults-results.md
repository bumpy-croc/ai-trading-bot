# Being the house: hedged liquidity vaults on futures venues. Results

**Date**: 2026-12-01
**Status**: COMPLETE. The basket HB **PASSES** its one look at 2025-26 by the preregistered rule: the first pass in the programme. The prereg said in advance that a pass here would not mean what a pass for a trading rule means; the reasons are in "How much weight this can bear". The window has now faced 23 candidates.
**Prereg**: [2026-12-01_house-vaults-prereg.md](2026-12-01_house-vaults-prereg.md), pushed as `04932d3` before the script existed and before any vault return was computed. Rules, costs and thresholds unchanged.
**Script**: `experiments/strategy_search/house.py download --raw DIR`, `design --raw DIR`, `exam --raw DIR` (script committed before its first run; design result `d8674c2` before the exam).
**Raw output**: `experiments/strategy_search/results/house_design.json`, `house_shortlist.json` (HB of HJ, HG, HL), `house_exam.json`.
**Determinism**: both stages run twice, output identical.
**One data-handling choice made before any return was seen**: a day with no price in the feed (six to nine per series) carries the previous price.

## Verdict in plain words

1. **A hedged basket of three house pools made 12.8% a year in 2025-26, with a largest fall of 1.4%.** 2025: +16.4%. 2026 to October: +7.1%. Twenty of 22 months were positive and the worst month lost 0.4%. It did this while Bitcoin fell 6% and 12% in the two years and Solana fell 34% and 23%.
2. **It clears every preregistered bar**, the t-statistic narrowly (2.91 against 2.85).
3. **It is pay for carrying a risk, and the pay is falling.** The quarters of 2025 paid 3.3% to 4.4% each. The last two full quarters paid 1.1% and 2.0%: a pace of about 6% a year, under the 10% bar. And the risk that matters, a pool being drained, does not appear in a record like this until the day it happens.
4. **It is still the first thing in 77 candidates with a reason to work, a record that held up out of sample, and room for a small account.** It earns a forward paper record, and Alex decides what follows.

## What the three pools are

On a futures venue the customers as a group lose money: fees, borrowing costs, liquidations. Each of these pools takes the other side of the customers' trades and keeps what they lose.

- **HJ, hedged JLP** (Jupiter, on Solana). The pool holds SOL, ETH, BTC and dollars, so its price moves with the market. The hedge is short futures in those three coins, sized each Monday from the last 60 days.
- **HG, hedged GM** (GMX, on Arbitrum). Half in the ETH pool and half in the BTC pool, each hedged with its own coin.
- **HL, HLP** (Hyperliquid). A dollar pool; no hedge needed.

Returns are on the pool holding plus idle margin of 30% of the hedge.

## Design stage (first usable day to 2024-12-31)

| Member | From | Return a year | Volatility | Sharpe over idle dollars | Largest fall | Qualifies (10% a year, fall at most 10%, Sharpe 1.0) |
|---|---|---|---|---|---|---|
| HJ, hedged JLP | 2023-12-25 | 66.4% | 18.6% | 2.62 | 8.1% | yes |
| HG, hedged GM | 2023-11-20 | 24.0% | 3.4% | 5.15 | 0.8% | yes |
| HL, HLP | 2023-05-10 | 80.2% | 6.5% | 2.61 (monthly) | 5.9% | yes |
| HD, gDAI | 2023-03-09 | 40.6% | 25.0% | 1.32 | 10.9% | no |

These design figures are from 13 to 20 months of a roaring market (2024 was the year of the Solana trading boom) and should not be read as what the pools pay. HLP's 2023 figure is inflated by its first weeks, when the vault held under $2m and deposits swamped the arithmetic. The gDAI price series is plainly wrong (a dollar vault does not rise 74% in a year); the rule excluded it on its own.

## Exam (2025-01-01 to 2026-10-31), HB, one look

| | Return a year | Volatility | Largest fall | Worst day | Worst month | t-statistic, monthly (bar 2.85) | 2025 | 2026 | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **HB, basket** | **12.8%** | 3.1% | 1.4% | -1.4% | -0.4% | **2.91** | +16.4% | +7.1% | **PASS** |
| HJ, hedged JLP | 14.4% | 7.2% | 4.2% | -4.2% | -1.0% | 1.92 | +20.7% | +6.1% | |
| HG, hedged GM | 9.9% | 4.6% | 2.1% | -1.9% | -1.2% | 2.95 | +11.3% | +6.7% | |
| HL, HLP | 13.8% | 2.1% | 0.9% | -0.1% | -0.6% | 1.73 | +17.0% | +8.3% | |

Only HB is a candidate; the members are shown to explain it. HLP's two years match the figures found independently in the November yield survey (+17% and +8%).

By quarter, HB: 2025 +4.3%, +3.3%, +4.4%, +3.5%; 2026 +3.2%, +1.1%, +2.0%, and +0.6% for October alone.

Where the hedged pools' return came from (sums of daily returns, before dividing by capital):

| | Pool itself | Hedge | Funding received | Average hedge size |
|---|---|---|---|---|
| JLP 2025 | +16.7% | +4.4% | +0.9% | 0.53 |
| JLP 2026 | +1.5% | +5.3% | +0.3% | 0.66 |
| GM ETH 2025 | +14.7% | -3.5% | +2.1% | 0.42 |
| GM ETH 2026 | +0.4% | +6.2% | +0.8% | 0.50 |
| GM BTC 2025 | +11.1% | -2.3% | +2.4% | 0.48 |
| GM BTC 2026 | +4.5% | +2.1% | +1.3% | 0.51 |

In 2026 the pools' own prices barely rose, because the coins inside them fell; the hedge made that back. The hedge worked: HB's monthly returns have a slope of 0.02 against Bitcoin's. Across the crash of 2025-10-10 (9 to 12 October) hedged JLP lost 0.1%, hedged GM made 0.8% and HLP made 2.4%.

## How much weight this can bear

- **The yield is falling.** 2026 so far is 7.1% in ten months, and the pace since April is about 6% a year. Jupiter wound down its own hedged-JLP product in 2026, and DefiLlama's notes on JLP speak of "declining perp fee returns". These pools pay most when customers trade wildly (2024) and least in a quiet falling market, which is what we have now. By the test's own bar the window as a whole passes; the most recent half-year would not.
- **The risk that matters is not in the data.** In April 2026 the Drift venue was exploited for about $286m, and the largest asset taken was JLP that customers had deposited there, roughly $155m. The JLP pool itself was not harmed; anyone who held hedged JLP through Drift lost it. Hyperliquid's vault lost about $1.5m in a self-liquidation attack in April 2026 and was saved by its validators from a $12m loss in March 2025. GMX's first-generation pool was exploited for $42m in July 2025 (mostly returned). Lighter, another venue, was exploited in November 2026. None of these touches the three series used here, which is exactly the point: the record looks smooth until it does not.
- **What the return is worth against that risk.** The basket earned about 9 points a year more than idle dollars. Losing one of the three members completely, once, turns the 22 months from +12.8% a year into about -10% a year; losing a fifth of one member leaves 8.6% a year. Put another way, the extra return pays for one complete loss of a member about every four years. By a rough count (Mango 2022, Level 2023, GMX v1 2025, Drift 2026, among perhaps ten pools of size over four and a half years) serious failures have run near one per ten pool-years, which for three pools is one every three to four years. On that rough count the extra return is about fair pay for the risk, with the weight on "rough".
- **Survivorship.** The three members are pools still standing in December 2026.
- **The t-statistic only just clears**, and for a smooth series it says less than it seems to. On the two members whose results the author had not seen before (HJ and HG) the same basket makes 12.2% a year with a t-statistic of 2.77, just under the bar.
- **Not blind on HLP**: its calendar-year returns were known before the test.
- **Data.** JLP prices in the feed are rounded to a cent (about 0.2% to 0.3%), which adds noise to its daily figures and to the hedge sizes, and averages out over months. Pool prices are a public aggregator's, not the venues' own accounting.
- **What the test leaves out.** Entry and exit fees of the pools beyond 10 bp, HLP's four-day withdrawal lock, network fees, a margin call on the hedge in a sharp rally (the hedge margin was assumed sufficient), and tax.
- **Access.** Each pool needs a self-custody wallet on its own network and the hedge needs a futures venue that accepts the account holder. Nothing here is advice to use any of them.

## Forward record (what the prereg calls for)

No money. Nothing is deposited anywhere.

- **Rule**: `house.py` as committed at `d8674c2`, basket of HJ, HG and HL, every parameter unchanged.
- **Period**: from 2026-11-01. No return after 2026-10-31 has been computed for any member.
- **Reported on 2027-02-08 (interim) and 2027-05-26 (verdict)**, with the other forward tests: return, annual pace, largest fall, each member, and any incident at any member venue.
- **Reading at the verdict**: *holds* if the annual pace is at least 7% (idle dollars plus 3 points), the largest fall is at most 5%, and no member has had a loss event. Otherwise closed or paused until the pace returns, in the same way the funding watcher waits for carry.
- **Before any money**: Alex's decision, after the record exists, on whether the pay is worth the risk above. If it is, the work is a paper-mode pool-and-hedge manager in the bot, then a small pilot.

## Decision implied by the prereg

PASS: reported to Alex with the risks beside the return, and a forward paper record. The bot stays paused.
