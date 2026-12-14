# Being the house: hedged liquidity vaults on futures venues. Preregistration

**Date**: 2026-12-01
**Status**: PREREGISTERED. Written and pushed before the script exists and before any return of any vault was computed for this test (only the first and last dates of each price series were read). Corrections go in new dated sections, never edits.
**Authority**: Alex, 2026-12-01 15:20 UTC, project thread: "Try harder"; 15:21 UTC: "Think outside the box, Do actual research online. Think like an expert trader". Window rule: Alex, 2026-11-24 10:44 UTC, "Yes, stricter bar, paper first".
**Script**: `experiments/strategy_search/house.py` (`download`, `design`, `exam`), outputs `experiments/strategy_search/results/house_design.json`, `house_shortlist.json`, `house_exam.json`.

## 0. Why

Every rule tested so far tried to predict prices. The programme's own record says where money was made in 2025-26 without predicting anything: "market making and lending were the only things that earned" (2026-11-11). The Hyperliquid house vault made 17% in 2025 and 8% in the first ten months of 2026 while 76 trading rules failed.

That is not an accident. On a perpetual-futures venue the customers as a group lose: they pay fees, pay to borrow, and get liquidated. The pool that takes the other side of their trades collects that. A professional would not look for a cleverer way to be the customer; they would ask whether a small account can be the house, and what the house's risks are.

Several venues let anyone deposit into the pool. Some pools hold coins as well as dollars (their price moves with the market), so they have to be hedged with short futures to isolate the house's earnings. Holding the pool and keeping the hedge right is a job for a bot, which is why this belongs to the bot.

## 1. Hypotheses

**H1**: a hedged holding of house pools earned at least 10% a year after costs in 2025-01..2026-10, with a largest fall of at most 20%, in both years.

**H0**: after hedging costs and funding, the pools earn about what idle dollars do, or the hedge fails to remove the market's swings.

## 2. Data

- Daily prices of the pool tokens from DefiLlama's price API: **JLP** (Jupiter, Solana; from 2023-11-22), **GM ETH/USD** and **GM BTC/USD** (GMX v2, Arbitrum; from 2023-09 and 2023-10), **gDAI** (Gains Network vault, Arbitrum; from 2023-03). Fees accrue inside each token's price.
- **HLP** (Hyperliquid): account value and profit history from Hyperliquid's API, about one sample every twelve days.
- Binance daily closes and funding for SOL, ETH and BTC perpetuals (the programme's panel, to 2026-10-31), for the hedges.

Design: each pool's first usable day to 2024-12-31. Exam: 2025-01-01 to 2026-10-31.

## 3. Rules (fixed)

- **HJ, hedged JLP.** One dollar in JLP. Short SOL, ETH and BTC perpetuals in amounts set every Monday from a regression of JLP's daily return on the three coins' daily returns over the trailing 60 days (at least 30), each amount held between 0 and 1. Nothing is held until 30 days of history exist.
- **HG, hedged GM.** Half in GM ETH/USD hedged with ETH, half in GM BTC/USD hedged with BTC, hedge amounts set the same way.
- **HD, gDAI.** Held, unhedged (it is a dollar vault).
- **HL, HLP.** Deposited, unhedged (dollars). Return of each sample interval = change in the vault's profit divided by its value at the start plus half the net flow (the formula of the vault-following test), spread evenly over the interval's days.
- **Costs.** 10 bp once to enter a pool. Hedge trades: 7 bp of the change in hedge size (5 fee, 2 slippage). Funding on the short hedges at Binance's rate (received when positive, paid when negative). Hedge margin of 30% of the hedge's size sits idle and earns nothing: returns are on the pool holding plus that margin.
- **HB, basket.** Equal weight in the members that qualify at the design stage, reset monthly, 10 bp on the amounts moved.

## 4. Design stage and shortlist

A member qualifies if, from its first usable day to 2024-12-31, it returned at least 10% a year after costs, its largest fall was at most 10%, and its Sharpe ratio over idle dollars (4%) was at least 1.0 (daily returns; monthly for HLP). If two or more qualify, **HB** made of the qualifying members is the one candidate for the exam. If exactly one qualifies, it goes alone. **If none qualifies, the exam is not run and the answer is H0.**

## 5. Exam (2025-01-01 to 2026-10-31), one look

The window has faced 22 candidates (the zero-fee time-of-day rule was the 22nd). One more makes 23: t-statistic bar 2.85. Because pool prices move smoothly from day to day, the t-statistic is computed on **monthly** returns in excess of idle dollars.

**PASS**: t-statistic at or above the bar; at least 10% a year; largest fall at most 20%; positive in 2025 and in 2026. **PROVISIONAL**: everything but the t-statistic. **FAIL**: anything else.

## 6. Decision per outcome

- **No shortlist, or FAIL**: H0. Closed.
- **PROVISIONAL or PASS**: reported to Alex with the risks in section 7 set beside the return, and a forward paper record proposed. No money is deposited anywhere by me. A PASS here would **not** mean the same as a PASS for a trading rule, for the reason in the first bullet below.

The bot stays paused in every case.

## 7. Risks of a false result

- **The risk that matters is not in the data.** A pool like these can lose most of its value in a day through a software exploit, a manipulated price or a venue failure. The four chosen are the ones still standing: Level Finance's pool was drained in 2023, GMX's first-generation pool was exploited in July 2025, and Hyperliquid's own vault was attacked through a thin coin in March 2025 and saved by the venue's validators. A steady record says nothing about that risk, and a t-statistic on a smooth series overstates confidence. The report will show the return beside a plain allowance for it (the return left if one member in four were lost once in the period).
- **Survivorship.** For the reason above the design figures flatter the idea.
- **Not blind.** The author knows HLP's calendar-year returns (2025 +17%, 2026 +8% to October) from the earlier yield survey, and knows in general terms that these pools' yields fell after 2024. No hedged return of any pool has been computed.
- **Short design periods**: 13 to 22 months, all in a rising market. The design stage is weak; the exam window contains the falling market and is the test.
- **Hedge by regression** removes the average exposure, not the exposure on a violent day; the largest fall and worst day are reported for that reason.
- **Pool prices are once a day** from a public price feed, matched to Binance closes at 00:00 UTC. A timing mismatch adds noise to daily hedged returns (it averages out over months).
- **Access.** Each pool needs an on-chain wallet on its network; nothing here is advice to use any of them.
- **Determinism**: each stage is run twice; outputs must match.
