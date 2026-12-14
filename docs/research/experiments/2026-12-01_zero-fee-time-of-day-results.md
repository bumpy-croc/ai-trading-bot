# Time of day on a zero-fee venue: results

**Date**: 2026-12-01
**Status**: COMPLETE. ZB shortlisted at the design stage and FAILED its one look at 2025-26. The window has now faced 22 candidates.
**Prereg**: [2026-12-01_zero-fee-time-of-day-prereg.md](2026-12-01_zero-fee-time-of-day-prereg.md), pushed as `31e1751` before the script existed. Rules, costs and thresholds unchanged.
**Script**: `experiments/strategy_search/zero_fee.py design`, then `exam` (committed before each run; design result `beae88f`).
**Raw output**: `experiments/strategy_search/results/zero_fee_design.json`, `zero_fee_shortlist.json` (`["ZB"]`), `zero_fee_exam.json`.
**Determinism**: both stages run twice, output identical.

## Verdict in plain words

1. **The idea was right about costs and it still fails.** On a venue with no fees the Bitcoin time-of-day rule turns from a loss of 14% a year into a gain: 22.6% a year over 2020-24, and 8.0% a year in 2025-26. The bar is 10% a year with both years positive. 2025 made 24.3%; 2026 lost 7.3%.
2. **The effect is a rising-market effect.** It earned 4.4 bp a day before costs in 2025-26, nearly all of it in 2025. The published research says the same: it does badly in falling markets.
3. **Closed as a stand-alone rule at any fee.** What survives is a fact worth keeping: on a zero-fee venue, in a rising market, this is the one price pattern in the programme that pays.

## Design stage (2020-02-01 to 2024-12-31), 1 bp a side plus funding

| Rule | Before costs, bp a day | After costs | Return a year | Volatility | Sharpe over idle dollars | Largest fall | First half / second half, bp a day | Qualifies |
|---|---|---|---|---|---|---|---|---|
| ZB (BTC, 21:00 to 23:00 UTC) | 8.3 | 6.0 | 22.6% | 17.5% | 1.03 | 27.0% | 9.4 / 2.7 | yes, goes forward |
| ZE (ETH) | 9.3 | 6.9 | 25.3% | 22.7% | 0.93 | 42.0% | 11.4 / 2.5 | yes |
| ZX (half each) | 8.8 | 6.4 | 24.2% | 19.2% | 1.02 | 34.2% | 10.4 / 2.6 | yes |
| ZN (long outside New York hours, short inside) | 17.1 | 11.7 | 20.6% | 68.1% | 0.57 | 60.2% | 11.9 / 11.5 | no |

ZB by year: +58.0%, +38.6%, -20.1%, +15.4%, +34.8%. At 2 bp a side it makes 13.9% a year (Sharpe 0.61); at half a basis point 27.1%.

ZN is a real pattern (Bitcoin gains outside New York hours and loses inside them, in both halves) but it swings as much as Bitcoin itself, with one day of -41%.

## Exam (2025-01-01 to 2026-10-31), ZB only, one look

| Return a year | Volatility | Sharpe over idle dollars | t-statistic (bar 2.84) | Largest fall | Before costs, bp a day | 2025 | 2026 | Verdict |
|---|---|---|---|---|---|---|---|---|
| 8.0% | 11.4% | 0.39 | 0.53 | 11.7% | 4.4 | +24.3% | -7.3% | **FAIL** |

At half a basis point a side: 12.0% a year, 2026 still -4.5%, so still a fail. At 2 bp a side: 0.4% a year.

## What the online research found (2026-12-01)

- **Zero-fee venues exist for retail.** Lighter's standard account pays no maker or taker fee on perpetuals and accepts a 300 ms delay on taker orders (its fee page, and `taker_fee 0.0000` in its public API). Paradex has charged nothing on retail web orders since June 2026 but has a thin book. Binance ran a zero-fee BTC pair from April to July 2026. Measured on Lighter's live book: taking $5,000 of BTC or ETH costs 0.1 to 0.9 bp from the mid price.
- **A zero-fee venue is not a free venue.** Reports of an exploit at Lighter in November 2026 (exposed trading keys used to drain accounts through pool shares) appeared in the same search. The fee saved is paid for in venue risk.
- **Time of day.** Padysak and Vojtko (2022) and Quantpedia's follow-ups: the 21:00 to 23:00 UTC effect is stronger in rising and volatile markets and had a drawdown in 2022-23. No published test covers 2025-26; this file is one.
- **Prediction-market bots.** An on-chain study of 95 million Polymarket transactions found 0.5% of wallets made more than $1,000; simple arbitrage windows fell from about 12 seconds to under 3. Not pursued.
- **Weekend prices of stock futures on Hyperliquid, funding-rate swaps (Boros), cross-venue funding gaps.** Real markets, but the published return claims come from the venues themselves and there is too little history to test. Not pursued.
- **Liquidity vaults** were the one area where independent figures and the programme's own record agreed that money was made in 2025-26. That became the next test: [2026-12-01_house-vaults-prereg.md](2026-12-01_house-vaults-prereg.md).

Sources: [Lighter fee page](https://docs.lighter.xyz/trading/trading-fees); [fee comparison](https://thundermessage.com/crypto-exchange-fee-list); [perp DEX fees](https://perpfinder.com/fees); [Binance zero-fee pair notice](https://x.com/BinanceHelpDesk/status/2043579113466716493); [Quantpedia, seasonality of Bitcoin](https://quantpedia.com/the-seasonality-of-bitcoin/); [Quantpedia, overnight anomalies](https://quantpedia.com/are-there-seasonal-intraday-or-overnight-anomalies-in-bitcoin/); [Quantpedia, overnight sessions](https://quantpedia.com/how-to-profitably-trade-bitcoins-overnight-sessions/); [prediction-market bots](https://www.financemagnates.com/trending/prediction-markets-are-turning-into-a-bot-playground/); [Messari on weekend markets](https://messari.io/report/weekend-trading-evidence-of-price-discovery-in-hyperliquid-s-weekend-markets); [Boros](https://blockworks.com/news/boros-pendle-tokenizes-funding-rates); [Lighter exploit report](https://cryptoslate.com/lighters-exploit-raises-uncomfortable-questions-for-hyperliquids-5-7-billion-market/); [crypto trend factor, JFQA](https://jfqa.org/wp-content/uploads/2024/09/24955-trend-factor-cross-section-crypto-returns.pdf).

## Caveats

- Binance prices stood in for the zero-fee venue's. Since the rule failed, the forward record that would have closed that gap is not started.
- The design period is where the effect was found.
- A version that trades only in rising markets cannot be tested honestly on 2025-26 now: the author has seen that 2025 rose and paid and 2026 fell and did not.

## Decision implied by the prereg

FAIL: H0. Time of day is closed at any fee. The bot stays paused.
