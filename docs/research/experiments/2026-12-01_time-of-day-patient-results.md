# Time of day with patient limit orders: results

**Date**: 2026-12-01
**Status**: COMPLETE at the design stage. Neither candidate qualified, so the exam was not run and the 2025-01..2026-10 window was not touched. H0.
**Prereg**: [2026-12-01_time-of-day-patient-prereg.md](2026-12-01_time-of-day-patient-prereg.md), pushed as `12c109d` before the script existed and before the one-minute data was downloaded. Rules, fees and thresholds unchanged.
**Script**: `experiments/strategy_search/tod_patient.py download --raw DIR`, then `design --raw DIR` (pandas, numpy).
**Raw output**: `experiments/strategy_search/results/tod_patient_design.json`, `tod_patient_shortlist.json` (empty).
**Determinism**: run twice, output byte-identical.
**Data**: 591,600 one-minute bars per coin, 20:00-23:59 UTC, 2020-02-01 to 2026-10-31, no month missing. Only bars to 2024-12-31 were used.

## Verdict in plain words

1. **Resting orders work as hoped and it is still not enough.** Every entry and every exit was filled by a resting order inside its hour, at about the price on the clock (half a basis point better on the way in, about one worse on the way out). Fees fall from 12 bp to 4 bp a day and the rule keeps 4.2 bp a day in both coins: 14.5% a year in BTC and 12.8% in ETH over 2020-2024.
2. **It falls short of the bar and fails the both-halves rule in spirit.** The Sharpe ratio over idle dollars is 0.59 in BTC and 0.45 in ETH (0.7 needed), with largest falls of 34.5% and 48.3%. Before mid-2022 the rule kept 7.7 bp a day in BTC; since then 0.9 bp a day, which is less than idle dollars pay.
3. **The effect has faded to the size of the cheapest possible fee.** Before fees it was 11.7 bp a day in BTC until mid-2022 and 4.9 bp since. A 4 bp round trip is the floor for a retail account on Binance.

## Design stage (2020-02-01 to 2024-12-31)

| Rule | Coin | Before fees, bp a day | After fees, bp a day | Return a year | Sharpe over idle dollars | Largest fall | Entries / exits filled resting | Qualifies |
|---|---|---|---|---|---|---|---|---|
| P1 | BTC | 8.2 | 4.2 | 14.5% | 0.59 | 34.5% | 100% / 100% | no |
| P2 | ETH | 8.2 | 4.2 | 12.8% | 0.45 | 48.3% | 100% / 100% | no |

By year after fees: BTC +67.7%, +12.1%, -19.6%, +14.0%, +13.1% (2020 to 2024); ETH +54.7%, +28.6%, -32.8%, -2.4%, +38.5%.

| Half | BTC before fees | BTC after fees | BTC Sharpe | ETH before fees | ETH after fees | ETH Sharpe |
|---|---|---|---|---|---|---|
| 2020-02 to 2022-06 | 11.7 bp | 7.7 bp | 1.05 | 12.3 bp | 8.3 bp | 0.88 |
| 2022-07 to 2024-12 | 4.9 bp | 0.9 bp | -0.04 | 4.2 bp | 0.2 bp | -0.16 |

Both halves are positive after fees, so the both-halves rule is met on its wording; the Sharpe requirement is what fails. The second half earns less than idle dollars.

## Caveats

- **One-minute bars cannot show queue position.** The fill rule counts a fill only when the market trades through the order's price, which is conservative on whether it fills. It says nothing about orders that would have been pulled and replaced within the minute.
- **The design period is where the effect was found.** The figures above are therefore flattering, and still fall short.
- **The exam was not run.** Nothing here says what the rule did in 2025-26. Given the decline it would need the effect to have grown back.

## Decision implied by the prereg

- No shortlist: **H0**. The time-of-day effect is closed as a trading rule. It remains a real regularity that is useful only for timing trades one was going to make anyway (buying before 21:00 UTC has been about 8 bp better than buying after 23:00).
- Nothing is built. The bot stays paused. The exam window stays at 18 candidates.
