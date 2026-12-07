# Changelog

All notable changes to the AI Trading Bot project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

> **Maintainer Note**: This is a living document. Update after completing features, bug fixes, or significant changes. Use the `/update-docs` command to auto-populate entries.

---

## [Unreleased]

### Added
- **Being the house, part two** (research; `docs/research/experiments/2026-12-01_house-vaults-replication-*.md`,
  `experiments/strategy_search/{house,house_risk}.py`). The hedged-pool rule repeated on twelve pools it had not
  seen: 13.1% a year in 2025-26, largest fall 3.1%, a second preregistered pass. Measured from every futures
  venue's record, exploits have cost about 5% of deposits a year, arriving as rare near-total losses (Mango 2022,
  Drift 2026). Net of that the edge is about 4 points a year over idle dollars on average, and at the pace of
  autumn 2026 (6% to 7% a year) it does not cover its risk. Forward paper record only. No money, no build.
- **Being the house, and time of day at zero fees** (research; `docs/research/experiments/2026-12-01_house-vaults-*.md`,
  `2026-12-01_zero-fee-time-of-day-*.md`, `experiments/strategy_search/{house,zero_fee}.py`). After Alex asked
  for more, online research found futures venues that charge retail accounts no fee. Re-costed there, the
  Bitcoin time-of-day rule made 8% a year in 2025-26 (+24% in 2025, -7% in 2026): fails. A hedged basket of
  three venue liquidity pools (JLP, GMX GM, HLP) made 12.8% a year in 2025-26 with a largest fall of 1.4%:
  the first candidate to pass its preregistered test. It is pay for exploit risk and its pace since April
  2026 is about 6% a year. Forward paper record from 2026-11-01, verdict 2027-05-26. No money, no build.
- **Last round on past data: three leads** (research; `docs/research/experiments/2026-12-01_last-round-three-leads-*.md`,
  `experiments/strategy_search/{options,positioning,listing_news}.py`). Selling one-month Bitcoin options and
  hedging daily made 7.7% a year in 2025-26 (10% needed; positive every year 2020-26; fails). Daily buying
  pressure costs more to trade than it earns. Shorting coins Binance announces it will delist made 18% a year
  on the account in 2025-26 but on 63 events with weak statistics: provisional, forward paper record only,
  scored 2027-05-26. Buying them for a bounce loses. The search on free historical data is complete. No build.
- **Five new idea families for the bot** (research; `docs/research/experiments/2026-12-01_*.md`,
  `experiments/strategy_search/{options,positioning,vaults,quick_checks,tod_patient}.py`). Alex asked for new
  ideas. Tested on data to 2024 with a shortlist rule each: selling weekly BTC/ETH options at real Deribit
  prices (lost: premium no larger than the moves), ranking coins by Binance customers' positioning (nothing
  holds in both 2022-23 and 2024 once coin size is removed), following Hyperliquid vaults by past record
  (the average large vault lost 45% a year; records do not persist), time of day (8 bp a day before costs
  between 21:00 and 23:00 UTC, 12 bp to trade; 4 bp with resting orders, Sharpe 0.59, faded since 2022),
  and mood gauges for timing Bitcoin. Nothing shortlisted; the 2025-26 exam window was not used. No build.
- **Paper portfolio managed by Claude** (research; `docs/research/experiments/2026-11-24_paper-portfolio-prereg.md`,
  `experiments/paper_portfolio.py`, `docs/research/paper_portfolio/`). Alex chose a six-month paper test of
  discretionary management: £5,000, 18 ordinary London-listed funds, weekly reviews, every decision pushed
  before the close it fills at, scored against a world index fund on 2027-05-26. Opening decision recorded
  2026-11-24. No money.
- **Slow forex patterns** (research; `docs/research/experiments/2026-11-24_fx-slow-patterns-*.md`,
  `experiments/fx_slow_patterns.py`). Alex asked for patterns over weeks, months and years. 31 candidates
  (weekly reversal, 1 to 12 month momentum, calendar seasonality, five-year value, a carry/momentum/value
  blend) scanned on nine major pairs over 1987-2014 only. Best Sharpe after retail costs 0.28 (0.63 before);
  none reaches the 0.40 needed to go to the 2015-2026 exam, which was not run. Seasonal and weekday averages
  beyond two standard errors match the number chance gives. No build.
- **Plain portfolios in pounds, 1997-2026** (research; `docs/research/experiments/2026-11-24_gbp-portfolios-10pct-*.md`,
  `experiments/gbp_portfolios.py`). Alex asked what returns 10% a year outside crypto. Seven portfolios a UK
  account can hold: US stocks 10.6% a year (5.9% then 15.7% by half, a 52% fall and 11.5 years to recover),
  world stocks 9.2%, 60/40 7.7%, a ten-month trend filter 9.9% with a 21% fall, 2x versions 13.6% to 14.5%
  with falls of 44% to 86%. None reaches 10% in both halves without a fall of more than 40%. A record, not a
  forecast; nothing built.
- **Dollar yields on-chain** (research; `docs/research/experiments/2026-11-24_dollar-yield-*.md`,
  `yields.py dollar`). 200 large stablecoin pools, five monthly rules, 2025-26, survivors only (an upper
  bound). Every large pool equal weight: 3.1% / 2.5%. Lending top three: 5.2% / 5.4%. Any pool top three:
  6.6% / 8.2%, reached by holding new synthetic-dollar tokens. Exchange pools about 0%. None reaches 7% in
  both years; established lending pays 3 to 4%. No build.
- **Token-unlock short** (research; `docs/research/experiments/2026-11-24_token-unlock-short-*.md`,
  `experiments/strategy_search/unlocks.py`). Short a coin around large team and investor unlocks (877
  events on 76 coins from DefiLlama's schedules), hedged with a basket of similar coins. On 2022-24 no
  window qualifies: a small median gain is wiped out by squeezes (about one position in fifteen hits the 30%
  stop). The apparent 50-100% in 2024 with a BTC hedge is small coins falling against BTC. Stopped at the
  design stage; the 2025-26 window was not touched.
- **Trend book on 2025-26, one-off exam** (research;
  `docs/research/experiments/2026-11-24_trend-book-2025-26-exam-*.md`, `adaptive.py exam`). After Alex
  allowed one look per candidate at the used 2025-26 window with a stricter bar: the plain trend book B0
  made 4.6% a year (Sharpe 0.12 above idle dollars, drawdown 14.1%) while the coins it trades fell 70%;
  its quiet-market version Q1 made 7.9% a year and lost 5.4% in 2025. Both fail; Q1 is closed; B0's forward
  paper recording continues unchanged.
- **Hedged staking on 16 coins and two mixes** (research;
  `docs/research/experiments/2026-11-24_hedged-staking-wide-*.md`, `yields.py hedged-wide`). Equal weight
  across all coins: +2.6% (2025), −4.2% (2026). Top three by last month's yield: +8.5% (2025), +0.2% (2026).
  High staking yields are offset by funding paid by the short (APT, ICP, BERA). Only LINK cleared 7% in
  both years, seen in hindsight. No build.
- **Spike-fade test and its replication** (research;
  `docs/research/experiments/2026-11-23_spike-fade-*.md`, `experiments/strategy_search/spike_sim.py`).
  Far resting orders that fill only in sudden jumps, closed after five minutes. Positive after costs on
  ETH, SOL and XRP in 2025-26 (+12.5 bp a trade, 301 trades) but short of its evidence bar; the unchanged
  rule then lost 2.2 bp a trade over 3,422 trades on six further sets, with one account wiped out in
  the year that contained real liquidation cascades. Closed. No build.
- **Hedged staking yield measurement** (research;
  `docs/research/experiments/2026-11-23_hedged-staking-yield-*.md`, `experiments/strategy_search/yields.py hedged`).
  A staking token held against a short in the same coin's perp paid 10-14% a year on ETH in 2023-24,
  6.1% in 2025 and 3.4% in 2026; SOL paid 3.7% in 2026. No better than lending now. No build.
- **Backtest of the naive "quote around the last trade" market maker** (research;
  `docs/research/experiments/2026-11-23_naive-market-maker-*.md`). A tick-level simulator
  (`experiments/strategy_search/mm_data.py`, `mm_sim.py`) run on a year of BTCUSDT perp trades
  (580 million) over 25 preregistered settings. It loses at the standard maker fee in 24 of 25:
  quoting 5 bp away and refreshing every second lost 198% of the account, and anything within 2 bp
  lost about 1 bp per dollar traded before fees. No build. No live or staging change.
- **Out-of-sample test of the most used public freqtrade strategy** (research;
  `docs/research/experiments/2026-11-11_nfi-frozen-oos-*.md`). NostalgiaForInfinity as it stood on
  30 December 2024, unmodified, run once on 2025-01 to 2026-10 (`experiments/strategy_search/nfi_data.py`,
  `nfi_run.py`). It ended +33.7% but fails the preregistered gates: a 53.6% drawdown marked to market
  (freqtrade's own report shows 14.2%, counting closed trades only) and a Sharpe ratio of 0.50. No trial.
  No live or staging change.
- **Slow many-coin trend paper trader** (research;
  `docs/research/experiments/2026-11-11_slow-adaptive-trend-*.md`). Stage A tested four pre-specified
  changes to the Phase 1b slow trend book on 2020-24 data (`experiments/strategy_search/adaptive.py`):
  holding only coins whose trends all agree, a wider universe, a market-type switch and a
  gradient-boosted ranker. None beat the plain book, so the plain book alone is recorded forward.
  `tools/paper_trend_recorder.py`, run each morning by `.github/workflows/paper-trend-recorder.yml`,
  writes the book's target weights to the `data/paper-trend-recorder` branch before the prices they
  are filled at exist; `experiments/strategy_search/paper_score.py` scores them at weeks 8, 26 and 52.
  Public archive data only: no account, no orders, no money. No live or staging change.
- **Event-driven intraday research** (Phase 1d). `experiments/strategy_search/events.py` tests three
  preregistered hourly event trades across the Binance perp universe (funding-settlement capture, buying
  capitulation, following volume breakouts); `yields.py` records what passive dollar yields actually paid
  (Hyperliquid HLP vault, Aave, sUSDe). All three trades fail after costs: see
  `docs/research/experiments/2026-11-11_event-driven-intraday-results.md`. No live or staging change.
- **Polymarket forward recorder** (research;
  `docs/research/experiments/2026-11-11_polymarket-forward-underdogs-prereg.md`).
  `tools/polymarket_recorder.py`, run every 6 hours by `.github/workflows/polymarket-recorder.yml`,
  saves the bid, ask, volume so far and fee rate of every open Polymarket market with at least $100k
  traded to the `data/polymarket-recorder` branch. `experiments/polymarket_forward_score.py` scores
  the preregistered underdog test from those snapshots on 2027-02-08. Public listing only: no
  account, no orders, no money. No live or staging change.
- **Other-markets bake-off** (research; `docs/research/experiments/2026-11-10_other-markets-bakeoff-*.md`).
  Preregistered test of the bot's prediction method on forex and ETFs, plus nine published rule-based
  strategies (FX carry and trend, multi-asset trend, dual momentum, sector rotation, RSI-2, turn of
  the month, volatility premium). All 15 candidates fail their gates on 2015-2026; passive controls
  (60/40, S&P 500) beat every one. Scripts: `experiments/fx_predictability.py`,
  `experiments/markets_bakeoff.py`, `experiments/markets_common.py`. No live or staging change.
- **Prediction-market favourites test** (research;
  `docs/research/experiments/2026-11-10_prediction-market-favourites-*.md`). Preregistered test of
  buying favourites on 14,630 resolved Polymarket markets and holding to resolution. All 3 candidates
  fail: favourites won less often than their price implied. Script:
  `experiments/polymarket_favourites.py`. No live or staging change.
- **Wide strategy search and cross-venue funding arbitrage research** (#1324). `experiments/strategy_search/`
  downloads every Binance USDT perp that ever listed (public archive, delisted coins included), and
  backtests eight long/short and market-neutral families (21 variants) plus a Binance-vs-Hyperliquid
  same-coin funding arbitrage, each against a preregistered holdout. All fail the 2025-26 holdout:
  see `docs/research/experiments/2026-11-10_strategy-search-results.md` and
  `2026-11-10_cross-venue-funding-arb-results.md`. No live or staging change.
- **Funding-rate watcher** (log.md D-2026-11-10-02). `tools/funding_watch.py`, run daily by
  `.github/workflows/funding-watch.yml`, alerts (one `funding-watch` issue plus the alert webhook)
  when the trailing 7-day BTC or ETH perp funding goes above 10%/yr, the point where the funding
  carry strategy from the #1315 bake-off becomes worth building. Falls back Binance → OKX →
  Hyperliquid and fails loudly when no source is reachable.
- **External write-gap watchdog** (#689, #669). `atb live-control watchdog` (run every 30 minutes
  by `.github/workflows/heartbeat-monitor.yml`, superseding the account_history-only
  `scripts/check_heartbeat.py`) pages when
  `account_history` or the hourly loop-state `system_events` row stops being written. It writes
  `HEARTBEAT_GAP` / `HEARTBEAT_GAP_CLEARED` rows, pages the webhook, and re-pages on the shared
  escalating schedule (`src/infrastructure/paging_schedule.py`, now also used by
  `LatchedConditionMonitor`). See `docs/monitoring.md`.
- **`AUDIT_WRITE_FAILED`, `DB_UNREACHABLE` and `DB_OUTAGE_RECOVERED` events** (#689, #669).
  `DatabaseManager.log_audit_event` no longer raises (a failed audit write used to abort the
  balance heal it documented) and reports failures to the engine; a sustained database outage
  pages after 5 minutes and leaves a durable recovery row.
- **Model artifact retention policy and `atb models cleanup`** (#792). Lists old version
  directories under `src/ml/models/` that no `latest` symlink, config, `docs/research` note, or
  newest-N rule protects, with the bytes each frees. Dry run by default; deletes only with
  `--apply`; aborts on a dangling or out-of-tree symlink; never touches a symlink. Policy documented
  in `docs/prediction.md`.
### Changed
- **Docs archived and refreshed** (#793). The three `PHASE1_*` docs, all nine ExecPlans and the four
  `docs/issues/` write-ups moved to `docs/archive/`, each with a header naming the archive date and
  the doc that supersedes it. `docs/technical_debt.md` is rewritten from measured state (the stale
  2025-11-21 snapshot is kept in `docs/archive/`). `docs/README.md` indexes every doc and defines the
  ExecPlan lifecycle (active in `.agents/plans/`, closed in `docs/archive/execplans/`).

### Removed
- **`Optimizer MVP` workflow** (#793). It ran `scripts/run_optimizer.py`, which was deleted in #335,
  so every daily scheduled run was failing.
### Removed
- **Stale migration backup directory under `migrations/`** (#791). 15 pre-baseline migrations,
  including a duplicate `0001_initial_schema`, are gone from the tree (still in git history).
  Nothing referenced the directory; `alembic heads` still returns the single head
  `0015_balance_session_id_idx`.
  `docs/database.md` now documents the migration workflow.
### Added
- **mypy now runs in CI** (#1111). New `type-check` job in `.github/workflows/tests.yml` runs
  `python bin/run_mypy.py` over `src/` and `cli/`. Measured backlog on `develop` is zero errors
  across 358 files, so the whole tree is gated. `bin/run_mypy.py` now makes a single mypy
  invocation instead of one process per file, and `tests/unit/test_run_mypy.py` proves it fails on a
  type error.

### Fixed
- **keras pinned to 3.15.1** (`requirements.txt`, #1329). keras 3.16.0, pulled in unpinned by tensorflow 2.19.0, passes
  `copy=None` to `np.array`, which numpy 1.26.4 rejects, so `model.fit` failed at the first epoch end with
  `ReduceLROnPlateau` and `unit-tests (1)` went red. The live bot image (`requirements-server.txt`) was never affected.
- **Restart adopts OPEN positions only after exchange verification** (#683). In live mode
  `carry_forward_open_positions` now checks every OPEN DB row for the traded symbol, strategy
  and mode, in the current session or any ended session, against the exchange before loading it
  (`ExchangePositionVerifier`, `src/engines/live/position_adoption.py`). The base-asset
  holding (margin long `netAsset`, margin short borrowed, spot wallet total) is allocated
  across the rows newest first, so two same-symbol rows can no longer both be backed by one
  balance. Real inventory is adopted (resized through `current_size` when only part remains,
  with its stop ensured by the startup reconciler), a phantom is closed through the
  reconciler's balance-neutral external-close path and paged (`PHANTOM_POSITION_CLOSED`),
  dust below the exchange minimum is treated as a phantom, and an unconfirmed lookup adopts
  and closes nothing, pages (`ADOPTION_UNVERIFIED`) and latches close-only. This replaces the
  previous-session-only carry-forward (#677) for live mode, so a real position stranded under
  an older session is adopted too; crash restarts verify the reused session's own rows the
  same way. Paper mode keeps the previous-session carry-forward.
- **Live max-drawdown hard cap now sees unrealized losses** (#1267). The guard compared only
  realized balance with its peak, so an open position could run deep underwater while the cap
  stayed silent. It now trips on `max(balance leg, equity leg)`: the balance leg is the old
  condition (never looser), the equity leg is mark-to-market equity vs its own session peak
  (seeded from `account_history.equity`). The equity leg is skipped with a WARNING (and a page
  after `DRAWDOWN_MARK_MAX_AGE_SECONDS`) when marks are invalid, stale, or not yet re-priced
  after a restart; its peak and an equity-only breach each need two consecutive distinct marks;
  new confirmed equity peaks are snapshotted to `account_history`; the balance leg now also
  runs on market-data-gap iterations; a partial exit rescales the open mark immediately.
  `account_history.drawdown` now uses the same worse-of-both basis. New
  `LivePositionTracker.mark_reading()` exposes unrealized P&L with an explicit freshness flag.
- **A ledger-rejected close no longer undoes an already-filled exchange close** (#1261). When
  `log_trade(balance_delta=...)` is refused by the ledger (the resulting balance would be
  negative), the Trade insert and Position CLOSED flip still commit; the ledger is left
  unchanged and a CRITICAL `reconciliation_audit_events` row is written in the same
  transaction, and the live exit path enters close-only mode (the ledger no longer matches the
  exchange). Previously the abort left the DB position OPEN after the exchange position was
  gone (phantom position). `log_trade(balance_delta=...)` also refuses, under the ledger lock,
  to book a position that already has a terminal Trade (`DuplicateCloseError`).
- **Offline-SL and reconcile-exit closes commit the position close, Trade and balance in one
  transaction** (#1223). `_close_position_from_filled_sl` and `_reconcile_filled_exit` no longer
  close the row in a separate upfront transaction, so a crash can no longer leave a CLOSED
  position with its PnL dropped. A failed write now leaves the position OPEN and tracked for
  retry (`_reconcile_filled_exit` raises so the order journal stays SUBMITTED).
- **Margin user-data WebSocket now actually re-establishes without a restart** (#723, #616, #729).
  Root cause, reproduced against the real python-binance stack with a fake ws-api server: an
  in-place re-subscribe reuses one cached `KeepAliveWebsocket`, so the previous listener's exit
  unsubscribes the NEW subscription; the first margin socket's key is `None` so `stop_socket`
  was never called for it; and a subscribe racing the ws-api reconnect times out and kills the
  listener silently while a ws-api ping (the #907 liveness check) keeps passing. Recovery now
  rebuilds the stream on a fresh TWM by default (`FEATURE_WS_USER_HARD_RECONNECT` default on),
  a failed subscribe flags RESYNCING immediately, RESYNCING recovery shares the circuit breaker
  and backoff instead of rebuilding every cycle, and teardown is clean: the ws-api is quiesced
  before `twm.stop()` (no `Error stopping client`), the loop is drained before closing (no
  `Task was destroyed but it is pending`), listener keys of dead tasks are released so the
  manager thread exits, and the TWM thread is a daemon. `stop_streams()` and rebuilds are
  serialised so a shutdown can no longer be followed by a stray rebuilt TWM.
- **REST-fallback freshness is candle-aware, and a stale-data streak is announced** (#983). With
  the kline WebSocket down the loop reads REST frames whose tail bar is the forming candle; its
  open time was compared against a flat 120s, so a 1h strategy passed the freshness gate only
  for the first ~2 minutes of each hour and the loop `continue`d past entries AND in-engine
  exits (trailing stops, strategy/time exits) the rest of the time, with only a debug line. The
  limit is now `interval + 120s` (a tail bar older than that still means the current candle is
  missing; unknown timeframe keeps the strict 120s), and a gate failing for over 10 minutes
  latches a `MARKET_DATA_STALE` row/page through the latched-condition monitor until it clears.
- **All exchange-bound numerics go through one precision module** (#789).
  `snap_to_step` (exact decimal) replaces every `round(x / step) * step` / `math.floor(x / step)
  * step` site (stop/limit price, SL quantity, entry/close lot normalization, close sizing).
  `BinanceProvider.place_order` and `place_stop_loss_order` pass quantity, `price` and `stopPrice`
  through a final guard that strips float noise (WARNING with the corrected value), logs an
  off-step value at ERROR without moving it, and serializes fixed-point strings. Previously
  `place_order` sent raw floats for `price`/`stopPrice` and `place_stop_loss_order` used
  `str(float)` (scientific notation below 1e-4). Margin repay amounts and Coinbase order bodies
  are fixed-point too. `test_exchange_numeric_guard.py` fails on any new raw step-snap.
- **An ended trading session no longer leaves OPEN position rows silently** (#1044, #1232).
  `DatabaseManager.end_trading_session` now handles the session's OPEN rows in the same
  transaction: PAPER sessions the engine stops keep them for restart carry-forward (listed on the
  `ENGINE_STOP` event); PAPER/BACKTEST sessions ended without carry-forward close them
  balance-neutrally (no trade row, no ledger write, one `reconciliation_audit_events` row each,
  `SESSION_ENDED_OPEN_POSITIONS_CLOSED` event); LIVE sessions never touch the rows and record a
  critical `LIVE_SESSION_ENDED_WITH_OPEN_POSITIONS` event. New
  `get_open_positions_in_ended_sessions()` is the monitoring check, run at engine startup
  (`OPEN_POSITIONS_IN_ENDED_SESSIONS` event). New `atb db close-stale-positions` lists such rows
  and, only with `--apply`, closes the non-LIVE ones balance-neutrally.
- **Correlated-exposure cap now binds in `compute_size_reduction_factor`; admin login rejects
  backslash open redirects** (#750). The old `max / projected` scaling only enforced the cap
  when the group was empty (group at the 0.10 cap + candidate 0.10 left 0.15). The candidate
  now shrinks to the remaining headroom `(max - current) / candidate`, so existing + new never
  exceeds the cap, including for callers that skip the later clamp
  (`calculate_position_fraction(correlation_ctx=...)`, live only). Backtest sizing is
  unchanged: the handler clamp already bound the cap there. The admin `is_safe_redirect_url` is a module-level allow-list check (single
  leading `/`, no backslash or control characters, no `//`, also after percent-decoding), so
  `/\evil.com` and encoded variants fall back to the admin index.
- **Local training no longer promotes a model as a side effect** (#1242). `save_artifacts`, the
  meta-label export and the legacy price trainer used to point `{symbol}/{type}/latest` at every
  trained bundle, so any local run (and `atb train cloud --provider local`) published a candidate to
  the registry, which serves every `latest` as production. `TrainingConfig.set_latest` (default
  off) now gates the symlink; opt in with `atb train model|price --set-latest`, or
  `atb live-control train --auto-deploy`, which trains without touching `latest` and then gates the
  new bundle (in the registry namespace it was written to) through the #801 gate; a failed first
  model is left with no `latest` instead of being served. `atb train cloud --set-latest` now also covers the local provider. A bare
  `live-control train` no longer leaves an unvalidated `latest` behind; promote with `deploy-model`.
  A new `model-promotion-check` workflow (`tools/check_promotion_log.py`) fails a PR whose
  `docs/research/model-promotions.md` adds a `NO CHANGE` entry while a `src/ml/models/**/latest`
  pointer also changes.
- **Regime switches in a pinned backtest honor the model pin** (#1258). `Backtester` takes a
  `model_version` (`atb backtest` passes the resolved pin) and hands it to `RegimeHandler`, which
  threads it through `call_strategy_factory`. A switched-in `ml_basic` scores with the pinned
  version; an ML target whose factory cannot honor the pin (`ml_adaptive`, `ml_sentiment`,
  `ensemble_weighted`) is refused with an error log instead of silently resolving `latest`, and
  the refusal is listed under `failed_switches` in the regime results. `momentum_leverage` and
  `leveraged_regime` (momentum mode) load no model and switch normally. The CLI does not enable
  regime switching today, so this applies to programmatic `Backtester(enable_regime_switching=True)`.
- **Backtest scale-in slices are booked from their own fill price** (#734). The backtest engine
  measured every slice from the first entry, so a scale-in at +3% that then reached +4% was booked
  at +4% instead of ~+0.97%. `ActiveTrade` now carries a quantity-weighted `avg_cost_price`
  (`cost_basis_price`); the final close, per-leg partial-exit P&L and fees, the exit fee notional,
  margin interest and the unrealized-P&L equity sample use it. `entry_price` and every trigger
  (partial-exit targets, trailing activation, breakeven) are unchanged. Backtests of strategies
  that scale in (hyper_growth) will report different returns; runs without a scale-in are
  unchanged. The live tracker has the same booking error, but live scale-ins are disabled.
- **Drained positions no longer read back as full size in the DB** (#734). `apply_partial_exit_update`
  and `apply_scale_in_update` used `position.current_size or position.size`, so a `current_size` of
  0.0 (fully consumed by partial exits) was treated as the full `size` on the next update. They now
  fall back to `size` only when the column is NULL.
- **Developer-tooling guards no longer fail silently** (#1138, #1147, #1136, #1151).
  The Makefile resolves its interpreter (`$VIRTUAL_ENV`, `.venv`, the primary's `.venv`, then
  `python3`) instead of invoking bare `python`, so `make hooks` runs in a fresh shell, and fails
  loudly when none exists. `tools/install_git_hooks.py` installs and checks against
  `origin/develop` rather than the primary checkout (held on `main`), which used to downgrade a
  fixed hook and report false drift. New `tools/check_install_state.py` / `make install-check`
  runs the shim, hook and merge-driver `--check`s together, and `.githooks/pre-push` runs it on
  every push as a non-blocking warning. The hook also serialises runs behind a per-user lock
  (stale and dead-owner takeover) and kills its pytest process group when the `git push` that
  started it is gone, so overlapping pushes no longer pile up orphaned suites.
  `tools/primary_checkout_guard.py` no longer treats a
  redirect (`2>/dev/null`) as a relative operand, and now also pins a session by the worktree its
  calls touch (`cd <worktree>`, a mutating `git -C`, an `Edit` inside one), so a session whose shell cwd
  resets to the primary on every call is guarded. That inferred pin refuses writes to the primary
  but leaves `.claude/state/`, standup briefs and the retro agenda writable and skips the
  relative-read check, because the PM daemon has the same shape.
- **Account sync no longer warns about the bot's own stop-loss order** (#1259). Protective stops
  are stored on `positions.stop_loss_order_id`, never in `orders`, so the hourly sync logged
  "New order found on exchange" for every resting stop. `_sync_orders` now skips ids that equal an
  open position's `stop_loss_order_id`; a genuinely foreign order still warns.
- **Zero-size BUY/SELL decisions name the component that zeroed them** (#1045). `Strategy` adds
  `size_zero_reason` (`risk_manager(<name>):<detail>` or `position_sizer(<name>):<detail>`) to the
  decision metadata and a `ZeroSizeReason:` suffix to the `Decision:` log line.
  `RiskManager`/`PositionSizer` gained a side-effect-free `explain_zero_size` hook, implemented for
  `FlatRiskManager` (confidence floor), `ConfidenceWeightedSizer` and `LeveragedPositionSizer`
  (zero-leverage regime). The live entry coordinator persists the reason and the entry handler's
  block reasons in `strategy_executions.reasons`, and logs when a downstream gate (correlation,
  dynamic risk, exposure cap) takes a sized entry to zero.
- **Regression test for the Decimal load boundary** (#675). A real-database round trip asserts
  `get_active_positions` and `LivePositionTracker.recover_positions` never yield a `Decimal`.
- **Pre-push fast suite no longer fails under machine load.** The session DB fixture decided
  whether to start a Postgres container from the list *before* `-m`/`-k` deselection, so
  `-m fast` over `tests/unit` started one container per xdist worker and the 30s per-test
  timeout failed the first test on each worker. It now looks at the tests that will actually run.
  Wall-clock tests (rate limit, circuit breaker, WS filter, feature/model caches, live-timeout
  escalation) use injected clocks or hung-until-teardown calls instead of real sleeps; the
  backtest scale tests use a model-free strategy and smaller datasets; `tests/benchmark` is
  skipped unless requested (`pytest tests/benchmark`, `-m benchmark`, or `ATB_RUN_BENCHMARKS=1`).
- **Regime-switched strategies now use the run's timeframe and symbol** (#1256).
  `RegimeHandler._load_strategy` builds strategies through `call_strategy_factory`, so a switch in
  a 4h run selects a 4h model bundle; a missing bundle aborts the switch instead of using 1h.
- **Run timeframe now reaches ML strategy presets** (#1253). `call_strategy_factory` takes a
  `timeframe` (threaded only to factories that declare it), and `atb backtest`, `atb live`, the
  live `StrategyManager` and the experiment runners pass it. `ml_adaptive`, `hyper_growth` and
  `ensemble_weighted` gained a `timeframe` parameter, so a 4h run selects a 4h model bundle and
  fails at startup when none exists instead of scoring with the 1h default.
- **ML pipeline / evaluation integrity fixes** (#1023, #1135, #1146, #1154, #1003).
  `PredictionConfig.model_registry_path` is anchored to the repo root instead of the process
  cwd, and `PredictionModelRegistry` raises when the directory is missing, so an exam run from
  another directory can no longer report an all-HOLD/0-trade result. Cloud artifact sync no
  longer moves any `latest` symlink unless `atb train cloud --set-latest` is passed (the
  registry loads every `latest` as production), and a `{symbol}/{type}` directory without `latest` is
  no longer served by `select_bundle` (explicit version pinning still works). New `src/ml/promotion_gate.py`
  scores the weekly-retrain 2-of-3 gate with NO_RESULT legs (profit factor with fewer than 3
  losing trades, return differences below 0.5pp/$1) and an INCONCLUSIVE verdict that retains the
  incumbent. `uses_rolling_minmax_features` derives price-scale targets from
  `task_types.PRICE_SCALE_TARGET_TYPES` and warns on unknown target types. The meta-label
  fire-generation checkpoint fingerprint now includes the resolved primary-model bundle key
  (`MLBasicSignalGenerator.resolved_model_identity()`), so a retrained primary never resumes
  stale fires.
- **Periodic reconciler detects an OPEN DB position missing from the tracker even with no
  stop resting** (#1245). A per-cycle, two-sighting id comparison against
  the new lightweight `get_open_position_refs` (account-sync `exchange_sync` rows excluded) pages CRITICAL and latches close-only, like the orphan-sweep's
  stop-based finding. Re-adoption remains a restart/operator action.
- **Restart recovery keeps trailing-stop state, remaining exposure and MFE/MAE peaks**
  (#742, #993). `LiveSessionRecoverer.recover_active_positions` now restores
  `trailing_stop_activated`/`trailing_stop_price`/`breakeven_triggered`, registers the risk
  manager at `current_size` (not the original size), and both recovery paths seed the
  `MFEMAETracker` from the persisted `mfe`/`mae` columns so the first post-restart persist no
  longer overwrites the stored peaks.
- **A close aborted because its quantity is unsellable now records a durable, paged event**
  (#1240). Once `min_notional` was known locally, a sub-minimum close stopped reaching Binance
  (no more -1013 `system_events` row) and only logged. `_close_live_order` now writes one
  `CLOSE_QUANTITY_UNSELLABLE` event (critical) plus an alert per (symbol, cause), carrying the
  reason (`min_notional`, `min_qty`, `lot_sizing`), re-announced hourly. A zero quantity caused
  by the holdings cap now records `CLOSE_INVENTORY_LOCKED` and feeds the close-only latch.
- **Data downloads no longer silently fall back to CoinGecko, and the cache validates on
  load** (#982). `atb data download|prefill-cache|preload-offline` pin the Binance provider
  and fail loudly on Binance errors. `CachedDataProvider` sorts and de-duplicates (keep last)
  cached candles on load, persists the repair, and warns; `atb data cache-manager audit`
  scans existing parquet files for duplicate/unsorted timestamps.
- **Direct-`ComponentStrategy` live entry path now enforces the `enter_short` opt-in**
  (#1031). It routes through the shared `extract_entry_plan` chokepoint, so a SELL
  without `enter_short` metadata can no longer open a short on that path.
- **Live engine logs the resolved time-exit policy at boot** (#1083). A strategy with
  no `time_exits` config has no time-based exit (same in backtest); the log makes
  that explicit. Behavior is unchanged.
- **Backtest trade records now carry the whole position's P&L when partial exits were taken** (#837).
  A position fully consumed by partial exits was recorded as a zero-P&L trade, and a
  winner stopped out after partials as a loser, so `win_rate`/`profit_factor` disagreed with
  `total_return`. `PositionTracker` accumulates banked partial P&L on the trade and
  `close_position` adds it to the recorded `Trade.pnl`/`pnl_percent`; the balance is still credited
  per leg, so `final_balance` is unchanged. `Trade.pnl` stays gross of exit fees/interest (banked
  partials are net of slippage, gross of fee), so `sum(trade.pnl)` differs from
  `final_balance - initial_balance` when fees > 0; partial-exit fees/slippage are added to the
  reported fee totals and DB `commission`. Positions fully consumed by partials persist at their
  original size (the final-leg size is zero and `log_trade` rejects it). Live still records the
  final leg only (#1234); DB `trades.pnl_percent` ignores banked partials (#1249).
- **`Backtester` early-stop drawdown threshold always comes from the hydrated risk manager** (#1089).
  A bare `Backtester` used a hardcoded 0.5 instead of the ratified 20% cap.
- **`BinanceProvider.get_symbol_info` now reads the `NOTIONAL` filter** (falling back to
  legacy `MIN_NOTIONAL`) — Binance no longer returns `MIN_NOTIONAL`, so `min_notional` was
  always 0 and the execution engine's pre-trade minimum-notional guard was dead (#1062).
- **One Binance order-type mapping table** (`src/data_providers/binance_order_types.py`)
  shared by the REST and WebSocket parsing paths; unknown types now log a warning instead of
  silently becoming MARKET (#1158).

### Changed
- **Entry-path stop-loss placement now threads `reason_code` through and defers on a
  terminal UNCONFIRMED refusal instead of always emergency-closing, but only when the
  periodic reconciler is confirmed alive** (#1218, follow-up to #1160).
  `LiveStopLossManager.place_protection()` now returns a `StopLossPlacementResult`
  (`order_id` + `refuse_reason_code`) instead of a bare `str | None`, capturing the full
  `StopPlacementDecision` from the guard instead of just its free-text `reason`. When all
  `DEFAULT_STOP_LOSS_MAX_RETRIES` placement attempts terminate in an `UNCONFIRMED` guard
  refusal (the exchange open-orders lookup itself couldn't be confirmed — a transient
  blip, not a genuine conflict) AND `PeriodicReconciler.is_running` is true,
  `entry_coordinator.py`'s post-entry flow now leaves the freshly-opened position tracked
  for the next periodic-reconciler pass instead of emergency-market-selling it, mirroring
  #1160's startup-recovery fix. Unlike #1160's recovered-position case, a fresh position
  is skipped by `exit_coordinator.py`'s same-bar-entry guard for the rest of the bar it
  was entered on, so the live loop's in-memory `_check_exit_conditions` is *not* active
  during the defer window either — the actual backstop is the periodic reconciler
  re-placing the exchange-side stop on its next pass (~`interval` seconds), which is why
  deferring is gated on that reconciler actually being alive; when it is not, this falls
  through to the same emergency-close path a confirmed conflict
  (`AMBIGUOUS`/`WRONG_SIDE`/`PRICE_MISMATCH`/`NO_ACCESSOR`) always takes.
- **Consolidated the duplicated "held quantity" scaling in `reconciliation.py`** (#1208).
  ~17 independent inline reimplementations of `qty * (current_size / original_size)` —
  used for stop-loss re-placement sizing, external-close/margin-position threshold checks,
  balance-notional estimates, and P&L on close — had inconsistent (or missing) overflow
  and finiteness guards. Extracted one shared `held_base_quantity()` helper (in
  `trade_close_accounting.py`, alongside the existing `_closed_base_quantity`) and routed
  every call site, plus `LiveStopLossManager.held_protection_quantity`, through it.

  The new helper mirrors `_closed_base_quantity`'s guard semantics and adds an
  `allow_scale_in` flag: operational sizing sites (stop-loss protection, notional,
  P&L) pass `allow_scale_in=True` to preserve their pre-existing behavior of scaling
  past 1.0 for a scale-in, while `_log_reconciliation_trade` (which feeds the persisted
  `trades.quantity` audit column) keeps the strict default that nulls it, matching
  `_closed_base_quantity`'s own no-fabrication policy. Every consolidated site also gained
  a guard that did not exist before: a non-finite or negative `current_size` now falls
  back to the unscaled quantity instead of silently propagating a NaN or negative value
  into a stop-loss order, a notional estimate, or a P&L calculation.

### Added
- **Closed-candle gating for live signal decisions** (#1106; parity plan decision D1,
  `docs/refactor/backtest_live_parity_plan.md` §2 divergence #1). Live rewrites the
  kline-buffer tail on every WebSocket tick and the trading loop decided on `df.iloc[-1]`
  — a partially formed candle — while backtest is inherently closed-bar. The forming-bar
  flip-rate study (`docs/research/experiments/2026-07-06_forming-bar-fliprate.md`) measured
  **43.2% of decisions at minute 5 disagreeing** with the closed-bar decision, driven
  entirely by the floating reference price (`predicted_return`'s denominator; the ML
  feature window was already closed-bars-only in both engines).

  Behind the `closed_candle_gating` feature flag (**default OFF**, so the merge is inert),
  the loop evaluates the strategy signal exactly once per newly closed bar, at that bar's
  index, freezing the reference price to that bar's final close. `KlineBuffer` now tracks
  `last_closed_bar_time` from the Binance kline `x: true` flag, and `Signal.metadata` is
  stamped with the decision bar's identity in **both** flag states so a staging/prod A/B can
  attribute every decision.

  **Protective paths stay tick-driven and ungated in both modes** — stop-loss, trailing
  stops, exit checks, partial operations, PnL/MFE-MAE updates, reconciliation, drawdown
  guard and account monitoring all continue to run on the forming bar every tick. Gating
  never delays protection. Only the two entry call sites consume the gated index.

  Hardening from the review round: the closed-bar frontier is captured in the
  **same lock acquisition** as the frame it describes (`KlineBuffer.snapshot`), closing a
  race where a bar closing during indicator/ML prep let the gate decide on a floating
  close while reporting `decision_bar_closed=True`; a closed bar's OHLCV can no longer be
  rewritten by a late duplicate WebSocket event; incomparable timestamps (mixed
  tz-awareness after a degraded REST fallback) fail closed with a latched warning instead
  of escaping into `consecutive_errors`; the decision bar resolves against the dataset the
  strategy runtime actually indexes rather than the loop's post-`dropna` frame; the bar is
  consumed only **after** entry execution has had its attempt, so a failed entry retries on
  the next tick instead of losing a full timeframe; a strategy hot-swap clears the cached
  decision and the evaluated-bar high-water mark; and the decision-bar keys are persisted
  through `extract_ml_predictions_from_signal` so the staging A/B has a data source.

  A stalled gate is now **observable**: its only symptom is the absence of a decision,
  which is indistinguishable from a quiet market (the #1094/#1095 failure shape), so
  `LatchedConditionMonitor` gained a `CLOSED_CANDLE_GATE_STALLED` condition asserting the
  gate is still evaluating.

  Decision parity is now pinned by `tests/unit/engines/live/test_closed_candle_parity.py`:
  the same data through the backtest runtime and through the gated live loop produces the
  same decision, on the same bar, at the same reference price — with a control test proving
  the ungated path still diverges.

### Fixed
- **Periodic reconciler stop-loss coherence** (#739, #714, #1194, #1217, #1214, #1201).
  The per-position stop verify/re-place step now runs under the per-base-asset lock the
  close/entry paths use and re-checks the tracker once it holds it, so it can neither
  race an active close (orphan/double stop) nor re-arm a stop for a position removed
  earlier in the same cycle (a naked BUY stop for a short). Every reconciler path that
  removes a position (entry ghost, spot/margin external close) now cancels and forgets
  its resting stop. Reconciler-issued cancels mark the order self-cancelled first, so a
  deliberate cancel no longer pages a false `STOP_LOSS_CANCELLED`. The orphan-order sweep
  no longer cancels the stop-loss of a position the DB still shows OPEN but the tracker
  doesn't hold: it leaves the stop in place, escalates CRITICAL (close-only) and names
  the condition. An adopted stop resting looser than intended (which no later pass can
  correct, since the drift check shares the adopt tolerance) now pages an operator
  instead of logging a misleading "next pass will fix it" line. The drift-correction
  re-placement passes `just_cancelled=True`.
- **Startup reconciler stop-loss robustness** (#1193, #1201, #1219, #1005, #1194).
  `PositionReconciler` now receives the engine's `OrderTracker` (wired in `recovery.py`,
  and via `PeriodicReconciler`'s delegate): every stop it places or adopts is registered
  for fill/cancel routing, and its deliberate cancels (partial-exit resize, price-drift
  correction, phantom removal) are marked self-cancelled. An unconfirmed cancel in the
  resize path now keeps the old stop instead of placing a second one. Post-cancel
  re-placements pass `just_cancelled=True`. A resting stop with a NaN/inf/non-positive
  `stop_price` is now refused by the placement guard (unverifiable, retryable) instead of
  adopted, and the shared capture (`adopted_stop_price`, also used by
  `LiveStopLossManager`) ignores and logs such a price, so it can no longer poison
  `last_placed_stop_price`. Reconcilers untrack a dead stop id they replace, an
  unconfirmed phantom-stop cancel and a failed post-resize re-placement now page, and the
  failed-DB-close page names its context (external close vs margin phantom). The entry-fill
  quantity correction keeps a scaled-in position's >1 current/original fraction, and the
  startup failed-DB-close twins now page (`RECONCILE_DB_CLOSE_FAILED`) like the periodic path.
- **A -1003 exchange-wide rate-limit ban hitting the stop-placement guard's own
  open-orders lookup — rather than the placement call itself — never reached the
  `on_rate_limit_ban` close-only escalation** (#738 review follow-up). The prior fix
  only detected the ban when `place_stop_loss_order` itself raised -1003, but a real
  IP-wide ban fails EVERY REST call identically, so `guard_stop_placement`'s
  `get_open_orders_checked` lookup usually hits it first — REFUSE(unconfirmed=True)
  with no placement attempt ever made, and the callback never fired.
  `BinanceProvider.get_open_orders_checked` now re-raises (instead of swallowing to
  `None`) when the lookup itself fails with a rate-limit ban code; a new
  `StopPlacementRefuseReason.RATE_LIMIT_BAN` classifies that REFUSE, and
  `_resolve_stop_placement_attempt` invokes `on_rate_limit_ban` and aborts the retry
  budget from that path too, not just the placement-exception path. Also: adding
  -1003/-1015 to `DEFINITIVE_REJECT_CODES` made a rate-limited emergency close raise
  `ValueError` instead of returning `None`, which fell through the two
  `entry_coordinator.py` emergency-close call sites' weaker generic `except Exception`
  handler (log-only) instead of the `None`-return branch's `_enter_close_only_mode`
  escalation — both sites now catch `ValueError` explicitly and escalate the same way.
- **Startup-recovery stop-loss placement emergency-closed a recovered position on a
  transient, unconfirmed exchange lookup, not just a genuine conflict** (#1160).
  `StopPlacementDecision.reason` was free text only, so `_reconcile_filled_entry`'s
  `sl_placed` check could not tell an `UNCONFIRMED` `guard_stop_placement` refusal (the
  open-orders lookup returned `None`, raised, or hit the `exclude_order_id`
  eventual-consistency lag — a network blip that might clear on the very next attempt)
  from a confirmed `AMBIGUOUS`/`WRONG_SIDE`/`PRICE_MISMATCH` conflict — both collapsed
  into the same `sl_placed = False` and triggered an emergency market-sell of the
  recovered position. Added a machine-readable `StopPlacementRefuseReason` enum and a new
  `reason_code` field on `StopPlacementDecision` (additive — `reason` and `unconfirmed`
  keep their exact prior meaning), and wired the startup-recovery call site's existing
  `on_refuse` hook to capture the decision: an `UNCONFIRMED` refusal now logs and leaves
  the position tracked for the next periodic reconciler pass instead of emergency-closing;
  `AMBIGUOUS`/`WRONG_SIDE`/`PRICE_MISMATCH` still emergency-close exactly as before.
- **Order quantity sent to Binance as a raw float serialized as scientific notation
  for values below 1e-4** (#745). python-binance urlencodes order params, and Python's
  default float-to-str conversion renders small floats in scientific notation
  (`str(0.00009) == "9e-05"`), which Binance rejects with -1100 ("illegal characters").
  Any exchange-bound quantity in `[1e-5, 1e-4)` — realistic on BTCUSDT (stepSize `1e-5`)
  at small account sizes, or as a post-partial-exit remainder — independently broke
  entries, stop-loss placement, and closes in `place_order`/`place_stop_loss_order`
  (`src/data_providers/binance_provider.py`), since `stopPrice`/`price` were already
  `str()`-ed but `quantity` was not. Added `format_quantity()` to
  `src/trading/precision.py`, which formats using the decimal count implied by the
  symbol's step size (never a fixed guess, avoiding the LESSONS.md §1.1 float-artifact
  bug class), and applied it at both order-placement call sites.
- **A close order confirmed EXPIRED with zero fill reported `success=True`, popping the
  position from tracking with a simulated PnL while the exchange still held the real
  inventory** (#744; found by a June 2026 code audit). `LiveExecutionEngine.execute_exit`
  fetches the close order's status after placement, but only branched on the FILLED/
  PARTIALLY_FILLED case — any other *confirmed* terminal status (e.g. `EXPIRED` from book
  exhaustion) fell through the same path as "pending" and returned success with the
  pre-computed simulated price. Since the resting stop-loss is already cancelled before a
  live close is submitted (#710's cancel-then-close sequence), this left the position
  genuinely naked and untracked until a reconciler sweep eventually noticed the divergence.
  A confirmed non-fill status (order details fetched, status present and not a fill) now
  returns `success=False` with the exchange-reported filled quantity, so the caller
  (`LiveExitCoordinator.execute_exit_locked`) keeps the position tracked and its existing
  `_reprotect_position` backstop re-places the stop-loss instead. `ExitExecutionResult`
  gains a `filled_quantity` field so a caller can tell a zero-fill expiry apart from a
  partial-fill-then-expire. The FILLED/PARTIALLY_FILLED paths, and the ambiguous case where
  the order-detail fetch itself fails (ineligible for a confirmed non-fill verdict — see
  CODE.md "Exchange `None` Returns"), are unchanged.
- **`DEFAULT_ACCOUNT_SNAPSHOT_INTERVAL` was dead code, shadowed by `runner.py`'s hardcoded
  `--snapshot-interval` default** (#1184). The constant claimed 1800s (30 min), but every real
  entry point (`atb live`, `atb live-health`, prod's Railway `startCommand`) goes through
  `runner.py`, which hardcodes `default=3600` and never imports the constant — so every actual
  deployment snapshots hourly, not every 30 minutes. This previously caused a real docs
  regression (PR #1180, closed unmerged) that "corrected" ops docs from the true "hourly" to
  the false "30-minute" value, trusting the unreachable constant over the deployed behavior.
  No behavior change: the constant now reads 3600, matching what has always actually run.
- **Trailing-stop ratchets never moved the exchange-side stop-loss order** (#1167; found
  root-causing #1165's abort storm). `LiveExitHandler.update_trailing_stops` updated
  `position.stop_loss` in memory and the DB as the trail ratcheted, but the resting exchange
  order stayed at its original (lower) price forever — a real protection gap, since the
  position was never actually protected at the price the engine (and the DB) believed. It was
  also the direct trigger of #1165: `_check_stop_loss` evaluates the *engine-side*
  `position.stop_loss` against the candle low every loop iteration, so the engine's own exit
  condition kept re-firing every ~66s against a stop the exchange would never hit at that
  price. `LiveStopLossManager` gains a `move()` method that cancels the resting order and
  places a new one at the ratcheted price through the same guarded placement path as
  `reprotect()` (#1112's fail-closed resting-stop check, with `exclude_order_id` so the
  just-cancelled order is never re-adopted); `update_trailing_stops` calls it only when the
  tracked stop price itself changed AND the move clears a `MIN_TRAILING_STOP_MOVE_FRACTION`
  (0.05%) floor, not on activation/breakeven-flag-only updates or sub-tick noise. `move()`'s
  cancel-guard-place round-trip serialises on the same per-base-asset lock
  (`state._base_asset_locks`) as `execute_entry`/`execute_exit` and the periodic reconciler's
  own SL re-placement — without it, a ratchet mid cancel-guard-place could race a
  reconciliation cycle and both observe the naked post-cancel window, stacking two resting
  stops on one held quantity (the #1104/#1108 class); the reconciler's own re-placement paths
  now take the same lock. Cancel-succeeded/re-place-failed also writes a persisted CRITICAL
  audit row (`write_unprotected_audit`, shared with the reconciler's `_audit_unprotected`),
  not just a log line + alert. The reconciler's stop-loss audit still checks order status/fill
  only, not price — tracked separately in #1172 as defense-in-depth for `move()`'s own
  conservative failure path (a failed cancel leaves the old order resting rather than risk
  stacking a duplicate).
- **Two integrity gaps in #1167's own base-asset-lock fix** (#1179, round 4 of the same PR).
  (1) `move()` captured `stop_loss_order_id` *before* acquiring the base-asset lock and reused
  that stale snapshot as `exclude_order_id` deep inside the locked cancel-guard-place sequence;
  since the periodic reconciler's Step-2 re-placement now serialises on the same lock, a
  reconciler cycle could swap the tracked order id while `move()` waited for the lock, and
  `move()` would then exclude the wrong (already-dead) id — letting a lagging exchange
  open-orders view make it ADOPT an order it (or the reconciler) had just cancelled. Fixed by
  re-reading `stop_loss_order_id` fresh *inside* the lock for both the cancel and the exclusion
  filter; the reconciler's own null/set of that field is now inside its matching lock scope too
  (it previously nulled before acquiring the lock and set the new id after releasing it — an
  unsynchronised write racing `move()`'s in-lock read). (2) The trailing-stop min-move floor
  compared each ratchet against the *tracked* `position.stop_loss`, which advances every cycle
  regardless of whether the floor passes — so a monotonic run of sub-threshold ratchets never
  accumulated past the floor, letting `stop_loss` drift arbitrarily far from the exchange's real
  resting price with no real `move()` ever firing. A new `LivePosition.last_placed_stop_price`
  (updated on every successful placement/reprotect/move, including the achieved price on an
  ADOPT) is now the floor's baseline instead, so sub-threshold increments correctly accumulate
  and eventually cross it. Both fixes are covered by real-thread concurrency tests (a reconciler
  stand-in swapping the order id while `move()` waits on the lock) and a monotonic sub-threshold
  drift simulation, each with a discrimination check confirming the specific failure mode
  reproduces when the fix is reverted. Also: `move()`'s guard-REFUSE-after-cancel path now
  writes the same persisted CRITICAL audit row as its cancel-succeeded/re-place-failed sibling;
  the reconciler's unlocked-fallback path (no `lock_registry` wired) now logs a one-time WARNING
  instead of degrading silently.
- **Reconciler stop-loss audit checked order status only, never price** (#1172, follow-up to
  #1167). `PositionReconciler._verify_stop_loss` (startup) and `PeriodicReconciler._reconcile_cycle`
  (runtime, every ~120s) confirmed a resting stop-loss order existed and read its fill/cancel
  status, but never compared its actual `stop_price` against the tracked `position.stop_loss`.
  A trailing-stop ratchet advances the tracked stop before cancelling and re-placing the
  exchange order; if that cancel fails or is unconfirmed, the old order is deliberately left
  resting (to avoid stacking a duplicate) while the tracked price has already moved — and
  nothing caught the resulting divergence. Both verification paths now compare the resting
  order's price against the tracked stop within the existing `_ADOPT_PRICE_TOLERANCE_FRACTION`
  (2%) tolerance, escalate CRITICAL (audit row + alert) on divergence, and attempt the same
  cancel-then-guarded-replace correction used elsewhere (`place_or_adopt_stop_loss`) — skipping
  the re-place if the cancel itself cannot be confirmed, so a duplicate is never stacked.
- **`exit_reason` was free text with substring-matched control flow** (#1115). The backtest
  engine chose an exit's order type with `if "Stop loss" in exit_reason:`, so the `stop_loss`
  and `stop_loss_filled_offline` spellings silently skipped it and exited as market orders with
  no stop-gap pricing; the live engine used a *different*, case-insensitive matcher, so the two
  engines disagreed about what counted as a stop exit. A closed `ExitReason` StrEnum
  (`src/trading/exit_reason.py`) now backs every exit decision in both engines, and every
  substring match is an enum comparison. `trades.exit_category` (migration
  `0014_add_exit_category`) persists it; `exit_reason` keeps its exact historical values,
  which the `account_balances` ledger key and a pre-registered experiment metric depend on.
  Crucially the taxonomy distinguishes `stop_loss` (a protective stop took the planned loss)
  from `trailing_stop` (a trailing stop banked a gain) — classified from the position's
  trailing/breakeven flags, not from the prose. Prod through 2026-08-20 re-reads as trailing
  stops 11/11 positive (+$6.18) and protective stops 0/2 (−$1.99), a split the old vocabulary
  hid. Historical rows are not rewritten: `v_trades_exit_category` resolves a category at read
  time and flags inferred rows, and `agents/research/1115-exit-taxonomy.md` records the per-row
  prod mapping. The dashboard's "failed orders" tile, which filtered on an `exit_reason` value
  no producer ever wrote, now counts `emergency_close`.
- **Stop-loss re-placement loop that left a live ETHUSDT position repeatedly unprotected**
  (#1104, #1109; incident #1094). On 2026-08-19 thirteen stop-loss orders were placed and
  killed ~66s apart while the position stayed open. The cadence was the **trading loop**
  (`DEFAULT_CHECK_INTERVAL`, 60s), not the reconciler (120s): the 15:00 hourly candle's low
  dipped through the trailing stop, so the strategy re-emitted exit reason `"Stop loss"` on
  every iteration until the candle rolled at 16:00. The user-stream degradation was not the
  cause — `USER_WS_RECOVERED` fired four seconds after the first alert and twelve of the
  thirteen events happened with the stream healthy. Three defects compounded:
  1. `LiveStopLossManager.cancel` gave `OrderTracker` no way to tell our own pre-close cancel
     from an unexpected one. Binance emits the terminal `executionReport` on the open user
     socket before the DELETE response returns, so the tracker escalated our cancel as an
     unexpected termination — a false UNPROTECTED page — and that handler nulls
     `position.stop_loss_order_id`, which made the reconciler stack a **duplicate** stop on
     one still resting and orphan it. Fixed with `OrderTracker.mark_self_cancelled`, which
     suppresses only the escalation; the order stays **tracked** across the cancel, because a
     stop is cancelled at the exact moment price is touching it and a genuine fill in that
     window must still be processed.
  2. The orphaned stop locked the position's base inventory, so the free-base cap in
     `LiveExecutionEngine._close_live_order` silently shrank every close to the leftover dust
     (0.00009419 of 0.0087 ETH — 1.1%). Since the caller books a **full** close on success,
     a filled partial would have abandoned the remainder untracked and unprotected; it only
     failed safe because $0.196 is under Binance's `MIN_NOTIONAL`. The cap now compares the
     **submitted** quantity (after both the holdings cap and the lot floor) against the
     intended one, aborts below `HOLDINGS_CAP_MIN_RATIO`, records `CLOSE_INVENTORY_LOCKED`
     in `system_events`, pages the operator, and latches close-only after
     `CLOSE_ABORT_CLOSE_ONLY_STREAK` consecutive aborts on a symbol so it cannot become an
     alert storm of its own shape.
  3. Under that same condition `BinanceProvider.place_stop_loss_order` would place a stop
     covering only the dust and return an id, which is then recorded and audited as full
     protection — the reconciler's SL check reads order *status*, never *quantity*. It now
     refuses and returns `None`, so the honest UNPROTECTED escalation fires instead (#1109).

  Full investigation with the prod evidence:
  `agents/research/1104-sl-replacement-loop-investigation.md`.
- **Backtests no longer silently truncate at the drawdown cap with no marker** (#1102). PR
  #1073 made `RiskParameters()` default-hydrate `max_drawdown` from the ratified
  `src/config/risk-limits.json` (0.20); the backtest engine has always early-stopped a run once
  drawdown crosses that threshold, so any arm whose true drawdown exceeds the cap — e.g.
  HyperGrowth's honest 365d backtest at ~21.8% MaxDD — reported partial results with no error
  and no way to tell from the output that the run was cut short. `Backtester` gained a
  `drawdown_cap_mode` parameter (`"enforce"`, the default and safe choice for any
  live-representative/promotion run — halts at the cap exactly as before) and `"measure"`
  (research/characterisation only — runs the full window and reports whether/when the cap
  *would* have been breached instead of stopping there). Results now always carry an explicit
  `early_stopped: bool` marker (not just the possibly-absent `early_stop_reason` string), plus
  `drawdown_cap_mode`, `drawdown_cap_threshold`, `drawdown_cap_breached`,
  `drawdown_cap_breach_date`, and `drawdown_cap_breach_candle_index`. `atb backtest` gained
  `--drawdown-cap-mode` and now prints a loud truncation warning instead of staying silent;
  `ExperimentConfig`/`ExperimentResult` (`src/experiments/`) plumb the same fields through so a
  preregistered research run can opt into `measure` explicitly, and the suite reporter flags
  both a truncated variant and a truncation *mismatch* against its baseline — the exact
  confusion that caused the #1081 Step-2 re-run to report unexplained mismatches before being
  root-caused. Default behavior for every existing caller is unchanged. See
  `agents/research/1102-backtest-truncation.md` for the full analysis, including other
  silent-cap paths found but not fixed (`#1089`).
- **Latched conditions now re-announce themselves until a human clears them, and the entry
  state is asserted positively** (#1095, #1096; incident #1094). On 2026-08-20 production
  latched close-only after a stop-loss re-placement failure, paged Slack correctly at minute
  zero — and then sat halted for four days. Nothing re-raised the alert, nothing tracked
  whether the "manual review" it demanded ever happened, and the daily standup reported
  NOMINAL every one of those days because its "engine alive" check greps `Decision:` log
  lines, which keep flowing at normal cadence: signal generation runs *before* the close-only
  gate in `entry_coordinator.check_entry_conditions`. A new `LatchedConditionMonitor`
  (`src/engines/live/monitoring/latched_condition_monitor.py`) runs once per trading-loop
  iteration and writes **one `system_events` state row per pass** (at most hourly):
  `ENTRIES_ENABLED` when nothing is blocking, or `CLOSE_ONLY_LATCHED` /
  `SYSTEM_HALT_LATCHED` / `ENTRY_PAUSE_LATCHED` when something is, with a `*_LATCH_CLEARED`
  row on resolution. Because the healthy case writes a row too, the *absence* of rows
  unambiguously means the loop thread is dead — so a single query separates "trading",
  "blocked" and "loop dead" with no external cross-check. This is also the detection fix:
  the close-only latch is an in-process bool never written to `system_control_flags`, so
  before this there was **no** durable signal a monitor could query. On top of the rows, a
  bounded operator page fires at 1h, 4h and 12h after the latch, then once per 24h — at most
  three re-pages in the first day and one a day thereafter, so a month-long latch produces
  ~31 pages rather than ~720; pages past day one are prefixed `STILL BLOCKED — DAY N` so
  day four does not read identically to day zero. "Are entries blocked?" is read from
  `EntryPauseGate.entry_blocks()`, the same authority the entry and scale-in paths gate on
  (lifted out of the former private `_active_cause`), so the monitor cannot report a state
  the enforcement path disagrees with — including the fail-closed case where the `system_halt`
  flag has never been successfully read, which blocks entries while still reading
  `active=False`. The gate reports *every* active lever, not just the one that wins the skip
  log: escalating from `FEATURE_ENTRY_PAUSE` to the manual kill switch used to write a
  strictly newer `ENTRY_PAUSE_LATCH_CLEARED` row reading "new entries are enabled again"
  while the halt was in force. Elapsed time for the manual halt comes from the flag row's durable
  `updated_at` (mirrored into `SystemHaltState.since`), so a restart cannot re-announce a
  four-day halt as "45m" — close-only is in-process by nature and `FEATURE_ENTRY_PAUSE` has
  no DB row, so for those two elapsed remains process-relative and the accumulated
  `*_LATCHED` rows are the durable source. The first observation of any latch writes its row immediately
  rather than an hour later, so an engine in a restart loop cannot stay blocked while
  emitting nothing. `_enter_close_only_mode()` takes an optional `reason`, threaded through
  from every trip site (reconciliation CRITICAL findings — deduped and capped via
  `_format_findings` — the drawdown hard cap, the account circuit breaker, prolonged DB
  outage, unconfirmed emergency closes, ambiguous order submissions), so the message still
  explains itself days later when the log line that carried the detail has rotated out of the
  platform's retention. Alert delivery runs on a short-lived daemon thread, each condition is
  evaluated in its own `try`, and the whole check is fault-isolated — re-announcement can
  neither stall the trading loop nor take it down.

- **Append-only state files no longer conflict on every concurrent append** (#1079;
  near-loss case #1090). `.claude/state/log.md` is written by every agent and the PM,
  so two branches that each record something collided at EOF on nearly every PR —
  ~8 hand-resolutions in one 2026-08-13 session, ~7 more on 2026-08-24, each one
  mechanically identical and each one a chance to silently drop an entry from a record
  whose entire purpose is that entries are never dropped. `.gitattributes` now maps
  `.claude/state/log.md` and `.claude/skills/weekly-retro/AGENDA.md` to a custom
  `append-only` merge driver (`tools/merge_append_only.py`). It splits each side into
  entries (H2 heading / top-level bullet), runs git's own three-way merge over them, and
  re-merges each conflict region at entry granularity: concurrent appends are all kept and
  ordered by their timestamps, deliberate deletions are honoured (the retro's `AGENDA.md`
  clear stands, while an item appended during the retro survives it), and **edits still
  conflict** — entries are identified by their first line, so the same entry with two
  bodies is an edit, not two appends (a first-line edit, which would otherwise read as a
  delete plus an add, is caught by pairing the vanished and arrived entries on body
  similarity). Deliberately not git's built-in `union` driver, which cannot tell those apart.
  Entry boundaries are guessed from prose, which cannot be done reliably — a quoted header
  can satisfy every shape rule — so correctness rests on two properties instead: one side's
  contribution is never reordered or split internally, and the finished result is verified
  against the inputs (each side's added lines must survive verbatim and unbroken) before it
  is accepted, falling back to an ordinary conflict otherwise. Measured over 800 randomised
  merges: zero corruptions; on realistic bodies 393/400 still merge cleanly. The fuzz harness
  that found the last defect ships as `tools/fuzz_append_only_merge.py`, since code review
  demonstrably was not a reliable filter for this design. Registration is guarded: git does not write conflict markers when a
  driver exits non-zero, so a command that cannot run would leave the file as ours' content
  with no markers, reading as a clean merge; the registered command tests for the script and
  interpreter and otherwise falls through to `git merge-file`, and the script writes markers
  before exiting on an internal crash. `docs/changelog.md` is excluded on purpose: entries are prepended
  into shared `###` sections and `[Unreleased]` is rewritten at release time, so two branches
  really do edit the same region. Registration is the invisible half — `merge.<name>.driver`
  is a local config key, and without it git ignores `.gitattributes` **without saying so**
  (#1077's class), so `tools/install_merge_drivers.py` runs from `make install` alongside the
  hook and shim installers, and `make merge-drivers-check` reports an unregistered or stale
  driver as drift.
- **The `pre-push` hook can now fail** (#1077). It was inert: pytest's output was
  piped into `tail`, so `EXIT_CODE=$?` captured `tail`'s status and the gate exited
  0 no matter what the tests did, and `.venv/bin/python` was resolved relative to
  the cwd, so a push from a linked worktree (which has no `.venv`) fell through to
  a bare `python` that does not exist on macOS. Every push printed
  `python: command not found` followed by `All fast tests passed. Pushing...`. The
  hook now runs pytest unpiped, resolves the repo root via
  `git rev-parse --show-toplevel` and the primary checkout via
  `--git-common-dir`, requires an interpreter that can actually import pytest, and
  **aborts the push when it cannot verify** (documented skip: `git push
  --no-verify`). It also drops `-p no:randomly`, which conflicted with the
  `--randomly-seed` in `pytest.ini`'s `addopts` and would have aborted the hook
  with a usage error even after the other two fixes. Hook sources moved into a
  tracked `.githooks/` with an installer (`make hooks`, wired into `make install`)
  so they are reviewable rather than drifting per machine. Hooks are **copied**, and sourced
  from the primary checkout, because `$GIT_COMMON_DIR/hooks` is shared while `make install`
  runs inside ephemeral agent worktrees — a symlink into one dangles when it is pruned, and
  git skips a dangling hook silently with exit 0. The hook also runs `-n 4` (48s
  instead of 76s serial; `-n auto` measured no better than serial, since per-worker import
  overhead eats the gain — a hook slow enough to bypass is the inert hook again) and classifies
  pytest's exit codes, so a usage/collection error is not reported as a test failure.
  Drift detection compares the **executable bit** as well as content: git ignores a
  non-executable hook and the push succeeds, so a content-only check would have printed
  `ok` over the very always-pass the tool exists to prevent.
  `tests/unit/test_pre_push_hook.py` proves the hook fails on a broken test, from a
  subdirectory, and from a worktree; that an installed hook still blocks a bad push after
  the worktree it was installed from is pruned; and that a `chmod -x`'d hook is reported as
  drift and repaired.

- **Exchange order rejections are now durably diagnosable** (#1094). Prod latched
  close-only on 2026-08-20 after five consecutive stop-loss placement failures and
  the reason was unrecoverable: `BinanceProvider.place_stop_loss_order` caught every
  exception, wrote one `logger.error(...)` and returned `None`, so the Binance error
  code reached neither `system_events` nor `reconciliation_audit_events` — the
  reconciler recorded only the generic "exchange returned no order id", and Railway
  stdout aged out hours later. A safety-critical failure was therefore permanently
  undiagnosable. Order helpers now record an `ExchangeOrderError` (exchange error
  code, message, error type, and the rejected order parameters — symbol, side,
  quantity, stopPrice, price, timeInForce, plus the tick/step filters and free base
  balance that shaped them) on every failure path of `place_stop_loss_order`,
  `place_order`, `cancel_order` and `cancel_all_orders`. The live engine wires a
  sink so each lands as a `system_events` row (`STOP_LOSS_PLACEMENT_FAILED` at
  CRITICAL, `ORDER_PLACEMENT_FAILED` at error) with the full payload in `details`,
  and the reconciler's unprotected-position audit row now names the exchange code
  instead of "no order id" — but only when the record provably belongs to that
  position's stop-loss attempt in the cycle in flight (matched on symbol AND
  operation AND an age below the reconcile interval), because ``last_order_error``
  is a single slot on the shared exchange instance and a confidently wrong pointer
  in an incident artifact is worse than the honest generic string. Codes with a documented root cause (51077 LOT_SIZE
  stepSize precision, -1111 PRICE_FILTER tickSize precision, -2010 insufficient
  balance) are annotated in the event so the next reader does not re-derive them.
  Observability only: every helper returns exactly what it returned before —
  `None`/`False` on failure, `ValueError` on a definitive reject — so the close-only
  latch behaviour is unchanged, and both the recording and the sink are fault-isolated
  (a failed durable write logs at WARNING and never reaches the trading path).
  Credentials, signatures and request headers are never recorded.
- **The primary checkout is now write-protected against agent mutation** (#1082;
  filesystem sibling of #1070). An agent shell's cwd is silently reset to the
  primary checkout mid-task, after which every *relative* path resolves there
  instead of in the agent's worktree — a read returns stale content (recorded:
  247 lines of a 578-line file, no error) and a `sed -i` writes into the tree
  that must stay pinned to `main`. The #1070 import guard cannot cover this: a
  `sed -i` imports nothing. `tools/primary_checkout_guard.py` runs as a
  `PreToolUse` hook (registered in `.claude/settings.json`) and refuses, with a
  banner naming both paths and the remedy, any `Edit`/`Write` or write-shaped
  `Bash` command targeting the primary checkout's working tree, plus a relative
  read issued from the primary checkout. Both are gated on whether the session
  has actually worked inside a worktree, so an ordinary single clone (every
  contributor, Claude Code Web) and the PM daemon writing `.claude/state/log.md`
  in the primary are never guarded. `<primary>/.git/**`, `<primary>/.claude/worktrees/**` and git-ignored
  paths (shared `.venv`, `logs/`) stay writable. A hook — not `chmod`/ACLs —
  because agents run as the human's uid, so only "am I inside a Claude Code
  session?" separates the two; the human's editor and terminal are unaffected.
  Deliberate override: `ATB_ALLOW_PRIMARY_WRITE=1` at launch, or
  `touch ~/.claude/atb-allow-primary-write`. Fails open by design.
- **Worktree commands no longer silently execute another checkout's code** (#1070,
  P0; supersedes #1024). `pip install -e .` writes a `sys.meta_path` finder whose
  `MAPPING` hardcodes the absolute path of the checkout `make install` was run
  from. Because `sys.meta_path` is consulted *after* `PathFinder`, that stale
  mapping only loses when a `sys.path` entry already contains `src`/`cli` — true
  for `python -c` and `python <repo-root>/x.py`, and **false** for the `atb`
  console script (`sys.path[0]` is `.venv/bin`) and for `python experiments/x.py`
  (`sys.path[0]` is `experiments/`). Every worktree shares one venv, so those two
  shapes silently ran the primary checkout's branch. Observed impact: the same
  365d HyperGrowth backtest returned `+114.69%` and `-28.29%` on consecutive runs
  from the same directory, with no warning. Two layers now close this:
  `tools/atb_worktree_shim.py`, installed into site-packages by `make install`
  (also `make shim`) and executed from a `.pth` on every interpreter start, binds
  top-level `src`/`cli` to the checkout enclosing the **cwd**; and `src/__init__.py`
  calls `src._source_root.verify_source_root()`, which raises
  `SourceRootMismatchError` with a copy-pasteable remedy whenever the imported
  source root differs from the invoking checkout. The guard sits in the package
  `__init__` rather than in each entry point so that `atb`, `pytest`,
  `python experiments/*.py` and ad-hoc scripts are all covered without opting in.
  The guard module sits at the top level of `src` rather than under `src.utils` so
  that importing it executes no other repo module — at that moment the checkout's
  identity is precisely what is in doubt. Root detection stops at the first
  directory holding a `.git` entry, so a momentarily-invalid worktree cannot let
  the walk-up climb into the primary checkout that encloses it. It is a deliberate no-op for non-editable site-packages installs (production
  containers) and when the cwd is outside any checkout. Escape hatches:
  `ATB_DISABLE_WORKTREE_SHIM=1` (skip the shim), `ATB_ALLOW_SOURCE_ROOT_MISMATCH=1`
  (downgrade the guard to a stderr warning). **The shim lives in site-packages,
  which is not version-controlled — re-run `make shim` after any venv rebuild;
  `python tools/install_worktree_shim.py --check` verifies it.** A failed shim
  install (read-only site-packages, system python) warns and continues rather than
  breaking `make install`; only `--check` reports it through the exit code.
  Diagnose with `python -P -c "import src; print(src.__file__)"` — the `-P` matters,
  since plain `-c` puts the cwd on `sys.path` and prints a false all-clear.

### Changed
- **Deduped `LiveStopLossManager`'s guard+ADOPT+REFUSE+retry logic and closed an
  audit gap** (#1185). `place_protection()`, `reprotect()`, and `move()` each
  inlined their own copy of the sequence: consult `guard_stop_placement()`,
  branch on REFUSE/ADOPT/PROCEED, and on PROCEED run a 3-attempt
  exponential-backoff retry against `exchange.place_stop_loss_order`. The
  canonical `place_or_adopt_stop_loss()` (`src/engines/live/reconciliation.py`,
  used by the periodic reconciler) grew opt-in `max_attempts`/`retry_delay`
  parameters (default: a single attempt, matching every existing call site
  exactly) plus an `on_adopt` hook so `move()` can still capture the actual
  adopted stop price without re-running the guard itself; all three
  `LiveStopLossManager` methods now delegate to it instead of duplicating the
  sequence. `reprotect()` and `place_protection()` now also call
  `write_unprotected_audit()` on total placement failure, matching `move()`'s
  existing cancel-succeeded/re-place-failed escalation — closing the same
  observability gap for the entry and post-close-failure paths. Since a
  fail-closed REFUSE and an exhausted-retries failure leave an identical real
  state once delegated (the cancel, where one happened, already succeeded),
  both now escalate identically, so a REFUSE that previously only alerted
  gets a persisted audit row too.
- **Closed a duplicate-stop gap in `place_or_adopt_stop_loss()`'s retry loop**
  (#1186, review follow-up to #1185). `guard_stop_placement()` was only
  consulted once, before the retry loop started: if an attempt raised on
  something like a network timeout the exchange nonetheless accepted (the
  same ambiguous-submission case the entry path already handles explicitly),
  the next attempt placed a SECOND protective stop on the same held
  quantity, orphaning the first as an untracked resting stop — the exact
  #1104/#1108 duplicate-stop class the guard exists to prevent. The retry
  loop (extracted into `_place_with_retry()`) now re-consults the guard at
  the top of every attempt after the first, adopting a just-landed order
  instead of stacking a duplicate. `on_adopt` is now fault-isolated
  (`try/except` + `logger.error`, matching `write_unprotected_audit()`), and
  a new `on_refuse` callback threads the guard's specific refuse reason back
  to `LiveStopLossManager`'s callers so `reprotect()`/`move()`/
  `place_protection()` alerts and `write_unprotected_audit()`'s
  `exchange_reason` carry the real cause instead of a generic message.
  `DEFAULT_STOP_LOSS_MAX_RETRIES`/`DEFAULT_STOP_LOSS_RETRY_DELAY`
  (previously-unused constants in `src/config/constants.py`) now back the
  three `LiveStopLossManager` call sites and `entry_coordinator.py`'s
  retry-exhaustion log message instead of duplicated literals.
- **Closed a second `place_or_adopt_stop_loss()` gap: the pre-loop guard check
  itself bypassed the whole retry budget** (#1186, review follow-up to the
  fix above). That fix re-consulted the guard on every retry attempt *after*
  the first, but `place_or_adopt_stop_loss()` still ran one guard check
  itself, before ever entering the retry loop, and treated every REFUSE from
  that check as terminal — including an unconfirmed one (the guard's own
  lookup failing, or the just-cancelled-order eventual-consistency lag).
  A single transient lookup failure on that first check returned `None` with
  **zero** placement attempts ever made, regardless of `max_attempts` — worse
  than the bug the prior fix closed, and more likely to fire, since that
  check runs immediately after a confirmed cancel in `move()`/`reprotect()`,
  exactly when the exchange's view is most likely still lagging. The pre-loop
  check is gone: `place_or_adopt_stop_loss()`'s `max_attempts > 1` path now
  delegates to `_place_with_retry()` unconditionally, which consults the
  guard on attempt 0 exactly like every later attempt via a new
  `_resolve_stop_placement_attempt()` helper (also flattening the loop back
  down from 5 nesting levels). The `max_attempts <= 1` path used by the
  periodic reconciler's seven call sites is untouched — still a single guard
  check, single placement attempt, exceptions still propagate. Also fixed:
  the "retry budget preserved" warning could log immediately before a
  contradictory "exhausted retry attempts" critical for the same attempt
  (now the exhaustion check runs first); the exhaustion message's "without
  ever confirming the guard check" was misleading when an earlier attempt HAD
  confirmed PROCEED and only a later one went unconfirmed (reworded to name
  the final attempt specifically); and a stale comment referencing a literal
  "3-attempt budget" now names `DEFAULT_STOP_LOSS_MAX_RETRIES` like its
  neighbors.
- **`src/config/risk-limits.json` now governs the running system** (#986, design
  §3.5 "Hydration"). The Board-ratified limits file was previously **inert**: its
  loader (`src/config/risk_limits.py`, shipped in #1034) had zero consumers in
  `src/`, so the values that actually drove the engines came from
  `src/config/constants.py`. The Board ratified a file that controlled nothing,
  and changing a limit required a code deploy. Now `RiskParameters` defaults the
  six ratified risk-limit fields (`base_risk_per_trade`, `max_risk_per_trade`,
  `max_position_size`, `max_daily_risk`, `max_drawdown`,
  `max_correlated_exposure`) to a sentinel hydrated from `get_risk_limits()` in
  `__post_init__`, so every bare `RiskParameters()` yields ratified values by
  construction. Explicit constructor arguments still win (strategy/caller intent,
  clamped downstream by the engines).
- **Fail-closed boot**: the live runner, the backtest CLI, and `ExperimentRunner`
  call `get_risk_limits()` before any provider/exchange construction. A missing,
  unreadable, or schema-invalid limits file now stops the engine before it can
  reach a venue, instead of silently falling back to a constant.
- **Risk flags on the live and backtest CLIs default to `None`** ("use the
  ratified value") instead of hardcoded literals. This retires the drifted
  backtest defaults, which ran at **half** live risk and 2.5x live drawdown
  tolerance: `--risk-per-trade` 0.01 -> 0.02, `--max-risk-per-trade` 0.02 -> 0.03,
  `--max-drawdown` 0.5 -> 0.20. Live values are unchanged (constants and the
  ratified JSON already agreed at 0.02 / 0.03 / 0.20).
- **BEHAVIOURAL CHANGE — a bare `Backtester` now caps positions at the ratified
  20%, not 10%** (#1073 follow-up). `Backtester.max_position_size` used to
  *report* `DEFAULT_MAX_POSITION_SIZE` (0.10) whenever `risk_parameters is None`,
  while the entry/exit handlers were built from
  `risk_manager.params.max_position_size` — which #1073 hydrated to 0.20. The
  reported cap and the enforced cap therefore disagreed, and the regression guard
  (`tests/unit/test_backtest_live_parity.py`) kept passing because it compared the
  reported value against the same 0.10 literal. Measured on
  `Backtester(strategy, data_provider, initial_balance=10_000)`:

  | | before #1073 | #1073 as merged | now |
  |---|---|---|---|
  | `.max_position_size` (reported) | 0.10 | 0.10 | **0.20** |
  | `risk_manager.params` (enforced) | 0.10 | **0.20** | **0.20** |
  | entry/exit handler | 0.10 | **0.20** | **0.20** |

  The property now reads `risk_manager.params.max_position_size`
  unconditionally, so reported == enforced by construction. **0.20 is the
  intended default**: parity with live is the whole point of the single-source
  design, and a backtest that silently sizes differently from the ratified live
  cap is the measurement error this change exists to remove. The parity test now
  asserts reported == enforced == the loader's value, so it cannot pass vacuously
  again.

  **Consequence for existing results (relevant to #1081) — the blast radius
  differs by call path, because only two seams consult a strategy's
  `max_fraction`.** `resolve_strategy_max_position_size` is applied at exactly
  two sites, `cli/commands/backtest.py` and `src/experiments/runner.py`;
  **`Backtester.__init__` never calls it**, and there is no other `max_fraction`
  consumer anywhere under `src/engines/backtest/`. So:
  - **Via `atb backtest` or `ExperimentRunner`** (the seam applies): only
    strategies that declare no `max_fraction` shift. Auditing
    `src/strategies/*.py`, that is **`ml_adaptive` and `ensemble_weighted`**
    alone — their default backtests move 0.10 -> 0.20.
  - **Via direct `Backtester(...)` construction** (research harnesses, ad-hoc
    scripts, and `cli/commands/migration.py`, which builds
    `RiskParameters(base_risk_per_trade=…, max_risk_per_trade=…)` with no
    `max_position_size`): **every strategy shifts**, `max_fraction` regardless.
    A bare `Backtester(AdaptiveTrend(), ...)` ran at 0.10 and now runs at 0.20 —
    never at its declared 0.95. Every stored `atb migration` baseline is on this
    path.

  A result is therefore only safe to compare across this boundary if it came
  through the CLI/harness seam **and** the strategy declares `max_fraction`.
  Direct-construction results are not comparable across the boundary for any
  strategy.

  **"Unaffected" here means reproducible, not comparable to live.**
  `src/strategies/ml_basic.py` and `ml_sentiment.py` declare
  `"max_fraction": DEFAULT_MAX_POSITION_SIZE`, pinning themselves to the
  now-retired 0.10 constant — so through the CLI seam they keep backtesting at
  0.10 against a ratified **live** cap of 0.20. Their numbers still reproduce;
  they are not live-representative. Whether that tighter sizing is deliberate or
  an accidental dependency on a constant slated for deletion in #986 step 7 is
  tracked for an explicit decision in #1089, not settled here.
- **Live behaviour: the enforced bounds are unchanged, but scale-in accounting
  and the short-entry cap move.** The drawdown guard's cap resolves to 0.20
  before and after (matching the deployed prod boot log `hard cap=20.0%`), and
  the effective live position bound stays 0.20 (`railway.json` pins
  `--max-position 0.20`). Two live-reachable paths do read
  `params.max_position_size`, so "no live sizing path is affected" was too
  strong:
  - *Scale-in accounting.* `PortfolioRiskManager.adjust_position_after_scale_in`
    clamps tracked exposure to `max(0.0, params.max_position_size - current)` and
    charges the difference to `daily_risk_used`. It is reached from
    `src/engines/live/execution/exit_handler.py` on every scale-in, and
    `hyper_growth` configures `scale_in_thresholds` with `max_scale_ins: 2`. With
    the field moving 0.10 -> 0.20, the *tracked* headroom doubles. Executed size is
    still clamped by the engine-level `--max-position 0.20`, so this is arguably a
    fix — the accounting ceiling and the execution ceiling now agree instead of the
    accounting one under-counting — but it is a live behavioural delta, not a no-op.
  - *Short entries.* `entry_coordinator` bounds a short by
    `min(short_fraction, state.max_position_size)` on the branch gated by
    `overrides.get("position_sizer")`, which `ComponentStrategy.get_risk_overrides()`
    always populates — so the gate is truthy for every component strategy. The
    effective short cap therefore moves 0.10 -> 0.20 the moment shorts are
    re-enabled on a strategy that does not set the field explicitly. This is
    dormant today only because of #1030's long-only **config flag**, not because of
    any code guarantee — and long-only's evidence base is itself under
    re-examination ([D-2026-08-13-06], #1081), so treat it as a near-term state.

### Added
- Parity tripwire tests (design §3.9.4): `RiskParameters()` must equal the
  ratified loader values field-by-field, so any future drift between the file the
  Board signs and the values the engines construct fails CI
  (`tests/unit/config/test_risk_parameters_hydration.py`), plus boot-wiring and
  fail-closed tests for the three entry points
  (`tests/unit/config/test_risk_limits_boot_wiring.py`).
- **HyperGrowth/ETHUSDT is long-only by explicit configuration** (#1020,
  board-approved proposal 2026-07-12-01): `MLBasicSignalGenerator` gains an
  `allow_shorts` flag (default `True`) that, when `False`, withholds the
  `enter_short` opt-in from SELL signals so neither engine ever OPENS a
  short — ENTRY-only gating: the SELL direction is preserved, so
  signal-reversal exits of longs, stop-losses, and BUY-to-cover of existing
  shorts are never affected (risk-review condition C2). The deployment value
  lives in exactly one place, `src/strategies/deployment_config.py`
  (`LONG_ONLY_DEPLOYMENTS`), resolved by `create_hyper_growth_strategy` at
  construction, so live runs and backtests of the same symbol always agree
  with zero extra flags (condition C1; backtest-live parity). Pass
  `allow_shorts=True` explicitly for counterfactual/research runs. The
  execution engine's independent SHORT-inventory margin guard is untouched
  (condition C5). Shadow observability (condition C6): in the LIVE path
  only, a short the strategy sized but config suppressed writes a
  `system_events` row (`event_type=SHORT_ENTRY_SUPPRESSED`,
  `error_code=WOULD_ENTER_SHORT`, component `entry_coordinator`) with signal
  metadata, bounded by the #1016 episode-dedup pattern (first + every 10th +
  an episode-end summary carrying the TRUE total after a 2h inactivity gap)
  and fully fault-isolated; backtests write no events. No migration needed
  (the 22-char enum value fits the varchar(23) column from migration 0013).
  Post-ship proof: live and parity-backtest SHORT entry counts for
  HyperGrowth/ETHUSDT must be exactly 0.

- **Board-ratified risk-limits loader** (#986 step 1): new
  `src/config/risk_limits.py` loads and strictly validates the ratified
  limits file into frozen dataclasses (`RiskLimits` composed of
  `PortfolioLimits`/`PositionLimits`/`StopLimits`/`OperationalLimits`/
  `EscalationPolicy`/`KillSwitchPolicy`, one typed attribute per JSON key).
  Validation is fail-closed (`RiskLimitsError`): pinned `$schema_version`,
  unknown/missing keys rejected, `*_pct` keys checked as decimal fractions in
  (0, 1], and cross-field invariants (base<=max risk, stop-loss ordering,
  dynamic tier arrays equal-length + strictly ascending + every threshold
  below `max_drawdown_pct`). `get_risk_limits()` is the process-cached
  accessor; there is deliberately no env-var path override. NO consumers are
  wired yet (that is migration step 3) — a CI schema test
  (`tests/unit/config/test_risk_limits_schema.py`) loads the real file
  through the real loader on every PR. Per Board ruling [D-2026-07-14-04],
  `risk-limits.json` itself moved byte-identically from `.claude/state/` to
  `src/config/risk-limits.json` (still human-owned, `$owner: human_board`;
  agents never edit its values) and repo references were updated.
- **Sizing visibility for backtests and experiments** (#986 step 2, fixes the
  silent aspect of #1021): (1) the strategy `max_fraction` seeding logic that
  only the backtest CLI had is now a shared helper
  (`resolve_strategy_max_position_size` in
  `src/engines/shared/risk_configuration.py`) used by both the CLI and
  `ExperimentRunner` — the harness now honors strategy risk overrides exactly
  like the CLI (CLI behavior unchanged; harness runs of strategies with
  `max_fraction` overrides now size at the requested cap instead of being
  silently clamped to the bare 0.10 default); (2) the shared
  `PortfolioRiskManager` sizing seam emits a structured WARNING whenever a
  strategy-requested `max_fraction` is clamped by `max_position_size`
  (requested, effective cap, clamped result; deduped per distinct pair);
  (3) backtest results and `ExperimentResult` now carry an
  `effective_sizing` payload (resolved `max_position_size`,
  `base_risk_per_trade`, `max_risk_per_trade`) so the sizing a run actually
  enforced is auto-reported in every artifact.
- **DB-durable short-guard rejection events** (#990 step 4): the live
  SHORT-side margin inventory guard now writes a `system_events` row
  (`event_type=SHORT_ENTRY_BLOCKED`, component `execution`) whenever it
  rejects a short entry — carrying symbol/side, the observed free base-asset
  balance, the $1 dust threshold, the rejection reason
  (`free_inventory_above_threshold` vs the fail-closed
  `balance_lookup_error`/`balance_unavailable` branches), signal
  strength/confidence, and an open-position snapshot. Rows are bounded per
  rejection episode (first + every 10th + an episode-end summary carrying the
  TRUE rejection total, written on guard pass or after a 2h inactivity gap),
  so the confirmed 30-cycle/45-min episode class writes ~4 rows, not 30.
  Purely additive observability: the guard's accept/reject behavior,
  threshold, and ordering are unchanged, and event writes are fault-isolated
  so they can never break or delay the trading decision. No migration needed
  (the 19-char enum value fits the varchar(23) column from migration 0013).
  Funnel query: `SELECT * FROM system_events WHERE event_type =
  'SHORT_ENTRY_BLOCKED'` (`error_code` distinguishes rejection rows from
  `SHORT_GUARD_EPISODE_END` summaries).
- **Point-in-time model pinning for the backtest harness** (#988): new
  `atb backtest` flags `--model-version` (pin an exact registry version) and
  `--model-as-of DATE` (resolve which version was `latest` at that date from
  bundle metadata timestamps, via `src/prediction/models/version_resolver.py`).
  Reuses PR #950's pinning mechanism (`get_bundle_by_key` /
  `ATB_MODEL_VERSION_OVERRIDE`); `MLBasicSignalGenerator` accepts an explicit
  `model_version` and scores every bar with it, bypassing `latest`. Warns
  loudly when the backtest window spans a model-promotion boundary (the
  confound behind the 12-vs-6-trade parity gap, see
  `docs/research/notes/2026-07-12_parity-gap-investigation.md`). Fail-closed:
  an unhonorable pin aborts instead of silently resolving `latest`. Zero
  behavior change when neither flag is passed; the live path cannot be pinned.

### Fixed
- **Restart-safe peak/baseline seeding now works on carry-forward boots** (#1036):
  both durable-history seeders — the `MaxDrawdownGuard` peak (#1001) and the
  `AccountCircuitBreaker` daily baseline + drawdown peak (#1032) — read
  `_recovered_inactive_session_id` to find the prior session holding the
  `account_history` rows. That field's lifetime belongs to the #668
  carry-forward re-entry guard, which clears it during startup BEFORE the first
  loop iteration, so on exactly the boot path a mid-drawdown restart takes
  (clean restart → NEW session → positions carried forward) both seeders read an
  empty value, silently self-anchored to the post-restart balance, and logged
  "account_history peak unavailable" as if that were normal — for 30 days on
  staging. Fixed with a dedicated `_history_seed_session_id`, written once by
  `LiveSessionRecoverer` when a prior session is found and never cleared, and
  resolved through the new `src/engines/live/monitoring/seed_lineage.py`; the
  lineage is now owned by the seeders' need rather than by an unrelated guard.
  The documented ~3s first-snapshot race is handled deterministically instead of
  by timing: an empty-but-successful read is terminal only when NO prior session
  exists (a genuinely fresh account, unchanged behaviour), and is retried within
  the existing `MAX_SEED_ATTEMPTS` budget when history was expected — the guard
  arms provisionally from the current balance so the cap is never unarmed and
  ratchets the peak UP via the new `MaxDrawdownGuard.raise_peak`, while the
  breaker keeps evaluating (its `seed_peak` only ever raises). Seeding
  provenance now tells the truth: the `peak_seed` field on breaker trip/dry-run
  events gains a third value, `seed_unavailable`, for "durable history was
  expected but could not be obtained" — a defect logged at WARNING — so it can
  no longer be confused with `self_anchored`, which means "there was genuinely
  nothing to seed from". The guard logs the same provenance when it arms.
  Prod boots are unaffected (they reuse the active session, whose peak already
  resolved); the 2026-07-14 staging boot would have armed at the durable
  $1015.98 rather than $1015.84, which flips no historical trip decision.
  Review round: the in-line pre-order gate (`check_before_new_risk`) now
  ratchets a provisionally-armed peak too — it previously evaluated against the
  stale boot balance and could admit the entry that the loop check tripped
  close-only on moments later, re-opening the one-iteration leak that gate
  exists to close (the same stale peak also under-throttled `_durable_peak_balance`
  dynamic sizing). The upgrade retries get their own attempt counter, consumed
  only by the once-per-iteration loop check, so the several chokepoint calls per
  iteration cannot burn the 10-attempt budget in seconds. A recovery lookup that
  RAISES now sets `_history_seed_lookup_failed`, so an undetermined lineage
  expects history and latches `seed_unavailable` instead of laundering a failed
  lookup into a legitimate `self_anchored`. `MAX_DRAWDOWN_BREACH` risk events now
  carry `peak_seed`, matching the breaker, so a breach measured off a provisional
  peak is distinguishable in `system_events` from one measured off durable
  history. The legacy `_recovered_inactive_session_id` fallback and its Protocol
  members are gone, making the decoupling unconditional. Finally, a session-REUSE
  boot that finds no snapshots no longer logs "durable seeding FAILED … measuring
  from the depressed value" — there was nothing to seed from, and the wording now
  says so.

- **Macro-event calendar refilled through Jan 2027** (#1053): `config/macro_events.json`
  had no event newer than 2026-07-14, so the macro de-risk guard had zero upcoming
  coverage and its staleness canary
  (`test_default_config_has_upcoming_coverage`) failed on every PR to `develop`
  from 2026-07-28 onward. Appended the confirmed remaining 2026 BLS CPI releases
  (08:30 ET) and Federal Reserve FOMC decision dates (14:00 ET on the final
  meeting day), plus the Fed's tentative Jan 2027 meeting — UTC offsets account
  for the 2026-11-01 EDT→EST switch. Config-only; no engine change. Nearest
  de-risk window opens 2026-09-11T00:30Z (Aug CPI), none active at merge time.

- **Account circuit breakers now measure true equity and survive restarts**
  (#986 items, per log.md [D-2026-07-14-03]; refs #845/#847/#1001 — nothing
  armed: the `account_circuit_breakers` flag stays `off`):
  (1) *Cash-not-equity blindness*: `AccountCircuitBreaker` was evaluated on
  `state.current_balance`, which only moves on realized events —
  structurally blind to an open position's unrealized loss (the exact move
  the 2.5% daily-loss and 15% drawdown halts exist to catch) for the entire
  holding period. Both the loop enforcer (`CircuitBreakerEnforcer.check`)
  and the shared pre-order gate now evaluate TRUE equity =
  `current_balance` + mark-to-market unrealized P&L of open positions (new
  thread-safe `LivePositionTracker.total_unrealized_pnl()`). The equity
  read is fault-isolated via one shared `BreakerEquityFeed` (used by both
  call sites): an unavailable/non-finite/degenerate unrealized read degrades
  explicitly to balance-only with a WARNING (logged on transition, not per
  iteration) — never crashes the loop, never silently halts — and while
  degraded the breaker's latch state is FROZEN: a cash reading measured
  against equity-basis anchors may neither latch a halt (spurious
  daily-loss latch under a winning open position) nor clear one (spurious
  drawdown-latch clear at cash par, which would emit duplicate dry-run
  rows on re-trip); existing latches keep reporting and halting until the
  feed recovers. Backtest gate behavior is unchanged (no provider wired;
  backtest evaluates entries only while flat, where equity == cash by
  identity).
  (2) *Restart-fragile drawdown peak*: `AccountCircuitBreaker._peak` had no
  restart-safe seeding — every restart (~13 in the last 30 prod days)
  silently zeroed the 15% halt's memory (the #845/#847 peak-reset class).
  The enforcer now seeds the peak at arm time from the durable
  `account_history` session equity max (new
  `DatabaseManager.get_session_peak_equity`, session-scoped with the same
  recovered-inactive-session fallback the `MaxDrawdownGuard` uses since
  #1001) via the new `AccountCircuitBreaker.seed_peak` hook (raise-only —
  a stale candidate can never erase observed drawdown). The daily-loss
  baseline seed now uses the day-start snapshot's *equity* (was balance)
  so both halts measure on the same basis. (3) *Auditable dry-run
  evidence* (#968): `CIRCUIT_BREAKER_DRY_RUN` system_events rows and
  trip/dry-run `risk_event` logs now carry the full measurement snapshot —
  equity, balance, unrealized P&L, evaluation basis
  (`equity`/`balance`/`balance_degraded`), current peak, and peak
  provenance (`db_session_max` vs `self_anchored`) — so the staged
  dry-run arming plan can collect valid evidence. Thresholds, flag
  defaults, enforcement actions, and `MaxDrawdownGuard` behavior are
  untouched.
- **Reconciliation edge paths: offline-SL double-count, partial-exit size
  reset, silent periodic close failures** (2026-07-12 loop/state audit,
  closes #980): (1) the legacy SL-based startup fallback re-applied an
  offline-filled stop's `realized_pnl` on top of a `current_balance` the
  exchange sync had already overwritten with the post-fill exchange balance —
  double-counting the P&L in memory and in the `account_balances` ledger; the
  fallback now skips the balance re-application while a sync correction is
  pending (the Trade row and performance record still book the close), and
  `synchronize_account_on_start` persists the POST-reconcile
  `current_balance` instead of the stale pre-reconcile snapshot (write-only
  `_pending_corrected_balance` removed). (2) The startup quantity-mismatch
  correction (`_verify_entry_order`) overwrote `current_size` with the
  recomputed full size, re-inflating a partially-exited recovered position to
  full deployed size (over-sized final close, over-reported P&L); it now
  preserves the remaining fraction (`new_size * prev_current/prev_original`,
  the same scaling the SL re-placement uses) and omits a zero `current_size`
  from the DB persist. (3) The periodic reconciler's external-close branches
  (margin + spot) popped the position from the tracker and stayed silent when
  the DB `close_position` failed, stranding an OPEN row the cycle never
  revisits; both branches now escalate like their startup twins — CRITICAL
  log plus a paged `system_events` row (`RECONCILE_DB_CLOSE_FAILED`,
  `alert=True`).
- **Market full-close SELL capped to holdings and floor-snapped (-2010 class)**
  (2026-07-12 execution audit, Finding 2): the live full-close path derived its
  SELL quantity from notional and snapped it round-to-NEAREST with no free-base
  cap, so a long-close SELL could round UP above actual holdings (the entry
  BUY's fee is deducted from the base fill: held 0.049975 vs derived 0.050000)
  → Binance definitively rejects with -2010 → the close FAILS while the resting
  stop is already cancelled (#710), leaving the position briefly unprotected
  (backstopped only by `_reprotect_position` + the reconciler).
  `LiveExecutionEngine._close_live_order` now mirrors the stop-loss SELL guard
  (`BinanceProvider.place_stop_loss_order`): a closing SELL is capped at the
  free base balance and its lot snap FLOORS (then `quantize_to_step`, LESSONS
  §1.1); zero free base aborts the submit instead of guaranteeing a reject. A
  short-cover BUY intentionally keeps the nearest snap and no base cap — it is
  funded from quote and must repay the full base borrow; flooring it would
  strand interest-accruing borrow dust. Balance-lookup failures degrade to
  uncapped-but-floored so a transient API error never blocks an exit. Backtest
  closes intentionally skip the cap/floor — there is no exchange fee-haircut or
  -2010 mechanic to model, so applying it would only diverge from live parity.
  The shared quote-suffix helper moved to `src.trading.symbols.factory`
  (`base_asset_from_symbol`) so the exchange and execution layers size closes
  against the same base asset. The same hazard in the emergency-close sites
  (entry coordinator, recovery reconciler) is tracked in #989.
- **Max-drawdown hard cap enforced on the same iteration; dynamic-risk
  throttle anchored to the durable session peak** (2026-07-12 risk audit
  P1/P2): the live loop ran `_check_entry_conditions` BEFORE
  `_check_max_drawdown`, so on the exact bar where a stop-loss fill pushed
  drawdown to the 20% cap a fresh entry (up to 20% notional) could execute
  before close-only latched — the guard had no in-line pre-order gate,
  unlike the #807 circuit breaker. Every exposure-increase chokepoint
  (entry evaluation, `execute_entry_locked`, the legacy short path, the
  scale-in close-only provider) now re-assesses the guard in-line via
  `LiveTradingEngine._refresh_drawdown_gate` →
  `MaxDrawdownEnforcer.check_before_new_risk()`, which also re-latches
  close-only in the same iteration after a mid-breach `resume_trading()`
  and can seed the peak before the first entry evaluation after a
  mid-breach restart (in-line seeding never consumes the loop check's
  bounded `MAX_SEED_ATTEMPTS` deferral budget). Relatedly, the graduated
  dynamic-risk throttle read the restart-resettable in-memory
  `PerformanceTracker.peak_balance` while the hard cap used the durable DB
  session peak — a restart mid-drawdown re-anchored the throttle to the
  depressed balance and silently disarmed the 5–20% size reductions (#845
  peak-reset class). All three live throttle call sites (runtime entry
  sizing, `LiveDynamicRiskCoordinator`, `_get_dynamic_risk_adjusted_params`)
  now source `LiveTradingEngine._durable_peak_balance()` — max(guard's
  durable session peak, tracker peak, current balance) — so the throttle and
  the hard cap measure drawdown from the same baseline.
- **`trades.mfe`/`mae` written in corrupted units** (#966): `MFEMAETracker`
  persisted sized, fee-netted values (`size × move − (fee+slippage)`) into
  `trades.mfe`/`mae` and `positions.mfe`/`mae` while the `mfe_price`/
  `mae_price` companions held raw extreme prices — the columns disagreed
  with their own companions by a non-constant ~10-23x factor (varies with
  per-trade position size; #838 units-drift family), and small favorable
  excursions were erased entirely whenever `size × move < fee + slippage`.
  The tracker now records raw unsized price excursion from entry (decimal
  fraction), always derivable from the `_price` companions. Readers are
  era-defensive: `DatabaseManager` serializers and the monitoring
  dashboard's raw-SQL positions path re-derive pre-fix rows from the
  companions via `DatabaseManager.excursion_or_stored()`; the dashboard now
  renders MFE/MAE as percentages (was: fractions formatted as USD).
  Historical prod rows left untouched — backfill/NULL is a separate
  human-approved operation (migration note on #966). (#992)

- **Inference context is scoped, not process-global** (#926, from the #923
  review gauntlet): the live 5s inference deadline rested on an undocumented
  one-engine-per-process invariant — `InferenceContext` was a module global
  set by engine constructors with last-writer-wins semantics, so a
  `Backtester` constructed inside a live process (e.g. a future in-process
  validation gate) would silently strip the live deadline. The context is now
  a `contextvars.ContextVar` with a composition-safe `inference_scope()`
  context manager: `Backtester.run()` executes under a DETERMINISTIC scope
  that restores the caller's policy on exit (constructing a Backtester no
  longer touches the context at all), and the live trading loop pins LIVE on
  its own thread in `_run_trading_loop` (contextvars do not cross threads).
  Behavior is unchanged for today's single-engine processes — proven by the
  existing suite plus a new two-engines-one-process test and a
  DETERMINISTIC-vs-LIVE fast-path parity test.
- **Repeated live inference timeouts now escalate instead of degrading to
  HOLD forever** (#927, from the #923 review gauntlet): each timed-out bar
  already degraded to HOLD with a per-bar WARNING, but
  `PredictionEngine.health_check()` never consulted the timeout counters — a
  permanently hung model looked healthy while the bot silently stopped
  trading. The engine now tracks consecutive live timeouts (reset by any
  successful inference); past a configurable threshold
  (`PredictionConfig.inference_timeout_escalation_threshold`, default 10, env
  `INFERENCE_TIMEOUT_ESCALATION_THRESHOLD`, 0 disables) `health_check()`
  reports a degraded `inference` component, and the live trading loop pages
  once per episode — CRITICAL `system_events` row
  (`INFERENCE_TIMEOUT_ESCALATION`) + operator alert with honest `alert_sent`
  semantics, re-armed after recovery (`INFERENCE_TIMEOUT_RECOVERED`). The
  periodic status line now includes the timeout counters. Observability
  only — never a trading halt: existing positions stay managed.
- **Deterministic backtest inference; loud live timeout accounting** (#912
  side-finding): `PredictionEngine` gated every model inference behind
  `run_with_timeout(max_prediction_latency)` — a 0.1s latency-*alerting*
  budget misused as a hard abort — and additionally replaced *completed*
  predictions with a zeroed error result whenever total wall time exceeded
  that budget. Under CPU load, identical backtests diverged (measured 46 vs
  55 trades on the same model/window/code), breaking the frozen-exam
  evaluation guarantee. Worse, ML signal generators consumed errored results'
  placeholder `price=0.0` as a real prediction, fabricating a −100% predicted
  return (full-strength phantom SELL). Now: a process-wide
  `InferenceContext` (`src/prediction/inference_context.py`) defaults to
  DETERMINISTIC (no inference deadline, no latency-based substitution or
  logging) and is pinned by `Backtester.__init__`; `LiveTradingEngine`
  pins LIVE, where inference runs under a new
  `PredictionConfig.live_inference_timeout` (default 5s, env
  `LIVE_INFERENCE_TIMEOUT`) with loud accounting on timeout — WARNING log,
  `inference_timeouts` counter in `get_performance_stats()`, `timed_out`
  stamp on the error result, and a `timed_out` stamp on the degraded HOLD
  signal's metadata. `max_prediction_latency` is now alert-only (live-context
  WARNING, never gates a result), and both ML signal generators treat any
  errored `PredictionResult` as a failed prediction (explicit HOLD) instead
  of a phantom price. The `timed_out` stamp also flows into
  `strategy_executions.ml_predictions` rows via the #917 signal extractor,
  so degraded live decisions are attributable in the database. Closes #913.

### Added
- **Exit-policy expressibility: MFE early-cut + config-driven trailing/breakeven (#971)**:
  the exit-geometry experiment (docs/research/experiments/2026-07-12_exit-geometry-honest.md,
  Sec. 8) flagged three trade-management policies as inexpressible without src/ patches. Now:
  (a) **MFE-conditioned early-cut** — a new shared `EarlyCutPolicy`
  (`src/position_management/early_cut.py`, params `mfe_threshold_pct`,
  `evaluation_window_hours`) flattens a position whose raw price MFE never reached the
  threshold within the first N hours of entry. One stateless implementation serves both
  engines (backtest `ExitHandler` and `LiveExitHandler` — the #948 barrier-touch pattern):
  the window MFE is recomputed from candle history at each evaluation (entry bar excluded,
  window frozen at entry+N hours), so live restarts cannot corrupt state, and unknowable
  windows never cut (insufficient history, data gaps, and empty windows all HOLD). Both
  engines fail fast at start/run time if the window is not strictly longer than one bar and
  a whole multiple of the traded timeframe (`EarlyCutPolicy.validate_for_timeframe`), and
  the window MFE that triggered a cut is persisted (backtest `Trade.metadata
  ["early_cut_window_mfe_pct"]`; live `strategy_executions.reasons`) so exam output carries
  the MFE-capture metric. Live fires on wall clock vs backtest bar close — tracked as #977.
  MFE here is deliberately raw price excursion, NOT the sized/fee-adjusted
  `MFEMAETracker`/DB `trades.mfe` values (writer path known-corrupted per #966 — untouched
  and not reused). Config channels: strategy `get_risk_overrides()["early_cut"]`,
  `RiskParameters.early_cut`, and hyper_growth factory kwargs
  (`early_cut_mfe_threshold_pct`, `early_cut_evaluation_window_hours`). Exit priority:
  SL > TP > time > early-cut > signal, in both engines. Default OFF everywhere.
  (b) **Config-driven trailing/breakeven** — `build_trailing_stop_policy` now resolves
  strategy `trailing_stop` overrides by key presence: an explicit key wins (including
  explicit `None`, e.g. to block the RiskParameters ATR fallback or disable the breakeven
  move), an absent key falls back to RiskParameters exactly as before, `{"enabled": False}`
  disables trailing entirely, and a cfg-declared breakeven threshold supports a
  breakeven-only policy with no trailing distance. `create_hyper_growth_strategy` exposes
  `enable_trailing_stop`, `trailing_activation_threshold`, `trailing_distance_pct`,
  `breakeven_threshold`, `breakeven_buffer` as factory kwargs (defaults emit the exact
  pre-change overrides dict). Regression evidence: HyperGrowth's live prod config produces
  bit-identical backtest results before/after on the exit-geometry F1–F3 exam folds
  (31/-2.8818%/PF 0.662, 46/-6.6430%/0.528, 70/-11.5577%/0.446 — full float precision,
  including per-trade P&L sequences).
- **Feature-flag observability: vol-target sizing + circuit-breaker dry_run (#964)**: two flags
  under paper-trading evaluation were structurally unobservable — nothing DB-durable recorded
  whether they ever did anything, blocking their promote/kill verdicts. Now (a)
  `VolatilityTargetSizer` records every sizing decision (base size → adjusted size, multiplier,
  realized ATR percentile, target percentile, plus an explicit pass-through marker when no vol
  signal exists) and `Strategy` merges it into `TradingDecision.risk_metrics`, which the live
  engine already persists per candle into `strategy_executions.reasons`
  (`risk_vol_target_*` entries); (b) an `account_circuit_breakers=dry_run` would-have-tripped
  event now writes a `system_events` row (new `EventType.CIRCUIT_BREAKER_DRY_RUN`,
  severity=warning, component=risk, honest `alert_sent=false`) once per trip episode, in
  addition to the ephemeral stdout log. Instrumentation only — no change to actual sizing or
  breaker enforcement. Alembic migration `0013_widen_event_type` widens
  `system_events.event_type` varchar(18→23) for the new value (mirrors 0009).
- **Real manual kill-switch (#922)**: `atb live-control halt --env production|staging|development
  [--reason "..."]` and `atb live-control resume` now exist and are REAL. Halt durably upserts a
  `system_halt` row in the target environment's new `system_control_flags` table; the running
  engine's `SystemHaltEnforcer` polls it at the top of every trading-loop iteration and mirrors
  it into the entry-pause gate, so entries + scale-ins stop within ONE iteration (no restart) while
  exits, stop-losses and reconciliation continue — FEATURE_ENTRY_PAUSE semantics. Both commands
  emit `system_events` rows (`SYSTEM_HALT_COMMAND`/`SYSTEM_RESUME_COMMAND` from the CLI;
  `SYSTEM_HALT`/`SYSTEM_HALT_CLEARED` from the engine when it honors the flag), page the alert
  webhook, and print the account state (open positions + protective stops, `NO STOP` flagged).
  Fail-safe: a DB outage never releases an active halt; halt/resume are idempotent; the halt is
  independent of close-only mode so `resume` cannot clear a drawdown/circuit-breaker trip.
  Fail-CLOSED startup: until the flag has been successfully read once (priming read at engine
  construction, retried each loop iteration) the entry gates refuse new risk, so a reboot behind
  a dead database cannot trade past an operator halt (`SYSTEM_HALT_UNVERIFIED` pages the operator);
  exits/stops/reconciliation are never gated. The CLI echoes the masked resolved DB host before
  mutating. Table also covered by Alembic migration `0012_add_system_control_flags`. The
  simulated `emergency-stop` subcommand was REMOVED — no fake safety commands.
- **Cloud-first model tournaments (#918, #909)**: `atb train cloud` gains
  `--model-type {lstm,cnn_lstm,attention_lstm,tcn,tcn_attention,tft}` and
  `--model-variant {default,lightweight,deep}`, threaded end-to-end through
  `TrainingConfig` → SageMaker job hyperparameters → the training container
  entrypoint (defaults preserve current behavior: `cnn_lstm`/`default`).
  Training-corpus ingestion now consults the year-based parquet cache
  (`atb data prefill-cache`) before any network fetch, fetches missing ranges
  from Binance only, and validates coverage (open-time boundary slack,
  calendar-day start check, ≥99% expected-bar ratio). **Training corpora no
  longer fall back to a third-party provider** — a range Binance/cache cannot
  cover fails loudly with remediation guidance instead of silently switching
  sources mid-corpus (#909). Archive CSV timestamp parsing hardened with
  `format="mixed", utc=True` (Binance's earliest kline archives mix on-the-hour
  and sub-second timestamps in one file). Tournaments run cloud-first from now
  on; see `docs/prediction.md`.
  **⚠️ Deploy note: the ECR training image must be rebuilt and pushed
  (`./src/ml/cloud/build-and-push.sh`) after this merge and before any cloud
  training run uses these fixes — the container bakes in
  `src/ml/training_pipeline/`, and the weekly training routine's image-freshness
  precondition will refuse to run against a stale image.**

- **Cloud training hardening (#890)**: `atb train cloud` accepts `--start-date`/`--end-date`
  (UTC, mutually exclusive with `--days`) for fixed-cutoff experiments; `--no-wait` now uploads
  the S3 data channel before submitting (previously the async path always failed in-container);
  `atb train cloud-status --sync` actually downloads and syncs artifacts; `atb train cloud-list`
  lists real S3 job outputs; new `atb train cloud-promote SYMBOL VERSION --to basic [--set-latest]`
  copies a synced bundle from `price/` into `basic/` without touching `basic/latest` unless
  explicitly requested. Version IDs now include minutes/seconds (`YYYY-MM-DD_HHhMMmSSs_vN`) so
  same-hour cloud jobs cannot collide, and the local sync never overwrites an existing bundle
  (falls back to a `-N` suffixed sibling). Cloud workflow documented in `docs/prediction.md`.

### Changed
- **`--force-price-only` behavior change (#918)**: `atb train model
  --force-price-only` now routes through `PriceOnlyFeatureExtractor` (the 5
  causally-normalized OHLCV features used by `atb train price` and live
  inference) and regresses `close_normalized` instead of the raw dollar close.
  Previously the flag only skipped the sentiment download while still building
  the 9-feature globally-scaled pipeline and predicting raw prices — metrics
  were incomparable with price-only baselines. Bundles still land in the
  `price/` registry namespace (never implicitly in `basic/`), and
  `atb train price` itself is untouched. Pinned by unit tests.
- **#486 live-engine modularization complete**: `LiveTradingEngine._init_modular_handlers`
  (the last open item from `docs/refactor/live_engine_modularization.md`) is now a
  thin orchestrator over four construction-phase helpers — `_init_core_handlers`
  (health/market-data/event-logger/position-tracker/execution-engine),
  `_init_entry_handler` (entry handler + exposure/macro/circuit-breaker gates),
  `_init_exit_handler` (exit handler, sharing the entry side's exposure governor),
  and `_init_risk_guards` (stop-loss manager, account monitor, drawdown +
  circuit-breaker enforcers, session recoverer) — matching the engine's existing
  `_init_*` phase-helper convention. Pure mechanical move: construction order,
  the public constructor signature, and the resulting object graph are unchanged;
  backtest determinism fingerprint byte-identical.

### Fixed
- **#928 `create_model` TypeError for non-CNN architectures**: the trainer always
  forwards `has_sentiment` to `create_model`, but only the CNN-LSTM baseline
  accepts it — `tft`, `tcn_attention`, and the default variants of
  `attention_lstm`/`tcn` crashed at model construction with
  `TypeError: ... unexpected keyword argument 'has_sentiment'`. `create_model`
  now pops `has_sentiment` before the architecture dispatch, so CNN-LSTM still
  receives the real flag and no other factory sees it. A parametrized smoke test
  now constructs every CLI-selectable `(model_type, variant)` pair with the
  trainer's exact kwargs.
- **#914 `strategy_executions.ml_predictions` no longer always null**: every row
  ever written (151k+ in prod) carried JSON `null` because the logging call sites
  extracted prediction data from dataframe columns (`onnx_pred`, `ml_prediction`)
  that component strategies never populate — model outputs live on `Signal.metadata`.
  A new shared extractor (`extract_ml_predictions_from_signal` in
  `src/tech/adapters/row_extractors.py`) pulls the predicted price/return, model
  identity (`engine_model_name`, `model_type`, `model_timeframe`, symbol-guard
  stamps), and generator from the decision's signal metadata, and both engines
  merge it into the logged dict (live entry/exit coordinators; backtest
  entry/no-action/exit sites). Failed predictions now persist
  `{prediction_failed: true, reason: ...}` (plus `error`/`error_type` when
  generators provide them) instead of null, so prediction-path defects like the
  #913 phantom-short class are visible in the DB.
- **Experiment runner: `hyper_growth.min_confidence` override now reaches
  FlatRiskManager**: `ExperimentRunner._apply_strategy_attribute` routed
  `min_confidence` to the position sizer only, which is correct for the
  ConfidenceWeightedSizer-based ml_* strategies but rejected the override for
  `hyper_growth`, whose confidence gate lives on `FlatRiskManager` (its
  leveraged/fixed-fraction sizers have no such attribute). The target list now
  falls back to the risk manager (mirroring `stop_loss_pct`), post-override
  validation bounds the risk-manager-owned gate to [0, 1], and
  `min_confidence_floor` intentionally stays sizer-only (FlatRiskManager does
  no confidence scaling). Unblocks declarative YAML gate-calibration
  experiments on hyper_growth (previously required hand-built strategy
  scripts, as in the 2026-07-05 confidence-calibration study).
- **Exposure-governor pre-enablement fixes** (#802 follow-ups, from the PR merge
  note): (P2) `src/engines/shared/exposure.py::position_notional` now uses a
  position's `current_size` (the live fraction after partial exits / scale-ins)
  instead of the original `size`, so gross exposure is no longer overstated after
  a partial exit. (P3) scale-ins now respect the regime gross-exposure cap too:
  the exposure governor is shared with both engines' exit handlers and clamps a
  scale-in's added exposure to `scale_in_gross_cap_headroom` (conservative cap −
  current gross). Both remain inert unless `enable_exposure_governor` is on. This
  clears the two conditions the PM flagged before the governor can be enabled live.
- **P0: trading symbol now reaches the ML signal generator; cross-symbol model
  substitution is guarded** (2026-07-04 ml-engineer audit finding): the live
  runner and the backtest CLI constructed strategies with zero arguments, so
  `--symbol ETHUSDT` never reached `MLBasicSignalGenerator`, which defaulted to
  `BTCUSDT` for model registry selection — HyperGrowth live on ETHUSDT silently
  scored every bar with the BTCUSDT basic model. Both runners now thread the
  symbol through `call_strategy_factory()` (`src/strategies/__init__.py`) into
  every factory that composes `MLBasicSignalGenerator` (`hyper_growth`,
  `ml_basic`, `leveraged_regime`, `ensemble_weighted`, `StrategyFactory`
  presets); the generator normalizes it to the registry's Binance-style form
  (invalid symbols raise a clear `Invalid trading symbol` error at init). The
  hot-swap path is covered too: `StrategyManager` accepts the trading symbol
  (assigned by the startup sequencer at session start) and threads it through
  `_instantiate_strategy`, so regime-switcher hot-swaps select models for the
  traded pair — and a swap-time missing-model failure rejects the swap and
  keeps the current strategy instead of killing the trading loop.
  Guards at the generator/registry seam (identical in backtest and live):
  - **Fail fast at startup** when no model bundle exists for
    `(symbol, model_type, timeframe)` — the error lists available bundles
    instead of silently substituting the default model.
  - **`FEATURE_ALLOW_CROSS_SYMBOL_MODEL=true`** explicitly opts into the
    substitution: startup logs CRITICAL and pins a deterministic fallback
    bundle (same type/timeframe, `BTCUSDT` preferred), and every resolution
    logs a rate-limited WARNING. **Prod transition path**: production ETHUSDT
    has no `basic` model yet, so promoting this fix requires setting the flag
    temporarily — behavior is then *unchanged but loud* — until an ETHUSDT
    basic model ships, at which point the flag must be unset.
  - **Rate-limited ERROR on mismatch** (separate rate-limit clock per guard
    condition) whenever the resolved bundle's symbol differs from the trading
    symbol, and `Signal.metadata` is stamped with `trading_symbol` +
    `model_symbol` on every branch — including HOLD paths
    (`insufficient_history`, `prediction_failed`,
    `invalid_prediction_or_price`) — for auditability.
  - If the bundle vanishes after startup (registry reload), predictions fail
    safe (HOLD) instead of falling back to another symbol's model.
  Direct constructions without a symbol keep the `BTCUSDT` default.

### Added
- **Account circuit-breaker loop enforcement** (#807 follow-up): a new
  `CircuitBreakerEnforcer` (`src/engines/live/monitoring/circuit_breaker_enforcer.py`)
  runs the #807 `AccountCircuitBreaker` on every trading-loop iteration (mirroring
  `MaxDrawdownEnforcer`), completing the follow-ups flagged as human-sign-off:
  (1) **restart-safe daily baseline** — seeds the daily-loss baseline from the
  day's first `account_history` snapshot (`get_first_snapshot_of_day`) on boot, so
  an intraday restart no longer disarms the halt; (2) **halt on trip** — in
  `active` mode a trip flips the engine's existing **close-only mode** (new entries
  and scale-ins stop; exits/stop-losses keep running — nothing is liquidated,
  matching the `MaxDrawdownGuard` precedent), and in `dry_run` it logs "would
  halt"; (3) **surfacing** — emits a `risk_event` + a CRITICAL `system_events`
  ALERT (`ACCOUNT_CIRCUIT_BREAKER_TRIP`) for the dashboard/alerting, with the log
  signatures added to `.claude/LESSONS.md §5`. Fault-isolated (never crashes the
  loop). Still gated by `account_circuit_breakers` (default `off`). Deliberate
  non-goal: literal force-liquidation of open positions (the codebase does not
  liquidate into a dip; close-only is the safe halt).
- **Account-level circuit breakers** (#807): new `AccountCircuitBreaker`
  (`src/risk/circuit_breaker.py`) enforces hard, account-level safety limits
  independent of strategy logic — a **daily-loss halt** (default 2.5% below a
  UTC-day-anchored baseline → halt new entries for the day, latched) and a
  **drawdown halt** (default 15% peak-to-trough → halt until recovery within 5%
  of peak). Graduated drawdown throttling stays with dynamic-risk (no
  double-count). Wired into the shared `apply_pre_order_gates` seam so a halt
  blocks new entries in both engines and the legacy short path. Controlled by the
  **string** flag `account_circuit_breakers` ∈ `off` / `dry_run` (evaluate + log
  "would halt", no action) / `active` (block entries), read via `get_flag` and
  resolved once at build. Ships `off`. **Follow-ups requiring human sign-off**
  (money-mover / live integration): force-flatten of open positions on trip (vs
  the safe entry-block delivered here), DB-persisted daily baseline reload across
  restarts (a `seed_daily_baseline` hook is provided), and dashboard surfacing.
- **Event-aware de-risking windows** (#806): around high-impact macro events
  (FOMC, CPI) the bot now blocks new entries and halves regime exposure caps.
  New `MacroEventCalendar` / `MacroEventGuard`
  (`src/position_management/macro_events.py`) load a maintained calendar from
  `config/macro_events.json` (dates + per-event N-hours-before / M-hours-after
  window — config, not hardcoded; stale/empty is fail-safe). The guard plugs
  into the shared `apply_pre_order_gates` seam alongside the #802 exposure
  governor, so it applies identically in the backtest and live engines (and the
  legacy short path): inside a window `entry_allowed` is False (block) and
  `exposure_factor` is 0.5 (halves the governor's cap via `extra_factor`).
  Behind `enable_macro_event_guard` (**default OFF**).
- **Sentiment-extreme mean-reversion overlay + short block** (#804): at Fear &
  Greed extremes, fading beats following. New `SentimentExtremeOverlay`
  (`src/strategies/components/sentiment_overlay.py`) wraps the `ml_sentiment`
  signal generator and, when F&G < 15, **blocks new SHORT entries** (capitulation
  shorts get squeezed) and permits new LONGs only within a configurable band of a
  **structural support level** — a config *parameter* (`DEFAULT_SENTIMENT_SUPPORT_LEVEL`,
  default None = no band restriction), since market levels go stale. When F&G > 70
  in a downtrend it permits small fade shorts. Implemented as a `SignalGenerator`
  decorator, so it composes with the ETF flow gate (#803) — most-restrictive-wins,
  any veto → HOLD — and applies in both engines via the strategy. F&G comes from
  `FearGreedProvider` (degrades to neutral offline → overlay inert). Behind
  `enable_sentiment_extreme_overlay` (**default OFF**).
- **Volatility-targeted position sizing** (#805): a new `VolatilityTargetSizer`
  (`src/strategies/components/position_sizer.py`) wraps a base sizer and scales
  its output by `target_atr_percentile / atr_percentile` (from the regime
  detector) so per-position dollar-vol is roughly constant — smaller in high vol,
  larger in calm, bounded to avoid blow-ups. Passes through unchanged when the
  regime/ATR-percentile is unavailable (never guesses). Wired into
  `ml_basic`/`ml_adaptive` behind `enable_vol_target_sizing` (**default OFF**,
  requires regime detection). Also: `kelly_momentum` now clamps fractional Kelly
  to `DEFAULT_MAX_KELLY_FRACTION` (0.5) for bear safety (full/half Kelly
  over-sizes into drawdowns); and `momentum_leverage` / `hyper_growth` emit a
  startup warning that they are not recommended for bear/high-vol regimes.
- **ETF net-flow signal + flow gate** (#803): US spot BTC/ETH ETF net flows are
  the marginal buyer/seller this cycle, but the bot had no flow awareness. New
  `ETFFlowProvider` (`src/data_providers/etf_flow_provider.py`) ingests daily net
  flows, caches to parquet (atomic write), and degrades gracefully
  (fetch → cache → bundled seed) so it never hard-fails a loop. Derived features:
  5d/20d net-flow z-scores (regime-aware — a sustained outflow streak reads
  strongly negative) and consecutive-outflow-day count. A rule-based **gate**
  (`FlowGatedSignalGenerator`) vetoes NEW LONG entries while the 5-day flow
  z-score is below a configurable threshold (default −1.0), implemented as a
  signal-generator decorator so it applies in both engines via the strategy with
  no per-engine wiring (SELL/HOLD pass through; unknown flow does not block).
  Wired into `ml_basic`/`ml_adaptive` behind `enable_etf_flow_gate` (**default
  OFF**). A separate `ETFFlowFeatureExtractor` exposes the same features as
  optional model inputs but is **inert until a compatible model is retrained**
  (it changes the feature schema) — registered only behind
  `etf_flows_features.enabled`. See `docs/data_pipeline.md`.
- **Regime-gated gross exposure caps** (#802): a new `ExposureGovernor`
  (`src/strategies/components/exposure_governor.py`) caps *total gross open
  exposure* (sum of |entry notional| / current equity) by market regime — in a
  bear, exposure itself is the primary risk lever. Defaults (config, overridable):
  trend_down+high_vol 15%, trend_down+low_vol 20%, range 20–30%, trend_up 35–50%;
  an unknown/None regime uses the most-conservative 15% cap. Applied after
  position sizing / dynamic risk and before order placement, as an **absolute
  cap** (min-wins, never double-counting dynamic risk's graduated throttle). The
  gate lives once on `SharedEntryHandlerMixin.apply_pre_order_gates` and is
  invoked identically by the backtest and live runtime entry handlers **and** the
  legacy short path (no bypass); gross exposure is computed by the shared
  `src/engines/shared/exposure.py` from both engines' `BasePosition` objects, so
  the arithmetic can't drift (backtest-live parity). Behind the
  `enable_exposure_governor` feature flag, **default OFF**. Requires regime
  detection (`enable_regime_detection`) on for non-conservative caps.
- **Bear-market model-validation gate** (#801): ML model promotion is now gated
  on a fixed set of historical bear/crash/chop windows. A candidate model's
  `latest` symlink is flipped only after it keeps max-drawdown at or below a
  per-window threshold (`config/validation_windows.json`). New
  `src/ml/validation/` package: `BearValidationHarness` scores a model per
  window (Sharpe / max-drawdown / win-rate / trades) via the backtest engine
  (reusing `ExperimentRunner`, so `mock`/`fixture` providers give deterministic
  CI runs); `promote_version_if_valid` makes the promotion decision and writes
  an auditable `validation_audit.json` next to the model version. Because the
  prediction registry resolves models purely by the `latest` symlink, the gate
  scores the *candidate* via flip → validate → roll-back-on-failure (a
  canary-with-rollback: a failing model is reverted to the previously-live
  version). Wired into `atb live-control deploy-model` (now validation-gated,
  `--skip-validation` human override) and the training `--auto-deploy` path
  (training promotes as before; on validation failure `latest` rolls back to the
  pre-training model). New `atb live-control validate-model` scores a model
  (flip/validate/always-roll-back) without changing what is live.
  Un-runnable validation (e.g. missing data) is *inconclusive* → soft-pass with
  a loud warning unless `VALIDATION_REQUIRED` is set. Thresholds are config, not
  code. See `docs/prediction.md` → "Bear-market validation gate".
- **Live enforcement of the portfolio max-drawdown hard cap** (risk-officer
  2026-07-04 finding, corroborating the 2026-06-08 observability audit —
  `RiskManager.check_drawdown()` had zero callers, so nothing halted the live
  engine at `max_drawdown_pct`): new `MaxDrawdownGuard` + `MaxDrawdownEnforcer`
  (`src/engines/live/monitoring/drawdown_guard.py`) measure drawdown from the
  session peak balance on every trading-loop iteration and, at the cap (0.20),
  trip the existing close-only mode — entries, legacy shorts, and scale-ins
  stop (close-only now also gates the `execute_entry_locked` chokepoint and
  the scale-in branch); exits/stop-losses keep running, nothing is
  liquidated. Peak baseline = peak true equity since the last reconciled
  reset (session-scoped; phantom-era ledger history deliberately excluded;
  durable cross-session peak tracked in #847). Emits a CRITICAL `system_events` row
  (`MAX_DRAWDOWN_BREACH`), a structured `risk_event`, and the alert webhook;
  latched (no re-trigger spam) and restart-safe (peak recomputed from
  `account_history` on boot via `DatabaseManager.get_session_peak_balance`).
  Warning tiers per risk-limits.json escalation: WARNING at 50% of the cap,
  CRITICAL at 80%, rate-limited. Operators clear a trip by restarting with
  `FEATURE_MAX_DRAWDOWN_RESET_PEAK=true` (re-baselines the peak; remove the
  flag afterwards). See `docs/live_trading.md` → "Max-drawdown hard cap".
- `FEATURE_ENTRY_PAUSE` feature flag: when truthy the live engine blocks all
  exposure INCREASES — new positions (long, short, and the legacy duck-typed
  short path) AND scale-ins — while exits, partial exits, stop-loss
  management, reconciliation, and monitoring continue untouched. Lets a human
  flatten risk ahead of macro events (FOMC/CPI) with a single env var and no
  code redeploy. Skips log one rate-limited WARNING per
  `ENTRY_PAUSE_WARNING_INTERVAL_SECONDS` (300s) via the shared
  `EntryPauseGate` (`src/engines/live/execution/entry_pause.py`), consulted by
  `LiveEntryCoordinator` (entry evaluation, entry execution defense-in-depth,
  legacy short path) and `LiveExitHandler` (scale-in decision). Discoverable
  default (`"entry_pause": false`) lives in `feature_flags.json`; the
  `FEATURE_ENTRY_PAUSE` env var remains the override path.

### Fixed
- **Stop-loss re-placement could arm a naked margin position for an
  externally-closed position** (Codex review of #852, finding 2 — pre-existing):
  when a position is closed or liquidated externally while the bot is offline,
  its DB row stays OPEN and is re-loaded on the next startup. Stop-loss
  verification deliberately runs *before* the asset-holdings check (so an offline
  SL *fill* can book its realized P&L first), so for an externally-closed
  position the tracked stop looks missing/cancelled and was **re-placed with
  `AUTO_REPAY`** before the holdings check could remove the phantom — on margin,
  the naked-position (fund-loss) path. The periodic cycle had the same risk (it
  iterates a stale snapshot copy while step 1b removes phantoms from the live
  tracker). A new `_position_holding_is_gone(exchange, use_margin, position)`
  guard now gates all five stop re-placement sites (startup `_verify_stop_loss`
  not-found + cancelled/expired/rejected branches, startup `reconcile_position`
  step-3 placement, periodic step-2 re-placement, and periodic
  `_place_missing_stop_loss`): it positively confirms the asset is gone using the
  same 50%-of-tracked thresholds as `_verify_asset_holdings` /
  `_verify_margin_position_exists` (margin short → borrowed, long → netAsset;
  short-circuits on `exchange_close_pending`), and **fails safe** (returns
  `False`, keep protecting) on a transient API error. Ordering was **not**
  changed, so offline SL-fill P&L booking is preserved. A follow-up (Codex review
  of #881) extended the guard to two more paths — the crash-recovery stop in
  `_reconcile_filled_entry` (a pending entry that filled then closed externally
  while offline is now handled as an external close: no stop, no emergency-sell)
  and the startup partial-exit `_resize_stop_loss_after_partial_exit` — and made
  margin-**long** liveness robust: `get_balance` returns `None` for **both** an
  absent asset and a transient error, so a fully-closed margin long could not be
  distinguished from an API blip; a new `_margin_net_asset`
  (`get_margin_account_asset`: zeros for an absent asset, `None` only on error)
  now backs the guard and both margin-long phantom-removers. Spot is unaffected
  (AUTO_REPAY is a no-op on spot and an oversell is exchange-rejected). Adds 22
  unit tests.
- **Max-drawdown guard mis-seeded its peak from the configured balance**
  (prod 2026-07-04: guard armed at $100.00 vs true session equity $84.42 and
  immediately warned at a phantom 15.60% drawdown): the seed took
  `max(db_peak, tracker_peak, balance)` and the PerformanceTracker peak
  initializes from `INITIAL_BALANCE` (the optimistic book value from the June
  phantom-balance pathology). The `account_history` session max is now
  authoritative — the tracker peak is no longer a seed candidate; fallback is
  the current recovered balance. A failed DB read now defers seeding to the
  next loop cycle (bounded by `MAX_SEED_ATTEMPTS`) instead of latching a
  half-seeded baseline. Deeper fix included: the live engine now constructs
  `PerformanceTracker` from the RESUMED session balance rather than the
  configured amount, which also fixes the phantom ~15% in
  `account_history.drawdown` and dynamic-risk drawdown after restarts.
- **Kelly sizer never received trade outcomes — Kelly sizing was permanently
  in cold-start fallback** (#840): `KellyCriterionSizer.record_trade` had zero
  engine callers, so `has_sufficient_history` stayed `False` forever and any
  Kelly-sized strategy silently traded its `fallback_fraction` in both
  backtest and live. Realized outcomes now flow through shared seams: final
  closes via `PerformanceTracker.add_trade_listener` (the same `record_trade`
  choke point both engines already call on every close, including live
  crash-recovery closes) and each banked partial-exit slice via an identical
  `on_partial_exit` hook on both position trackers — all funneling into
  `Strategy.on_trade_closed` → duck-typed `position_sizer.record_trade`, so
  backtest/live parity is structural and a position that banks partials
  before stopping out counts its wins, not just a final-slice loss. Outcomes
  are UNSIZED R-multiples (directional price move), so past sizing decisions
  cannot bias Kelly's reward:risk statistics; breakeven and near-zero-size
  bookkeeping closes are skipped. `LeveragedPositionSizer` forwards
  `record_trade` to its base sizer, the legacy `KellySizer` gains a
  `record_trade` adapter onto the same seam, and `kelly_momentum`'s
  `fallback_fraction` default now uses `DEFAULT_KELLY_FALLBACK_FRACTION`
  (0.02) instead of a divergent local 0.03.
- **Backtest partial-exit accounting booked fraction-of-position as
  fraction-of-balance** — a units-collision family that fabricated returns in
  every backtest with partial exits (a kelly_momentum ETHUSDT 30d run booked
  +$14.19 of phantom credits on $0.07–0.29 of notional and reported +16.67%
  where reality was ~0%):
  - Both engines' exit handlers now convert the policy's fraction-of-original
    to balance-fraction units (`fraction_of_original × original_size`) before
    P&L computation AND the size decrement; the shared
    `PartialExitExecutor` docstring now pins this units contract.
  - Phantom position zeroing fixed: `current_size` decrements in consistent
    units, and the backtest tracker clamps the exit to the remaining size
    (mirroring live), so final closes no longer book `Trade.pnl = 0.0`
    (0%-win-rate artifacts).
  - Zombie scale-ins guarded in both engines: a position fully consumed by
    partial exits can no longer be revived by a scale-in. When partials fully
    consume a backtest position, the engine now closes it immediately
    ("Partial exits complete @ level N", parity with live).
  - Live scale-ins now convert policy units the same way (dev-flagged path,
    #734 — no production behavior change; `live_partial_operations` is off).
  - Live DB persistence now records the same balance-fraction delta the
    runtime tracker applies (`apply_partial_exit_update` /
    `apply_scale_in_update` previously subtracted/added the raw
    fraction-of-original from the balance-fraction `Position.current_size`,
    phantom-closing rows and corrupting crash-recovery `daily_risk_used`).
    `PartialTrade.size` is likewise recorded in balance-fraction units.
  - Backtest max drawdown now marks open positions to market: the equity
    series fed to the performance tracker includes open-position unrealized
    P&L, so adverse excursions appear in MaxDD (previously invisible —
    a −9.4% excursion read as 0.026% MaxDD).
  - Strategy-declared `partial_operations` overrides now hydrate in backtests
    (previously `DEFAULT_PARTIAL_EXIT_TARGETS` always won); hydration moved to
    a shared `build_partial_exit_policy` used by both engines.
  - Backtest partial-exit fees/slippage now use the engine's configured rates
    (previously always the defaults, ignoring `fee_rate`/`slippage_rate`).
  - Backtest scale-ins now respect the max-position cap with live's
    never-shrink semantics (#835 parity): growth clamps to headroom,
    over-cap positions are never shrunk.
  - NOTE: deterministic backtest fingerprints change — the old numbers were
    fabricated. All historical backtest results with partial exits are suspect.

### Changed
- HyperGrowth default sizing raised: `risk_fraction` / `base_fraction`
  0.20 → 0.25 (`stop_loss_pct` stays 0.10). Board-approved 2026-07-03 with the
  risk-officer condition of ≤2% realized risk per trade: live confidence
  scaling lands realized notional at ~0.46–0.80 of base (≈11–20% of balance),
  so the 10% stop bounds loss at ≈1.1–2.0% per trade.
- Live max-position cap made explicit and enforced end-to-end:
  `railway.json` `startCommand` (the value prod actually runs) and the
  Dockerfile CMD now pass `--max-position 0.20` (prod previously ran an
  implicit `0.5`). The engine now wires `max_position_size` into
  `LiveExitHandler`, scale-ins are clamped to the remaining max-position
  headroom (previously only the daily-risk budget bounded them, which resets
  daily and allowed an at-cap position to keep growing), and
  `LivePositionTracker.apply_scale_in` caps `current_size` growth at the cap
  (was hardcoded 1.0) without shrinking already-over-cap adopted positions.
  Consciously accepted gaps: (a) the backtest engine does not yet enforce the
  scale-in max-position clamp — the parity clamp + test land in the sibling
  backtest PR (`fix/backtest-partial-exit-units`); (b) HyperGrowth's
  strategy-level `max_fraction` override is 0.25 while live is pinned to 0.20
  via `railway.json` — default backtests of HyperGrowth should pass
  `--max-position-size 0.20` to match prod.
- `LiveTradingEngine.start()` bootstrap sequence extracted into a new
  `LiveStartupSequencer` (`engines/live/startup.py`, #486 follow-up): the public
  `start()` is now a thin delegator to `LiveStartupSequencer.run()`, and the
  seven bootstrap phase helpers (session recover/create + wiring, #668
  open-position carry-forward, #657 self-heal, account sync, runtime services,
  main-loop launch) move verbatim behind an engine-backref `Protocol`
  (mechanical `self.` → `state.`). The capital-critical startup ordering and the
  public `start()` signature are preserved exactly. Adds a direct
  `LiveStartupSequencer` unit test file. Pure refactor — backtest determinism
  fingerprint byte-identical. (#486)
- Legacy duck-typed short-entry path moved off `LiveTradingEngine` into
  `LiveEntryCoordinator.process_legacy_short_entry` (#486 follow-up): the
  ~100-line `_process_legacy_short_entry` body is now a verbatim coordinator
  method (mechanical `self.` → `state.`, with the entry execution routed through
  the coordinator's own `execute_entry`); the trading loop calls the coordinator
  directly (the engine wrapper was removed — no test-mock seam or other caller).
  Hardens a carried-over bare `except Exception` around `get_risk_overrides()` to
  log at WARNING (was a silent swallow on a live short-entry path). Adds seven
  direct `LiveEntryCoordinator` unit tests for the moved path. Pure refactor —
  backtest determinism fingerprint byte-identical. (#486)
- Live entry/exit coordinator `Protocol` types tightened (#486 Step D): the
  engine-state backref `Protocol`s (`LiveEntryEngineState`,
  `LiveExitEngineState`) now declare `data_provider: DataProvider`,
  `db_manager: DatabaseManager`, `_base_asset_locks: BaseAssetLockRegistry`, and
  `_component_strategy: ComponentStrategy | None` (were bare `Any`), matching the
  concrete-typing standard set by the later coordinators / `LiveSessionRecoverer`.
  `exchange_interface` / `strategy` stay `Any` (genuinely duck-typed). Their unit
  tests now build the mocked backref with `create_autospec(..., instance=True)`
  instead of `MagicMock(spec=...)`, so call-signature drift on the spec'd engine
  helpers is caught, not just attribute-name drift. Typing/test-only — no runtime
  change; backtest determinism fingerprint byte-identical. (#486)
- `LiveTradingEngine._trading_loop` readability: extracted the ~100-line legacy
  duck-typed short-entry path into `_process_legacy_short_entry()` and the
  periodic account snapshot + exchange-sync block into
  `_log_periodic_account_state()`. Both are behavior-preserving moves (the loop
  body shrinks ~390 → ~250 lines); the loop, its per-iteration control flow, and
  the capital-critical error-handling/backoff block stay inline on the engine.
  Pure refactor — backtest determinism fingerprint byte-identical. (#486)
- `LiveTradingEngine.start()` decomposed from a ~327-line bootstrap monolith into
  a thin ~18-line phase orchestrator that calls cohesive, single-purpose private
  helpers (`_begin_session_runtime`, `_bootstrap_trading_session`,
  `_carry_forward_open_positions`, `_self_heal_terminal_positions`,
  `_synchronize_account_on_start`, `_start_runtime_services`,
  `_run_main_loop_until_stopped`). Each block moved verbatim — the
  capital-critical startup ordering (recover → create session → #668
  carry-forward → #657 self-heal → account sync → runtime services → loop
  kickoff) and the public `start()` signature are preserved exactly. Pure
  refactor — backtest determinism fingerprint byte-identical. (#486)
- `LiveTradingEngine.__init__` decomposed from a ~534-line monolith into a thin
  ~110-line orchestrator that calls cohesive, single-purpose private
  initializer helpers (`_validate_inputs`, `_resolve_settings`,
  `_init_coordinators`, `_init_risk_manager`, `_init_risk_policies`,
  `_init_partial_operations`, `_init_correlation`, `_init_database`,
  `_init_dynamic_risk_manager`, `_init_exchange_interface`,
  `_resume_balance_from_snapshot`, `_init_strategy_manager`,
  `_seed_trading_state`, `_init_time_exit_policy`, `_install_signal_handlers`).
  Each block moved verbatim — construction ordering, the full 35-param public
  constructor signature, and every public attribute are preserved exactly.
  Aligned `LiveLoopTimingEngineState.data_freshness_threshold` to `int` (was
  `float`) so it matches the engine attribute (`MarketDataHandler` and the
  sibling interval fields are already `int`); this latent inconsistency was
  previously masked by mypy's same-`__init__` deferral. Pure refactor — backtest
  determinism fingerprint byte-identical. (#486)
- `LiveTradingEngine` dynamic-risk adjustment extracted into
  `LiveDynamicRiskCoordinator` (`engines/live/dynamic_risk_coordinator.py`):
  `_apply_dynamic_risk_adjustment` and `_log_dynamic_risk_adjustments` move
  verbatim (mechanical `self.` → `state.` against an engine backref
  `Protocol`); the engine keeps thin delegating wrappers (still called by the
  trading loop and by `LiveEntryCoordinator` via `state._apply_dynamic_risk_adjustment`).
  Adds direct `LiveDynamicRiskCoordinator` unit tests. Pure refactor — backtest
  determinism fingerprint byte-identical; engine `trading_engine.py` ~2,570 →
  ~2,490 lines. (#486)
- `LiveTradingEngine` trading-loop timing helpers extracted into
  `LiveLoopTimingCoordinator` (`engines/live/loop_timing.py`):
  `_sleep_with_interrupt`, `_calculate_adaptive_interval`, and `_is_data_fresh`
  move verbatim (mechanical `self.` → `state.` against an engine backref
  `Protocol`); the engine keeps thin delegating wrappers (still called by the
  trading loop, and `_is_data_fresh` by `LiveMarketDataCoordinator`). Leaf
  helpers — no order placement or balance mutation. Pure refactor — backtest
  determinism fingerprint byte-identical; engine `trading_engine.py` ~2,630 →
  ~2,570 lines. (#486)
- `LiveTradingEngine` per-candle market-data + context read path extracted into
  `LiveMarketDataCoordinator` (`engines/live/execution/market_data_coordinator.py`):
  `_is_context_ready`, `_get_latest_data`, `_add_sentiment_data`, and
  `_build_correlation_context` move verbatim (mechanical `self.` → `state.`
  against an engine backref `Protocol`); the engine keeps thin delegating
  wrappers (still called by the trading loop and, for the correlation context,
  by `StrategyRuntimeCoordinator`). Read-only path — no order placement or
  balance mutation. Pure refactor — backtest determinism fingerprint
  byte-identical; engine `trading_engine.py` ~2,880 → ~2,630 lines. (#486)
- `LiveTradingEngine` order-fill callbacks extracted into
  `LiveOrderFillCoordinator` (`engines/live/execution/order_fill_coordinator.py`).
  The `OrderTracker` callbacks — `_handle_order_fill`, `_handle_partial_fill`,
  `_handle_order_cancel` (+ its `_handle_stop_loss_cancelled` escalation), and
  `_handle_order_tracking_lost` — move verbatim (mechanical `self.` → `state.`
  against an engine backref `Protocol`); the engine keeps thin delegating
  wrappers and still registers those wrappers with `OrderTracker`. These run on
  the OrderTracker poll thread; the coordinator holds no state of its own, so
  the single-writer / thread-safe-handoff discipline (stop-loss fills enqueued
  on `_pending_fill_exits`, #631; atomic tracker mutations) is unchanged. Pure
  refactor — backtest determinism fingerprint byte-identical; engine
  `trading_engine.py` ~3,117 → ~2,880 lines. (#486)
- `LiveTradingEngine` exit pipeline extracted into `LiveExitCoordinator`
  (`engines/live/execution/exit_coordinator.py`), mirroring the entry
  extraction. `_check_exit_conditions`, `_execute_exit`, and
  `_execute_exit_locked` move verbatim (a mechanical `self.` → `state.`
  rewrite against an engine backref `Protocol`); the engine keeps thin
  delegating wrappers so all call sites and test mock points are unchanged.
  `check_exit_conditions` invokes the close through the engine's
  `_execute_exit` wrapper so existing engine-level test mocks still intercept;
  the base-asset close lock (#703) and the resting-stop cancel-before-close
  ordering (#710) are preserved. Pure refactor — backtest determinism
  fingerprint byte-identical before/after; engine `trading_engine.py`
  3,574 → ~3,130 lines. (#486)

### Fixed
- Hardened `LiveOrderFillCoordinator` CODE.md compliance after the #486
  order-fill extraction (issues carried over verbatim from the engine): the
  order-fill `logger.info` uses lazy `%s` formatting (was an f-string); the
  cancel-refund's original-quantity fallback uses an explicit
  `quantity is not None` check instead of `or 0.0` (Position-Fields rule — a
  legitimate `0.0` is valid state, not "unset"; behaviour-neutral here given
  the downstream `> 0` guard); and the entry-fee-refund-failure
  `logger.critical` now passes `exc_info=True` (balance-integrity failure
  where the traceback matters most). Adds direct `LiveOrderFillCoordinator`
  unit tests covering the deferred stop-loss-close queue handoff, the
  stop-loss-cancel escalation seam, the cancel-refund full/partial/`None`-qty
  branches, and the fail-closed tracking-lost contract. (#486 follow-up)
- Hardened `LiveExitCoordinator` CODE.md compliance after the #486 exit
  extraction (issues carried over verbatim from the engine): the exit-logging
  `logger.error` calls use lazy `%s` formatting (were f-strings); the
  position-age log reason uses `datetime.now(UTC)` instead of the deprecated
  `datetime.utcnow()` (behaviour-preserving — both sides compared tz-naive);
  the realized-P&L balance-failure `logger.error` now passes `exc_info=True`
  (financial-state failure where the traceback matters most); and
  `check_exit_conditions` / `execute_exit` / `execute_exit_locked` gained
  `Any` annotations on `runtime_decision`/`candle` and a `-> None` return.
  Adds direct `LiveExitCoordinator` unit tests covering the close-routing seam
  (`state._execute_exit`), the base-asset-lock delegation, and the
  `execute_exit_locked` early-return guards. (#486 follow-up)
- Live entry stop-loss gate no longer silently skips a misconfigured `0.0`
  stop. `LiveEntryCoordinator.execute_entry_locked` now keys the server-side
  stop-loss placement on `stop_loss is not None` (was a truthy check), so a
  `0.0` stop enters the placement path and fails there → emergency-close,
  rather than leaving the position open and unprotected. Also hardened the
  surrounding CODE.md issues carried over in the #486 entry extraction: the
  stop-loss-calc and risk-override failure paths now log at WARNING (were
  silent / `debug`), the emergency-close error log uses lazy `%s` formatting,
  and the entry-reason `stop_loss`/`take_profit` checks use `is not None`.
  Adds direct `LiveEntryCoordinator.execute_entry_locked` unit-test coverage
  for the guard, tracking-failure, balance-failure, risk-failure, ambiguous,
  and stop-loss-placement branches. (#486 follow-up)
- Backtests are now bit-reproducible — `Backtester.run` pins BLAS/OpenMP thread
  pools to 1 (`threadpoolctl`) for the duration of the run. Multi-threaded
  parallel float reduction is non-associative, so its run-to-run ordering could
  perturb a feature value enough to flip a near-threshold ML signal, changing
  the trade count (49 vs 50 vs 51 observed on the same inputs) and breaking the
  backtest↔live parity fingerprint that refactor work relies on. Investigation
  ruled out ONNX inference (byte-identical within and across processes,
  multi- and single-threaded), `PYTHONHASHSEED` (10 fixed seeds identical), and
  the prediction cache (varied with caching disabled); the cause was BLAS thread
  scheduling. ONNX keeps its own (deterministic) thread pool, so inference stays
  multi-threaded — measured backtest wall-time is neutral-to-faster, since
  pinning also avoids thread oversubscription across concurrent backtest
  processes. A new `tests/integration/parity/test_backtest_determinism.py`
  guards the guarantee. (#486 parity work)

### Changed
- Entry decision + execution pipeline extracted from `LiveTradingEngine` into
  `src/engines/live/execution/entry_coordinator.py` (`LiveEntryCoordinator`,
  #486): `check_entry_conditions` (signal/sizing/SL-TP derivation) and the
  base-asset-locked `execute_entry` → `execute_entry_locked` order path
  (duplicate/limit guards, balance + fee accounting, position tracking, risk
  re-registration, server-side stop-loss placement, and the emergency-close
  fallbacks). This is a real-money path, so the move is verbatim — the methods
  are unchanged except for `self.`→`state.` against an engine backref; the
  base-asset locking and ordering (#703) are preserved. The two engine methods
  callers mock (`_execute_exit`, `_record_event`) are invoked through the
  backref so test mocks still intercept. The engine keeps thin delegating
  wrappers, dropping ~620 lines (to ~3,575). The deterministic backtest↔live
  parity fingerprint is byte-identical before and after the extraction.
- WebSocket stream-health subsystem extracted from `LiveTradingEngine` into
  `src/engines/live/ws_health.py` (`WebSocketHealthMonitor`, #486): WS stream
  startup, the background health-monitor thread and its loop, kline/user-stream
  staleness detection, reconnect/probe decisions, degraded-user hard-reconnect +
  primary restore, and draining the order-fill exit queue on the trading-loop
  thread. The lock-free single-writer threading model is preserved byte-for-byte
  — the daemon-thread handle, the reconnect-failure counters, the
  `_ws_kline_active` flag, and the thread-safe `_pending_fill_exits` queue all
  stay on the engine and are accessed by the monitor via a narrow `Protocol`
  backref, so the single writer (the health thread) and the single reader (the
  trading loop) are unchanged. The engine keeps thin delegating wrappers so the
  loop call sites and all test mock points are unchanged; the three test-mocked
  sibling calls route back through the engine wrappers. The deterministic
  backtest↔live parity fingerprint is byte-identical before and after the
  extraction.
- Strategy hot-swap / model-update lifecycle extracted from `LiveTradingEngine`
  into `src/engines/live/strategy_hot_swap.py` (`StrategyHotSwapCoordinator`,
  #486): the public `hot_swap_strategy` / `update_model` entry points, the
  `StrategyManager` callbacks, the loop-applied `_apply_pending_strategy_update`,
  and the post-swap refresh of all strategy-derived engine state (trailing-stop
  / partial-operations / time-exit policies, component risk re-binding,
  correlation-handler strategy reference). The engine keeps thin delegating
  wrappers so the public API, the `__init__` callback registrations, the
  trading-loop call site, and test mock points are unchanged. The coordinator
  reads/writes engine state at call time via a narrow `Protocol`; all mutation
  runs on the single trading-loop thread (the entry points/callbacks only queue
  a `StrategyManager`-locked pending update), so the lock-free design is
  preserved. Pure refactor (live-engine only; no backtest/shared code touched);
  full unit suite incl. the hot-swap behavior tests stays green. Engine: 5,107
  → 4,790 lines.
- Strategy-runtime coordination extracted from `LiveTradingEngine` into
  `src/engines/live/strategy_runtime.py` (`StrategyRuntimeCoordinator`, #486):
  strategy normalization (`_configure_strategy`), the component risk-context
  provider (correlation hydration), runtime dataframe prep, `RuntimeContext`
  construction from live positions, per-candle runtime decision processing, and
  the construction-time risk-parameter merge/clone helpers. The engine keeps
  thin delegating wrappers so all call sites and test mock points are unchanged;
  the coordinator reads/writes the engine's strategy-runtime state at call time
  via a narrow `Protocol`, all on the single trading-loop thread. Pure refactor
  (no behavior change): full unit suite, parity suite, and the deterministic
  backtest fingerprint are byte-identical before/after. Engine: 5,383 → 5,105
  lines.
- `LiveTradingEngine` construction-time settings resolution (feature flags /
  env / app config) moved to `src/engines/live/config.py`
  (`LiveEngineSettings`, #486 step d): the #734 `live_partial_operations`
  gate, the `FEATURE_ENABLE_REGIME_DETECTION` env flag, and the
  `EXECUTION_FILL_POLICY` fill-policy read. `runner.py` resolves and injects
  settings explicitly; the engine self-resolves when not injected (using its
  module-level lookups so existing test patch points keep working).
  Runtime-dynamic flag reads (`ws_user_hard_reconnect`, hot-swap partial-ops
  re-check, heartbeat steps) intentionally stay runtime.
- Live trading engine refactor, steps 1–3 of #486 (pure refactor, no behavior
  change; verified by the full unit suite, the parity suite, and a
  deterministic backtest fingerprint that is byte-identical before/after):
  - Exchange-facing stop-loss lifecycle (placement with retry, cancellation,
    fill/held-inventory queries, re-protection, offline-fill detection for the
    legacy reconciliation fallback) moved from `LiveTradingEngine` into
    `src/engines/live/execution/stop_loss_manager.py` (`LiveStopLossManager`).
    The engine no longer calls `place_stop_loss_order`, `cancel_order`,
    `get_open_orders`, or `get_order` directly — it orchestrates via thin
    delegating wrappers.
  - Account monitoring glue (balance/equity snapshots, status lines,
    performance summaries, dataframe extraction helpers) moved to
    `src/engines/live/monitoring/` (`LiveAccountMonitor`).
  - Session/crash-recovery startup sequence (balance recovery, persisted
    position reload with stale-OPEN self-healing, risk-manager
    re-registration, startup exchange reconciliation incl. the legacy
    SL-based fallback) moved to `src/engines/live/recovery.py`
    (`LiveSessionRecoverer`). Close-accounting helpers shared by the exit and
    recovery paths moved to `src/engines/live/trade_close_accounting.py`
    (re-exported from `trading_engine`). Engine across all four extractions:
    6,558 → 5,368 lines.
  - The three byte-identical entry-handler methods (`_extract_entry_plan`,
    `_apply_dynamic_risk`, `get_dynamic_risk_adjustments`) now live once in
    `src/engines/shared/execution/entry_handler_mixin.py`
    (`SharedEntryHandlerMixin`), inherited by both the backtest and live
    entry handlers so this slice of backtest-live parity holds by
    construction. Divergent orchestration (`process_runtime_decision`,
    `execute_entry`, exit checks) is intentionally left engine-specific.

### Fixed
- Periodic reconciler now persists a balance-neutral audit `trades` row when it
  detects an externally-closed position (margin and spot branches of
  `PeriodicReconciler._reconcile_cycle`), extending the startup external-close
  audit row to the periodic cycle. Each branch delegates to the startup
  reconciler's `_log_external_close_trade` (so it books identically: GROSS
  `Trade.pnl` at a proxy mark-to-market price, dedup key
  `reconcile_ext_<db_position_id>`, `balance_realized=False`), popping the
  position only if still tracked and gating the row on the DB `close_position`
  call actually returning `True` (it swallows DB errors to `False`) so a failed
  close is re-reconciled rather than logged for a still-open position.
  The periodic spot path also **self-heals** the session balance the same cycle
  via a new `_reconcile_spot_balance`, which values a **fresh** position snapshot
  — fixing a stale-snapshot over-correction where the periodic balance check
  counted a just-closed position's notional and over-corrected the balance by it
  for ~one cycle (~2 min) before self-healing. Margin balance stays owned by
  `AccountSynchronizer._sync_margin_equity`.
- Backtest risk tracking now covers next-bar (pending) entries (#757):
  the post-fill `RiskManager.update_position` call passed the `PositionSide`
  enum, whose string validation (`side in VALID_SIDES`) raised `ValueError`
  on every call — swallowed with a warning — so `daily_risk_used` and
  position tracking for correlation control silently omitted every pending
  entry. Backtests could take position sequences a correctly-accounted run
  would have rejected. The side now converts via `to_side_string`, like the
  immediate-entry path.
- Live daily P&L survives restarts now (#766): day-start balance recovery
  queried `DatabaseManager.get_first_snapshot_of_day`, which was never
  implemented (`AttributeError` swallowed as a "graceful fallback"), and the
  recovery helper itself was never invoked — so every intraday restart reset
  the daily P&L baseline to the restart-time balance. The method now exists
  (earliest `account_history` row of the UTC day for the session) and is
  wired into the first snapshot after engine start. Trading-day semantics are
  explicitly UTC throughout the event logger (was local `date.today()`,
  skewing day boundaries on non-UTC hosts).
- Backtest trades persist the correct `pnl_percent` for longs (#758):
  the backtest event logger passed the engines' `PositionSide` enum into
  `log_trade`, which compares against the **database** `PositionSide` —
  cross-enum equality is always False, so every long backtest trade was
  stored with the short formula (sign-flipped). `log_trade` now normalizes
  any Enum side/source by value before classification (hardens all callers)
  and the backtest call site converts via `to_side_string`.
- Correlation control no longer silently drops peer symbols (#759): the
  no-window fallback omitted the required `start` argument, so every call
  raised `TypeError` (swallowed) and the peer vanished from correlated-
  exposure accounting in BOTH engines. A failed window computation now falls
  back to the default correlation window; when no time window is derivable
  at all (non-datetime index), peers are skipped with an explicit WARNING
  instead of fabricating a wall-clock window (backtest lookahead).
- Backtest strategies can finally see their open position (#756):
  `_build_runtime_context` passed the `PositionSide` enum into
  `ComponentPosition`, whose validation expects "long"/"short" strings, so
  construction raised `ValueError` on every candle (swallowed) and component
  strategies always received `current_positions=None` — while live populated
  it correctly. Position-aware logic (pyramiding guards, exposure checks) was
  silently inert in backtests. The side now converts via `to_side_string`,
  exactly like live.
- CoinbaseProvider no longer submits every order as MARKET (#762):
  `_convert_to_cb_type` was keyed by lowercase strings while `OrderType`
  enum values are uppercase, so the lookup always fell back to "market" —
  limit orders lost price protection and stop orders fired immediately.
  Mapping is now enum-keyed, unknown types raise instead of defaulting to
  the most dangerous order type, and GTD time_in_force is rejected before
  the API call (it requires an end_time this client cannot send).
- `LivePositionTracker.recover_positions` actually recovers positions now
  (#764): it called `DatabaseManager.get_open_positions`, a method that does
  not exist, so the swallowed `AttributeError` made it always return `[]` —
  a silent fail-open trap for any future recovery caller. It now maps the
  dict rows from the real `get_active_positions` API with the same
  normalization and hydration as the engine's `_recover_active_positions`
  (uppercase DB side, tracker key fallback to row id, partial-op state,
  reconciliation ids), skips invalid-entry-price rows with a CRITICAL log,
  and isolates per-row failures.
- `TradeProtocol` members are now read-only properties (#767), so concrete
  trade classes with narrower types (non-Optional datetimes, `PositionSide`
  enum side) conform structurally — the three `cast("TradeProtocol", ...)`
  workarounds at the engines' `record_trade` call sites are gone. The `side`
  member is honestly typed `str | Enum | None` (record_trade stringifies it).
- Backtest trailing-stop updates no longer crash the run when trailing
  activates without a stop improvement (#761): `TrailingStopManager.update`
  legitimately returns `updated=True, new_stop_price=None` (e.g. ATR
  unavailable on the activation candle), and the backtest tracker compared
  that `None` against the current stop (`TypeError`, unwrapped). The tracker
  now mirrors the live tracker: flag updates apply, price comparison skipped.
- `build_time_exit_policy` (engines/shared) can now actually build a policy
  (#760): it passed `exit_time`/`exit_days` kwargs that `TimeExitPolicy` does
  not accept, so it always raised `TypeError` internally and returned `None`.
  It now maps the same `time_exits` config shape as both engines' builders
  (max holding, end-of-day/weekend flat, timezone, restrictions) and honors
  both `params.time_exits` and the legacy `params.max_holding_hours` fallback.
- `StrategyManager.update_model` with no strategy loaded now fails with the
  intended descriptive `ValueError` (#765) instead of an `AttributeError`
  raised while formatting the error message itself (`self.current_strategy.name`
  on `None`), which surfaced as a misleading generic failed update.
- `atb data populate-dummy` works again (#763): `log_trade` was called with the
  nonexistent `order_id` kwarg (the parameter is `exit_order_id`), so the first
  generated trade raised `TypeError` and the command always failed. Same bug
  class as #732; an autospec'd regression test now enforces the real signature.
- A REJECTED stop-loss is now re-placed and an unexpected stop-loss
  termination escalates (#741). The reconciler's re-placement branches
  (periodic loop and startup `_verify_stop_loss`) matched only
  CANCELLED/EXPIRED/missing, so a triggered STOP_LOSS_LIMIT whose limit
  leg was rejected by margin checks (-2010 class) fell through every
  cycle — position permanently unprotected, no escalation. Both branches
  now treat REJECTED as terminal. The engine's `_handle_order_cancel`
  also no longer ignores stop-loss order ids: when a tracked position's
  stop terminates unexpectedly it clears the stale id (so the
  reconciler's missing-stop path re-protects next cycle), logs CRITICAL,
  and emits a `system_events` row (`STOP_LOSS_CANCELLED`) with webhook
  alert. Deliberate close-path cancels are unaffected (they stop
  tracking the order before the callback can fire).
- Repo-wide static-analysis debt cleared — `atb dev quality` (black, ruff,
  mypy, bandit) now passes from a red baseline of 26 unformatted files, 171
  ruff errors, ~700 mypy errors across ~90 files, and 25 bandit findings.
  All fixes are type/lint-level with no runtime behavior change: annotations
  (`X | None` lazy-init attributes, honest container/dict types, SQLAlchemy
  `Mapped[...]` column annotations), justified `cast()`s at untyped
  numpy/onnx/keras/exchange boundaries, removal of ~45 stale `type: ignore`
  comments, and isinstance tuples → PEP 604 unions. Bandit
  try/except-pass/continue sites now log (breadth unchanged; debug in
  per-candle hot loops, WARNING elsewhere); false positives carry justified
  `# nosec` markers; the one `assert` in `src/` is an explicit raise.
  Repaired silently-dead tooling config: `mypy.ini` per-module ignore
  sections stopped matching after the `src/` layout migration (modules
  gained the `src.` prefix) and its `exclude` regex had a trailing `|`
  matching every path; `types-PyYAML` is now pinned so `yaml` imports
  type-check. TensorFlow guarded imports use a `TYPE_CHECKING`-stable
  pattern so mypy results match whether TF is installed or not.
  Static analysis exposed several pre-existing behavioral defects which are
  deliberately NOT fixed here — each is marked with a `KNOWN BUG` comment at
  the site: backtest strategies never see open positions in
  `RuntimeContext` (enum-vs-string side validation always raises, swallowed
  per candle); risk tracking silently skipped for next-bar entries;
  persisted `pnl_percent` uses the short formula for long backtest trades;
  correlation control silently drops peer symbols on a missing-argument
  `TypeError`; `build_time_exit_policy` can never produce a policy;
  Coinbase enum order types map to lowercase keys that never match (limit
  orders would submit as market); `atb data populate-dummy` crashes on a
  nonexistent `log_trade(order_id=...)` kwarg.
- Periodic reconciler now books realized P&L when it detects a filled
  stop-loss. Both detection paths previously corrupted tracked capital:
  the stop-verification branch closed the DB row with NO balance update
  (and no trade record), and the margin holdings check misclassified a
  just-filled short stop-loss (AUTO_REPAY zeroes the borrow) as
  "externally closed" (the spot holdings check had the identical flaw:
  a filled stop also empties the held balance), closing the row with no
  exit price at all. Every
  SL loss the reconciler processed before the engine's deferred-exit
  drain (~equal ~2-minute cadences, so a large fraction) silently never
  hit the balance → overstated capital → oversized subsequent positions.
  Both the margin and spot holdings checks now consult the tracked stop
  order before classifying an external close.
  Both paths now delegate to the startup reconciler's filled-SL handler
  (#731): DB close first (a failed close leaves the position tracked for
  retry), P&L with USD-normalized commission and margin interest, plus a
  deduplicated `trades` row. The periodic wrapper skips when the engine's
  deferred-exit drain already processed the fill (no double-booking) and
  defers classification (fail-closed) when the stop's state cannot be
  confirmed.
- OrderTracker no longer converts an API outage into a position deletion.
  After `MAX_API_ERROR_RETRIES` (10) consecutive failed/`None` polls
  (~50 s at the live 5 s interval) the tracker fired `on_cancel`, and
  `_handle_order_cancel` popped the (possibly live) position from the
  tracker and refunded its entry fee — manufacturing untracked exchange
  exposure, a corrupted balance, and room for a double entry on the next
  signal, exactly during exchange API degradations (LESSONS §1.8 fail-open
  class). Polling give-up now routes to a new `on_tracking_lost` callback;
  the engine's `_handle_order_tracking_lost` keeps the position tracked,
  leaves the balance untouched, and escalates with a critical
  `system_events` row (`ORDER_TRACKING_LOST`) + webhook alert so the
  periodic reconciler resolves the order's true state from the exchange.
  `on_cancel` now fires only for exchange-confirmed terminal states.
- Closed live `trades` rows now persist `commission` and `quantity` (previously
  always `0` / `NULL`). The live close path (`LiveTradingEngine._close_position`
  and the offline stop-loss reconciliation path) now passes `commission` and
  `quantity` to `DatabaseManager.log_trade`, which already supported both.
  `trades.commission` is the round-trip fee in **USD** (`entry_fee + exit_fee`) —
  the same values booked to `account_balances` (entry as the `entry_fee_<symbol>`
  ledger event, exit folded into `realized_pnl_<symbol>`), **not** the raw
  `orders.actual_commission` (which is denominated in the received asset and
  populated asynchronously, so unit-ambiguous and unreliable at close time).
  `trades.quantity` is the actual filled base quantity, scaled by
  `current_size/original_size` for partially-exited positions (NULL for scale-in
  positions, whose held quantity is not derivable, and for corrupt sizing).
  `DatabaseManager._trade_net_pnl` now also subtracts `commission`, so true net P&L
  (`pnl - commission - margin_interest_cost`) flows through performance metrics and
  `recover_last_balance` reconstruction — correcting a latent overstatement now that
  commission is populated (historical rows carry `commission = 0` and are unaffected).
  For positions recovered after a restart, the entry-fee leg is reconstructed from the
  fee model (the `positions` table does not persist entry fee) rather than dropped, and
  scaled to the closed portion so a partial final close's commission matches its
  portion-level pnl/quantity. The `PositionReconciler` offline stop-loss path
  (`_realize_pnl_on_close`) now also inserts a `trades` row — previously it
  balance-corrected and DB-closed the position but recorded **no trade at all** (deduped
  via the exit order id + `uq_trade_order_session`). `LiveExecutionEngine` now converts an
  exchange fill commission to USD via its `commission_asset` (a base-asset commission on a
  buy, e.g. ETH, is priced into USD; an unconvertible asset like BNB falls back to the
  modelled fee) — fixing a latent bug where a base-asset commission could be booked as if
  it were USD. Relatedly, `_recover_active_positions` now hydrates
  `original_size`/`current_size` and partial-operation counters from the DB, so a position
  partially exited before a restart closes at its remaining size. The commission→USD
  conversion is shared via `src/engines/shared/commission.py` and applied on the
  reconciler offline-SL path too (a short's stop-loss is a base-asset buy), so it is
  never booked wrong-unit. The reconciler logs its trade row only after the DB position
  is actually closed and with a stable, non-NULL dedup key (real exit order id, else a
  synthetic id from the position) so a re-run cannot insert a duplicate
  (`uq_trade_order_session`; NULL≠NULL in Postgres) — guarding the #657/#668 phantom-trade
  class; a failure to persist the row after the balance was corrected now escalates to
  CRITICAL rather than a silent warning. See the "Trade fee accounting" note in
  `docs/live_trading.md`.
- Reconciler accounting hardening (review follow-ups): the offline stop-loss close now
  realizes P&L **only after** the DB position is actually closed (a failed close no longer
  double-subtracts P&L on the next reconcile), and a failed balance write skips the audit +
  trade row (no `trades`/`account_balances` divergence). Fees route through the shared
  `CostCalculator` (no duplicated fee modelling); the SL exit-fee fallback and the recovered
  entry/exit reconciler bookings now normalize commission to USD via `commission_asset` like
  the rest of the change. A scaled-in position closed by the reconciler stores NULL quantity
  and an un-inflated entry fee, matching the engine close path. `_extract_base_asset` now
  delegates to the shared `split_base_quote`. The mock DB enforces `uq_trade_order_session`
  so the dedup path is unit-tested.
- Live engine hard-disables partial exits / scale-ins behind the default-OFF
  `live_partial_operations` feature flag (#734). The live engine executed
  partial operations as bookkeeping only — `_execute_partial_exit` /
  `_execute_scale_in` mutate the tracker/DB but **never place an exchange
  order** — and with mismatched units (policy fractions of the original
  position applied to fraction-of-balance state), so on a real account a
  winner reaching the default +2%/+3% triggers desynced tracked size from
  actual holdings (stranded inventory, un-repaid margin borrows, -2010 close
  failures), booked phantom realized PnL, and freed daily-risk budget that
  was still deployed. All three activation paths are gated (constructor,
  strategy hot-swap overrides, runtime policy hydration via the existing
  opt-in state). Re-enable only for development of the #734 fix.
- Reconciler no longer places a DUPLICATE stop-loss when an order lookup
  fails transiently (#713). `BinanceProvider.get_order` swallows every
  exception into `None`, and both stop-loss verifiers (startup
  `PositionReconciler._verify_stop_loss` and the periodic reconciler's
  stop-verification loop) treated `None` as "stop missing" — clearing the
  tracked `stop_loss_order_id` and re-placing a new stop while the original
  could still be resting on the exchange (reserving base/margin, able to
  cause -2010 on a later close, and able to flip the position if both
  stops fill). Added a fail-closed `ExchangeInterface.get_order_checked`
  (Binance override returns `None` only on a confirmed -2013
  "order does not exist" and raises `OrderLookupError` on any unconfirmed
  lookup), and both verifiers now skip the cycle on an unconfirmed lookup
  instead of re-placing. Confirmed-missing stops are still re-placed.
- Live trade recovery on the `emergency_sync` path no longer silently fails.
  `AccountSynchronizer.recover_missing_trades` called
  `DatabaseManager.log_trade(order_id=...)`, but `log_trade` has no `order_id`
  parameter (the field is `exit_order_id`) and no `**kwargs`, so every recovered
  trade raised `TypeError` — swallowed by the per-trade `except` — and was never
  persisted to the ledger. Maps `trade.order_id` onto `exit_order_id` (which feeds
  the `Trade.order_id` column). Adds a regression test that drives
  `recover_missing_trades` with an autospec'd `DatabaseManager`, so the real
  `log_trade` signature is enforced. Also clears pre-existing mypy loop-variable
  and ruff `UP038` debt on `account_sync.py` (behaviour-neutral).
- Reconciler `trades` rows now cover two more close paths that previously corrected state
  but recorded no trade row (extending #731's offline stop-loss trade-row logging). (1) The **crash-recovery
  FULL_EXIT** path (`_reconcile_filled_exit`) opts into `log_trade=True` with a stable dedup
  key — the real exchange exit order id, else a synthetic `reconcile_exit_<position_id>` — and
  realizes P&L **only after** the DB position is actually closed (a failed close no longer
  double-corrects the balance on the next reconcile pass). (2) **External/manual closes**
  (operator sells on the exchange UI, or a liquidation) detected by `_verify_asset_holdings`
  (spot) and `_remove_phantom_position` (margin) now persist a **balance-neutral** audit trade
  row — commission (reconstructed entry leg) + quantity + GROSS pnl, priced mark-to-market via
  the data provider (degrading to entry price → pnl 0 when no price source) — deduped by a
  synthetic `reconcile_ext_<position_id>` key, gated on the DB close succeeding. These paths
  deliberately do **not** realize P&L: a spot external close's capital is already reconciled by
  startup Step C (`_reconcile_balance`), and a margin external close's by
  `AccountSynchronizer._sync_margin_equity`, so writing the balance here too would double-book
  the `account_balances` ledger. `PositionReconciler` now accepts an optional `data_provider`
  for the mark-to-market estimate. Hardening on all reconciler close paths: the DB-close gate now
  reads `close_position`'s actual return (it returns `False` **without raising** on a missing row
  or a rolled-back commit, so "did not raise" was not "closed"); the external-close paths use
  `pop_position` so a position already reconciled earlier in the same run is not logged twice (the
  `reconcile_exit_`/`reconcile_ext_` keys do not collide); and a failed trade-row write on a
  balance-neutral path now escalates as a missing-audit-row alert rather than a false
  "account_balances/trades DIVERGED" page. (Known follow-up: `PeriodicReconciler._reconcile_cycle`
  has parallel inline external-close detection that still records no trade row — its capital is
  reconciled each cycle by the periodic balance step (notional check, like startup Step C), so this
  is an audit-row gap, not a balance gap.)
- Margin-equity balance corrections are now audited and alertable.
  `margin_equity_sync_correction` book-downs (written by
  `AccountSynchronizer._sync_margin_equity`) previously updated the balance ledger
  without recording a `reconciliation_audit_events` row or a warning-level
  `system_events` row, so the single largest capital event a margin session can
  produce was invisible to monitoring/auditing — a −$15.75 (−15.8%) production
  book-down on 2026-06-03 (and a second −$1.37 on 2026-06-05) left zero audit
  trail. The path now emits both records via a new best-effort
  `_record_equity_correction_audit` helper: an immutable audit row
  (`entity_type='balance'`, `field='total_balance'`, before/after values, severity
  `HIGH`, escalating to `CRITICAL` when divergence ≥ 5%) and a `BALANCE_ADJUSTMENT`
  system event at `warning` severity (`critical` when ≥ 5%) so alerting can see large
  book-downs. Both writes are independently guarded so a logging failure can neither
  raise into the sync loop nor unwind the already-persisted correction; emission is
  skipped entirely if `update_balance` itself reports failure (no audit for a
  correction that never persisted). The audit binds to the same session the balance
  write used — resolved via `update_balance`'s own `_current_session_id` fallback — so
  the first post-restart correction (when `AccountSynchronizer.session_id` has not yet
  been assigned) is captured too, not just steady-state periodic syncs.
- Live position/trade recovery no longer crashes on `Decimal`-vs-`float`
  arithmetic. `DatabaseManager.get_active_positions` and `get_recent_trades`
  now coerce SQLAlchemy `Numeric(18,8)` columns (which read back from
  PostgreSQL as `Decimal`) to `float` at the source — `float()` for
  non-nullable columns, `_to_optional_float()` for nullable ones — mirroring
  the existing `orders_data` block and `LivePositionTracker.recover_positions`.
  Previously these raw `Decimal`s flowed through `_recover_active_positions`
  into recovered `Position` objects and raised `unsupported operand type(s)
  for *: 'decimal.Decimal' and 'float'` in reconciliation's default
  stop-loss branches (`entry_price * (1.0 ± DEFAULT_STOP_LOSS_PCT)`), which
  run *before* the `place_stop_loss_order` boundary that PR #653 had patched.
  Also keeps dashboard consumers JSON-serializable (`json.dumps` raises on
  `Decimal`).
- Live restart balance recovery no longer crashes or silently resets on
  `Decimal`-vs-`float` arithmetic (same `Numeric` class as above, balance path).
  `DatabaseManager.recover_last_balance`'s trades fallback computed
  `initial_balance + net PnL`, raising `TypeError` on `Decimal + float` — swallowed
  by `_recover_existing_session`, which then returned `None` and reset the engine to
  its default balance on restart. With no trades it returned a raw `Decimal` that
  later broke `_print_final_stats`' float arithmetic on shutdown
  (`unsupported operand -: Decimal and float`). The fallback now coerces
  `float(initial_balance)`; `_recover_existing_session` coerces the recovered value
  to `float` and fails fast (raises) on a non-finite balance *before* its `> 0`
  positivity filter, so corrupt persisted state can never reach position sizing or
  silently fall back to the default balance.
- Backtest-live engine parity: closed nine silent divergences. Backtest now
  propagates `TimeExitPolicy`-specific exit reasons (`"Max holding period"`,
  `"Weekend flat"`, etc.) instead of hardcoding `"Time limit"`; gained an
  optional `annual_margin_interest_rate` parameter on `Backtester` mirroring
  live's `MarginInterestTracker` (default `0.0` preserves spot-mode
  behaviour); now sums `entry_fee + exit_fee + margin_interest_cost` into
  `PerformanceTracker.record_trade` matching live's total-fee semantics;
  persists `margin_interest_cost` to the `trades` DB column via
  `EventLogger.log_completed_trade`. Live now wires `CorrelationHandler`
  into `LiveEntryHandler` and threads the full `symbol/timeframe/df/index`
  context through `_check_entry_conditions` so correlation-driven sizing
  reduction actually fires; backfills historical sentiment over the full
  buffer before overlaying the live snapshot so ML strategies get
  equivalent inputs; sweeps the position tracker after reconciliation to
  register reconciler-created positions with the risk manager (using
  `current_size` to preserve partial-exit accounting); passes the live
  positions list to the direct `ComponentStrategy.process_candle` path.
  Documented tick-size rounding, margin interest, and single-vs-multi-position
  as known parity caveats on the `Backtester` docstring.
- Live trading engine no longer shuts itself down during transient database
  outages. Transient DB-connectivity errors (DNS resolution failures, dropped
  connections, brief Postgres unavailability) are now classified and *ridden
  out* with a bounded backoff instead of counting toward
  `max_consecutive_errors`. This was the root cause of the 2026-05-19 incident:
  a multi-hour Railway internal-DNS outage made `postgres.railway.internal`
  unresolvable, every loop iteration raised `OperationalError`, the
  consecutive-error limit tripped, and **both the staging and production bots
  went offline — silently — for ~12 days**. `pool_pre_ping` reconnects
  automatically once the database returns. Permanent faults (bad credentials,
  missing role/database, permission denied) are excluded and still fail fast,
  and an outage lasting more than 30 minutes drops the engine into close-only
  mode (new entries suspended; exits and server-side stop-losses continue).
- Prediction-cache performance test (`test_cache_performance_characteristics`)
  is no longer timing-flaky on loaded CI runners. It previously took the *mean*
  of `time.time()` over 100 cold, fully-mocked operations and asserted cache-hit
  was within 5× a tiny (~0.13ms/op) noise-dominated cache-miss baseline, so a
  single GC/scheduler pause inflating the mean would trip it (it failed twice on
  PR #637). It now warms up, samples many ops with `perf_counter`, and asserts
  the *median* (immune to those outliers) against a generous absolute budget. It
  is also marked `@pytest.mark.performance` so it runs in the nightly performance
  workflow rather than the blocking PR integration gate.

### Added
- Heartbeat staleness monitor (`scripts/check_heartbeat.py` +
  `.github/workflows/heartbeat-monitor.yml`): a scheduled, read-only CI job that
  fails (notifying maintainers) when an active trading session's
  `account_history` snapshot goes stale beyond a threshold (default 2h) — the
  canonical liveness signal. Requires the `RAILWAY_STAGING_DATABASE_URL` /
  `RAILWAY_PRODUCTION_DATABASE_URL` repository secrets.

### Changed
- `railway.json`: raised the Trading Bot `restartPolicyMaxRetries` from 3 to 10
  so Railway keeps retrying through longer transient infrastructure failures.
- `/deploy-staging` and `/deploy-prod` slash-command skills rewritten to match
  the actual `develop` → `staging` → `main` promotion workflow (Railway
  development → staging → production). `/deploy-prod` no longer does
  `git reset --hard origin/staging` + force-push to `main` (which would rewrite
  production history and drop the "Promote to production" commits that live only
  on `main`); it now opens an additive **"Promote to production" PR**
  (`staging`→`main`), reconciles changelog conflicts by merging `main` into
  `staging`, waits for green CI, and merges with a merge commit. `/deploy-staging`
  syncs the long-running `staging` branch to `develop`.
- Protected the `staging` branch (`allow_deletions: false`, force-push still
  allowed) so the repo-wide `delete_branch_on_merge: true` no longer
  auto-deletes it when a `staging`→`main` promotion PR is merged. `staging` is a
  long-running branch bound to the Railway staging environment and must persist.

### Security
- Hardened a batch of security findings from a repo-wide scan (bandit + manual
  audit):
  - Monitoring dashboard: added a token auth guard (`MONITORING_DASHBOARD_TOKEN`)
    on state-changing/data-leaking endpoints (`POST /api/balance`,
    `POST /api/config`, `POST /api/debug/fix-positions`, `GET /api/debug/positions`).
    Fails closed in production when no token is set; warns-and-allows only in
    explicit dev/test envs. Restricted Socket.IO CORS from `"*"` to same-origin
    (override via `MONITORING_CORS_ALLOWED_ORIGINS`).
  - SageMaker artifact extraction now validates tar members (rejects path
    traversal / zip-slip and escaping symlinks). Model-registry sync validates
    `version_id`/`model_type` from `metadata.json` and asserts the resolved path
    stays inside the registry before any `rmtree`/`copytree`/`symlink`.
    S3 artifact download skips object keys that escape the target directory.
  - `get_secret_key()` now fails closed: an unset `ENV`/`FLASK_ENV` is treated as
    production instead of silently returning the public dev key.
  - Admin UI login compares the username in constant time (`hmac.compare_digest`).
  - `atb data cache-manager --detailed` uses a restricted unpickler (allowlisted
    pandas/numpy types) instead of raw `pickle.load` on legacy `.pkl` files.
  - JUnit XML parsing uses `defusedxml` (XXE / billion-laughs hardening).
  - Tightened temp-shim permissions to `0o700`; quoted/validated table
    identifiers in the DB integrity check; marked the dashboard's `0.0.0.0`
    bind intentional.

### Added
- **Monitoring dashboard mobile layout**: V2 dashboard reflows below 768px to a
  bottom tab bar + stacked content + inline inspector. Reuses the same React
  store and data flow; layout swap driven by `useIsMobile()` hook backed by
  `window.matchMedia` with a resize listener so it adapts live. iOS safe-area
  insets respected via `viewport-fit=cover` + `env(safe-area-inset-*)`.
- **Monitoring dashboard V2 redesign**: chart-led layout with left-rail nav
  (Dash / Pos / Strat / Trades / Risk / Logs), KPI strip, hero equity chart
  with overlay toggles (benchmark / trades / drawdown), positions strip, and
  a swappable right inspector. Light + dark themes (toggle persisted to
  `localStorage`). Tech stack swap: Bootstrap + Chart.js → React 18 (UMD) +
  Babel-standalone + socket.io-client. CDN scripts pinned with SRI hashes.
- New `GET /api/dashboard/state` endpoint bundles metrics + positions +
  trades + bot meta in a single request to keep first paint snappy. Accepts
  `?trades_limit=` (clamped to 1..500). Falls back to per-resource fetches
  in the JS adapter if the bundled endpoint is unavailable.
- New `MonitoringDashboard._get_bot_meta()` reads strategy / symbols /
  timeframe / mode / `max_open_positions` from the most recent **running**
  `trading_sessions` row (falls back to the most recent overall row),
  matching the "Exchange Mode & Account Type Safety" guidance so a stale
  paper-mode session can't mask an active live one.
- `.claude/launch.json` — preview-server configurations for all three
  dashboards plus live-health.
- Experimentation framework (`src/experiments/`) with declarative YAML suites,
  `atb experiment run|list|show|promote` CLI, ranked reporter with statistical
  verdicts, file-based ledger under `experiments/.history/`, and promotion
  writer for `StrategyVersionRecord`/`ChangeRecord` plus patch YAML emission.
- ML signal generators now expose `long_entry_threshold`, `short_entry_threshold`,
  `confidence_multiplier`, and regime-specific thresholds as overridable instance
  attributes (class constants remain as defaults).
- `ConfidenceWeightedSizer` gained `min_confidence_floor` parameter.
- `create_ml_basic_strategy`, `create_ml_adaptive_strategy`, and
  `create_ml_sentiment_strategy` accept the new tuning knobs.

### Removed
- Deleted the unused first-attempt optimizer layer: `src/optimizer/analyzer.py`,
  `validator.py`, `strategy_drift.py`, the `atb optimizer` CLI, the
  `OptimizationCycle` DB model/table, `DatabaseManager.record_optimization_cycle`,
  `fetch_optimization_cycles`, and the `/api/optimizer/cycles` dashboard route.
  Alembic migration `0011_drop_optimization_cycles` drops the table.
- Renamed `src/optimizer/` → `src/experiments/` now that the package reflects
  its actual purpose. `atb walk-forward` continues to work via
  `src/experiments/walk_forward.py`.

### Fixed
- Binance margin-WS keepalive noise + user-stream watchdog gap (#608).
  `python-binance==1.0.36` multiplexes margin user-data subscriptions over a
  shared `ws_api` connection that Binance closes every ~2 min with WS code
  1011 'keepalive ping timeout'. The library's reconnect machinery recovers
  but each cycle surfaces an unretrieved-task exception on the asyncio
  default handler (~720/day on prod). Added
  `BinanceWSKeepaliveFilter` (rate-limits to one full traceback per 60s
  window with a periodic suppression summary) and extended
  `BinanceProvider.ws_healthy` to fail when the user/margin stream is
  configured but stale or non-PRIMARY (was previously kline-only, masking a
  permanently-dark user stream). New `user_ws_healthy` property exposes the
  user-stream status directly.
- `BinanceWSKeepaliveFilter` now also matches the ws_api subscribe-timeout
  signature (GH #608 follow-up). #609's filter only matched the 1011
  'keepalive ping timeout' close code, which never fires on prod — the
  actual ~2-min churn is the margin `userDataStream.subscribe` request
  timing out after 10s (`BinanceWebsocketUnableToConnect: Request timed
  out`), which carries no 'keepalive ping timeout' text and so was never
  suppressed. Replaced the single fingerprint with `KEEPALIVE_MARKER_GROUPS`
  (match all markers in any group); a `binance/ws/` anchor prevents
  swallowing connection errors raised by our own code.
- Add ban-aware retry to Binance client startup — parses `-1003` ban expiry and sleeps until lifted instead of crashing (#590)
- `hyper_growth`: fix silent-SELL bug caused by feature-shape mismatch
  (#603). The factory wired `MLBasicSignalGenerator(model_type="sentiment")`
  but fed the sentiment model the 5-column price-only feature tensor
  instead of the 10 columns it was trained on. The model returned 0.0 on
  every bar, which the generator converted to `predicted_return=-1.0` and
  emitted as a constant SELL with confidence=1.0. Swapped to
  `model_type="basic"` (real directional edge of 55-57% BUY accuracy at
  12-24h horizons). Also tightened the default `stop_loss_pct` from 0.20
  to 0.10. On BTCUSDT 1h 2024: 14.16% → 99.80% return, 7.24% → 4.74% max
  drawdown, 0.055 → 0.259 Sharpe.

---

## 2026-02-18

### Infrastructure
- Added minimal CI dependencies and enabled tests in Claude GitHub workflow (#551)
- Added Claude Code GitHub Workflow (#543)

---

## 2026-01-15

### Added
- Automated cloud training with auto data download/upload (#532)
- CoinGecko data provider as Binance alternative (#538)
- Feature schema saving with trained ML models (#530)
- `--changed` flag to run quality checks only on modified files (#529)
- Code review agents and deployment slash commands
- Automated quality checks hook for Python files
- Side utilities and validation utility modules (#500)
- Order-type execution modeling for live and backtest (#493)

### Changed
- Consolidated backtesting and live engines into unified architecture (#527)
- Removed deprecated `src/indicators` directory (#515)
- Refactored strategies for improved code quality and maintainability (#501)
- Improved ML training and cloud module code quality (#502)
- Used shared `pnl_percent` function for engine parity (#505)

### Fixed
- Prevented race conditions in position tracking (#528)
- Addressed infrastructure code quality and safety issues (#513)
- Resolved database manager bugs and improved financial data safety (#512)
- Comprehensive position management code quality and safety improvements (#507)
- Critical issues in risk management module (#509)
- Comprehensive input validation for performance module (#508)
- Made regime regression test deterministic with dependency injection (#504)
- Used relative comparison in cache performance test (#540)

### Documentation
- Comprehensive risk management architecture documentation (#518)
- Updated docs and CLI commands for cache and migrations (#533)
- Added common PR review issues to CLAUDE.md (#499)
- Added instructions to run review agents after significant changes

---

## 2025-12-28

### Added
- Stop hook with completion detection for Claude Code Web
- PSB system analysis documentation (`docs/PSB_SYSTEM_ANALYSIS.md`)
- Automated documentation system (changelog.md, project_status.md, architecture.md)
- `/update-docs` slash command for documentation maintenance
- Shared entry utilities and validation helpers for consistent engine behavior
- Comprehensive engine parity test coverage (#487)
- Correlation sizing adjustments for runtime entries (#483)

### Changed
- Enhanced CLAUDE.md with Railway environment guidelines
- Unified backtest/live entry and partial-exit logic via shared helpers
- Refactored live entry execution to use LiveEntryHandler & LiveExecutionEngine (#482)
- Routed filled live exits through LiveExitHandler (#485)
- Completed shared engine models consolidation (#475)

### Fixed
- Fixed post-fee entry balance in live entry paths (#491)
- Aligned live engine dynamic risk handling (#490)
- Honored take-profit limit pricing (#489)
- Added missing order tracking columns to positions table migration
- Recorded live exits even when filled prices exceed deviation thresholds

### Documentation
- Updated documentation links in READMEs (#488)
- Added comprehensive backtesting engine audit report (#476)
- Added performance tracker integration execplan (#467)

---

## 2025-12-22

### Changed
- Removed outdated workflows for cursor reviews and nightly code quality

---

## 2025-12-21

### Added
- Nightly performance test workflow for CI (#438)

### Changed
- Optimized ML training pipeline with performance improvements (#439)
  - Batch processing enhancements
  - Memory efficiency improvements

### Documentation
- Clarified merge-develop command in documentation
- Updated AGENTS.md with detailed execplan storage guidelines
- Enhanced PR creation guidelines for clarity

---

## 2025-12-20

### Changed
- Refactored trading bot for better code quality (#437)
  - Code organization improvements
  - Enhanced maintainability

### Documentation
- Updated CLI command consistency and accuracy across docs
- Clarified live-health invocation across guides (#429)
- Fixed broken link in prediction README (#428)

---

## 2025-12-19

### Changed
- Refactored prediction model registry and usage (#421)
  - Improved model loading patterns
  - Enhanced registry structure

### Documentation
- Updated data pipeline and model registry docs (#416)
- Refreshed nightly documentation set (#427)
- Changed documentation scan workflow from nightly to weekly

---

## Earlier Changes

For changes prior to December 2025, see the git history:
```bash
git log --oneline --since="2025-01-01"
```

---

## Categories

- **Added**: New features
- **Changed**: Changes to existing functionality
- **Deprecated**: Features to be removed in future versions
- **Removed**: Features that have been removed
- **Fixed**: Bug fixes
- **Security**: Security vulnerability fixes
- **Documentation**: Documentation-only changes
- **Infrastructure**: CI/CD, deployment, and tooling changes
