"""Ranking coins by how Binance's futures customers are positioned
(docs/research/experiments/2026-12-01_crowd-positioning-prereg.md).

  python experiments/strategy_search/positioning.py download --raw DIR
      Binance USD-M `metrics` archive (288 five-minute readings a day) reduced to one row per
      contract per day, for every contract that was ever among the 30 most liquid. Data only.

  python experiments/strategy_search/positioning.py design --raw DIR
      Prices and positioning cut at 2024-12-31. Runs the ten candidates, applies the shortlist rule
      and writes results/positioning_design.json and positioning_shortlist.json.

  python experiments/strategy_search/positioning.py exam --raw DIR
      Runs only what the committed shortlist names, once, on 2025-01-01..2026-10-31.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod  # noqa: E402
import engine as eng  # noqa: E402

import strategies as strat  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
FIRST_DAY = "2020-09-01"
FIT = ("2020-10-12", "2023-12-31")
VAL = ("2024-01-01", "2024-12-31")
DESIGN_ALL = ("2020-10-12", "2024-12-31")
EXAM = ("2025-01-01", "2026-10-31")
DESIGN_CUTOFF = "2024-12-31"
RATIOS = {
    "A": "count_long_short_ratio",
    "TA": "count_toptrader_long_short_ratio",
    "TP": "sum_toptrader_long_short_ratio",
    "K": "sum_taker_long_short_vol_ratio",
}
MIN_DAYS = 35  # days of positioning data before a coin can be ranked
SCORES = {
    "C1": "crowd level",
    "C2": "crowd change",
    "C3": "large traders against the crowd",
    "C4": "build-up of bets",
    "C5": "aggressive buying",
}
SHORTLIST = {"fit_sharpe": 0.7, "val_sharpe": 0.3, "max_dd": 0.25, "worst_day": -0.10, "max": 2}
PRIOR_CANDIDATES = 18  # candidates the 2025-01..2026-10 window had faced before this file


# ---------------------------------------------------------------------- download


def _fetch_day(sym: str, day: str) -> list:
    url = f"{BASE}/{sym}/{sym}-metrics-{day}.zip"
    raw = None
    for i in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=40) as resp:  # noqa: S310 - fixed https host
                raw = resp.read()
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return [day, 0]
            time.sleep(1 + i)
        except Exception:  # noqa: BLE001 - network errors are retried
            time.sleep(1 + i)
    if raw is None:
        return [day, -1]
    z = zipfile.ZipFile(io.BytesIO(raw))
    rows = list(csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]))))
    if not rows:
        return [day, 0]
    out: list = [day, len(rows)]
    for col in RATIOS.values():
        v = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
        out += [sum(v) / len(v) if v else "", v[-1] if v else ""]
    out += [rows[-1].get("sum_open_interest", ""), rows[-1].get("sum_open_interest_value", "")]
    return out


HEADER = ["day", "rows"] + [f"{c}_{k}" for c in RATIOS.values() for k in ("mean", "last")] + ["oi", "oi_value"]


def spans() -> dict[str, tuple[str, str]]:
    """For each contract ever in the top 30: from 35 days before it first ranked in the top 40 to the last such day."""
    m = data_mod.build()
    rank = eng.liquidity_rank(m.close, m.qvol).loc[FIRST_DAY:]
    out = {}
    for c in rank.columns:
        if not (rank[c] <= 30).any():
            continue
        days = rank.index[rank[c] <= 40]
        first = max(pd.Timestamp(FIRST_DAY, tz="UTC"), days[0] - pd.Timedelta(days=35))
        out[c] = (first.date().isoformat(), days[-1].date().isoformat())
    return out


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    todo = spans()

    def one(sym: str) -> int:
        f = raw / f"{sym}.csv"
        have: dict[str, list] = {}
        if f.exists():
            with open(f) as fh:
                have = {r[0]: r for r in list(csv.reader(fh))[1:] if int(r[1]) >= 0}
        a, b = (dt.date.fromisoformat(x) for x in todo[sym])
        days = [(a + dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]
        missing = [d for d in days if d not in have]
        if not missing:
            return 0
        with ThreadPoolExecutor(16) as ex:
            for row in ex.map(lambda d: _fetch_day(sym, d), missing):
                have[row[0]] = row
        tmp = f.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            w.writerows(have[d] for d in days if d in have)
        tmp.rename(f)
        return len(missing)

    with ThreadPoolExecutor(6) as ex:
        n = sum(ex.map(one, list(todo)))
    failed = 0
    for sym in todo:
        with open(raw / f"{sym}.csv") as fh:
            failed += sum(1 for r in list(csv.reader(fh))[1:] if int(r[1]) < 0)
    print("contracts", len(todo), "days fetched", n, "failed", failed)


# -------------------------------------------------------------------------- data


def load_positioning(raw: Path, index: pd.DatetimeIndex, columns: pd.Index) -> dict[str, pd.DataFrame]:
    """Wide daily frames on the price panel's index: ln of each ratio (daily mean) and open interest (day end)."""
    frames = {k: pd.DataFrame(np.nan, index=index, columns=columns) for k in (*RATIOS, "OI")}
    for f in sorted(raw.glob("*.csv")):
        sym = f.stem
        if sym not in columns:
            continue
        df = pd.read_csv(f)
        df = df[df["rows"] > 0]
        if df.empty:
            continue
        days = pd.to_datetime(df["day"], utc=True)
        keep = days.isin(index).to_numpy()
        for k, col in RATIOS.items():
            v = pd.to_numeric(df[f"{col}_mean"], errors="coerce").to_numpy()
            v = np.where(v > 0, v, np.nan)
            frames[k].loc[days[keep], sym] = np.log(v[keep])
        oi = pd.to_numeric(df["oi"], errors="coerce").to_numpy()
        frames["OI"].loc[days[keep], sym] = np.where(oi > 0, oi, np.nan)[keep]
    return frames


def scores(pos: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    a = pos["A"]
    week = lambda x: x.rolling(7, min_periods=5).mean()  # noqa: E731
    seasoned = a.notna().cumsum() >= MIN_DAYS
    out = {
        "C1": week(a),
        "C2": week(a) - a.shift(7).rolling(28, min_periods=20).mean(),
        "C3": week(pos["TP"] - a),
        "C4": np.log(pos["OI"] / pos["OI"].shift(7)),
        "C5": week(pos["K"]),
    }
    return {k: v.where(seasoned) for k, v in out.items()}


def neutral(score: pd.DataFrame, liq: pd.DataFrame, univ: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Amendment 1: on each rebalance day, what is left of the score after a straight-line fit on ln(liquidity)."""
    out = pd.DataFrame(np.nan, index=score.index, columns=score.columns)
    for d in days:
        y, x = score.loc[d].where(univ.loc[d]), np.log(liq.loc[d])
        ok = (y.notna() & x.notna()).to_numpy()
        if ok.sum() >= 6:
            slope, intercept = np.polyfit(x.to_numpy()[ok], y.to_numpy()[ok], 1)
            out.loc[d] = y - (intercept + slope * x)
    return out


def candidates(m: data_mod.Market, raw: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    rank, univ = strat.prepare(m)
    sc = scores(load_positioning(raw, m.close.index, m.close.columns))
    days = eng.weekly_days(m.close.index)
    liq = eng.liquidity(m.qvol)
    sc = sc | {f"{k}n": neutral(s, liq, univ, days) for k, s in sc.items()}
    out = {}
    for k, s in sc.items():
        hi, lo = strat._quintile_legs(s, univ)
        out[f"{k}+"] = eng.on_days(strat._long_short(hi, lo), days)
        out[f"{k}-"] = eng.on_days(strat._long_short(lo, hi), days)
    return out, rank, univ, sc


def rank_correlation(m: data_mod.Market, univ: pd.DataFrame, sc: dict, start: str, end: str) -> dict:
    """Average across Mondays of the rank correlation between the score and the return over the week that follows the fill."""
    days = eng.weekly_days(m.close.index)
    fwd = m.close.shift(-8) / m.close.shift(-1) - 1.0  # Tuesday close to the next Tuesday close
    out = {}
    for k, s in sc.items():
        by_year: dict[int, list[float]] = {}
        for d in days:
            if not (pd.Timestamp(start, tz="UTC") <= d <= pd.Timestamp(end, tz="UTC") - pd.Timedelta(days=8)):
                continue
            x, y = s.loc[d].where(univ.loc[d]), fwd.loc[d]
            ok = x.notna() & y.notna()
            if ok.sum() >= 10:
                by_year.setdefault(d.year, []).append(float(x[ok].rank().corr(y[ok].rank())))
        allv = [v for vs in by_year.values() for v in vs]
        out[k] = {
            "mean": float(np.mean(allv)) if allv else None,
            "t": float(np.mean(allv) / np.std(allv, ddof=1) * np.sqrt(len(allv))) if len(allv) > 2 else None,
            "weeks": len(allv),
            "by_year": {int(y): float(np.mean(v)) for y, v in by_year.items()},
        }
    return out


def leg_ranks(targets: pd.DataFrame, rank: pd.DataFrame) -> dict:
    rows = targets.dropna(how="all")
    r = rank.reindex(rows.index)
    return {
        "long_avg_liquidity_rank": float(r.where(rows > 0).mean(axis=1).mean()),
        "short_avg_liquidity_rank": float(r.where(rows < 0).mean(axis=1).mean()),
    }


# ------------------------------------------------------------------------ stages


def first_active(res: eng.Result) -> pd.Timestamp | None:
    held = res.gross[res.gross > 0]
    return held.index[0] if len(held) else None


def design(raw: Path) -> None:
    m = data_mod.build().truncate(DESIGN_CUTOFF)
    assert m.close.index[-1] <= pd.Timestamp(DESIGN_CUTOFF, tz="UTC")
    cands, rank, univ, sc = candidates(m, raw)
    out: dict = {"candidates": {}, "rank_correlation": rank_correlation(m, univ, sc, *DESIGN_ALL)}
    qualifying = []
    for name, targets in cands.items():
        res = eng.vol_targeted(m.close, m.funding, rank, targets)
        start = first_active(res)
        if start is None:
            out["candidates"][name] = {"score": SCORES[name[:2]], "testable": False}
            continue
        day = start.date().isoformat()
        fit, val, both = (eng.metrics(res, *w) for w in ((day, FIT[1]), VAL, (day, DESIGN_ALL[1])))
        testable = fit.get("days", 0) >= 364
        size_neutral = name[2] == "n"
        ok = (
            testable
            and size_neutral
            and fit["sharpe"] >= SHORTLIST["fit_sharpe"]
            and val["sharpe"] >= SHORTLIST["val_sharpe"]
            and both["max_dd"] <= SHORTLIST["max_dd"]
            and both["worst_day"] >= SHORTLIST["worst_day"]
        )
        gross = eng.window(res.extra["unlevered"].gross_returns, day, DESIGN_ALL[1])
        out["candidates"][name] = {
            "score": SCORES[name[:2]],
            "size_neutral": size_neutral,
            "first_position": day,
            "testable": bool(testable),
            "fit": fit,
            "validation": val,
            "design": both,
            "before_costs_sharpe_unscaled": float(gross.mean() / gross.std() * np.sqrt(eng.ANN)),
            "years": {y: v for y, v in eng.yearly(res).items() if y >= start.year},
            "legs": leg_ranks(targets, rank),
            "qualifies": bool(ok),
        }
        if ok:
            qualifying.append((fit["sharpe"], name))
    short = [n for _, n in sorted(qualifying, reverse=True)[: SHORTLIST["max"]]]
    out["shortlist"] = short
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "positioning_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "positioning_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    for name, c in out["candidates"].items():
        if "fit" not in c:
            print(f"{name:5s} never held a position")
            continue
        print(
            f"{name:5s} from {c['first_position']} fit {c['fit'].get('sharpe', float('nan')):+.2f} "
            f"val {c['validation']['sharpe']:+.2f} cagr {c['design']['cagr']:+.1%} dd {c['design']['max_dd']:.1%} "
            f"worst {c['design']['worst_day']:+.1%} gross-sharpe {c['before_costs_sharpe_unscaled']:+.2f} "
            f"ranks {c['legs']['long_avg_liquidity_rank']:.1f}/{c['legs']['short_avg_liquidity_rank']:.1f} "
            f"{'' if c['testable'] else 'NOT TESTABLE '}{'QUALIFIES' if c['qualifies'] else ''}"
        )
    for k, v in out["rank_correlation"].items():
        print(
            k,
            "rank correlation",
            None if v["mean"] is None else round(v["mean"], 3),
            "t",
            v["t"] and round(v["t"], 2),
            v["weeks"],
        )
    print("shortlist", short)


def exam(raw: Path) -> None:
    short = json.loads((RESULTS / "positioning_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    m = data_mod.build()
    cands, rank, _univ, _sc = candidates(m, raw)
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (PRIOR_CANDIDATES + len(short)))
    out: dict = {"t_bar": bar, "candidates": {}}
    for name in short:
        res = eng.vol_targeted(m.close, m.funding, rank, cands[name])
        s = eng.metrics(res, *EXAM)
        r = eng.window(res.returns, *EXAM) - eng.RF_DAILY
        t = float(r.mean() / r.std() * np.sqrt(len(r)))
        years = {y: v for y, v in eng.yearly(res).items() if y in (2025, 2026)}
        base = (
            s["cagr"] >= 0.10 and s["max_dd"] <= 0.20 and all(v > 0 for v in years.values()) and s["worst_day"] >= -0.10
        )
        verdict = "PASS" if base and t >= bar else "PROVISIONAL" if base else "FAIL"
        out["candidates"][name] = {
            "exam": s,
            "t": t,
            "years": years,
            "legs": leg_ranks(cands[name], rank),
            "verdict": verdict,
        }
    (RESULTS / "positioning_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


# ------------------------------------------------- buying pressure, traded daily (last round)
# docs/research/experiments/2026-12-01_last-round-three-leads-prereg.md, Lead 2.

DAILY = {"B7": (7, 5), "B3": (3, 2), "B1": (1, 1)}  # days averaged, days required
DAILY_PRIOR = 18


def daily_candidates(m: data_mod.Market, raw: Path) -> tuple[dict, pd.DataFrame]:
    rank, univ = strat.prepare(m)
    pos = load_positioning(raw, m.close.index, m.close.columns)
    seasoned = pos["A"].notna().cumsum() >= MIN_DAYS
    liq = eng.liquidity(m.qvol)
    days = m.close.index[m.close.index >= pd.Timestamp("2021-12-01", tz="UTC")]
    out = {}
    for name, (window, need) in DAILY.items():
        score = pos["K"].rolling(window, min_periods=need).mean().where(seasoned)
        hi, lo = strat._quintile_legs(neutral(score, liq, univ, days), univ)
        out[name] = strat._long_short(hi, lo)  # a target every day
    return out, rank


def daily_design(raw: Path) -> None:
    m = data_mod.build().truncate(DESIGN_CUTOFF)
    assert m.close.index[-1] <= pd.Timestamp(DESIGN_CUTOFF, tz="UTC")
    cands, rank = daily_candidates(m, raw)
    out: dict = {"candidates": {}}
    qualifying = []
    for name, targets in cands.items():
        res = eng.vol_targeted(m.close, m.funding, rank, targets)
        day = first_active(res).date().isoformat()
        fit, val, both = (eng.metrics(res, *w) for w in ((day, FIT[1]), VAL, (day, DESIGN_ALL[1])))
        ok = (
            fit["sharpe"] >= SHORTLIST["fit_sharpe"]
            and val["sharpe"] >= SHORTLIST["val_sharpe"]
            and both["max_dd"] <= SHORTLIST["max_dd"]
            and both["worst_day"] >= SHORTLIST["worst_day"]
        )
        gross = eng.window(res.extra["unlevered"].gross_returns, day, DESIGN_ALL[1])
        out["candidates"][name] = {
            "first_position": day,
            "fit": fit,
            "validation": val,
            "design": both,
            "before_costs_sharpe_unscaled": float(gross.mean() / gross.std() * np.sqrt(eng.ANN)),
            "years": {y: v for y, v in eng.yearly(res).items() if y >= 2022},
            "qualifies": bool(ok),
        }
        if ok:
            qualifying.append((fit["sharpe"], name))
    short = [n for _, n in sorted(qualifying, reverse=True)[:1]]
    out["shortlist"] = short
    (RESULTS / "positioning_daily_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "positioning_daily_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    for name, c in out["candidates"].items():
        d = c["design"]
        print(
            f"{name} from {c['first_position']} fit {c['fit']['sharpe']:+.2f} val {c['validation']['sharpe']:+.2f} "
            f"cagr {d['cagr']:+.1%} dd {d['max_dd']:.1%} worst {d['worst_day']:+.1%} "
            f"gross-sharpe {c['before_costs_sharpe_unscaled']:+.2f} turnover {d['turnover_per_year']:.0f} "
            f"cost {d['cost_per_year']:.1%} funding {d['funding_per_year']:+.1%} {'QUALIFIES' if c['qualifies'] else ''}"
        )
        print("   years", {y: round(v, 3) for y, v in c["years"].items()})
    print("shortlist", short)


def daily_exam(raw: Path, n_run: int) -> None:
    """`n_run`: how many candidates the last-round file actually sends to the window (sets the shared bar)."""
    short = json.loads((RESULTS / "positioning_daily_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    m = data_mod.build()
    cands, rank = daily_candidates(m, raw)
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (DAILY_PRIOR + n_run))
    out: dict = {"t_bar": bar, "candidates": {}}
    for name in short:
        res = eng.vol_targeted(m.close, m.funding, rank, cands[name])
        s = eng.metrics(res, *EXAM)
        r = eng.window(res.returns, *EXAM) - eng.RF_DAILY
        t = float(r.mean() / r.std() * np.sqrt(len(r)))
        years = {y: v for y, v in eng.yearly(res).items() if y in (2025, 2026)}
        base = (
            s["cagr"] >= 0.10 and s["max_dd"] <= 0.20 and all(v > 0 for v in years.values()) and s["worst_day"] >= -0.10
        )
        out["candidates"][name] = {
            "exam": s,
            "t": t,
            "years": years,
            "verdict": "PASS" if base and t >= bar else "PROVISIONAL" if base else "FAIL",
        }
    (RESULTS / "positioning_daily_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["download", "design", "exam", "daily-design", "daily-exam"])
    ap.add_argument("--n-run", type=int, default=1, help="candidates the last round sends to the exam window")
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "daily-exam":
        daily_exam(args.raw, args.n_run)
        return
    {"download": download, "design": design, "exam": exam, "daily-design": daily_design}[args.mode](args.raw)


if __name__ == "__main__":
    main()
