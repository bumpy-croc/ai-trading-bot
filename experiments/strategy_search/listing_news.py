"""Coins that Binance announces it will delist: short them, or buy the bounce
(docs/research/experiments/2026-12-01_last-round-three-leads-prereg.md, Lead 3).

  python experiments/strategy_search/listing_news.py download --raw DIR
      Titles and release times of Binance's "Delisting" announcements. Data only.

  python experiments/strategy_search/listing_news.py run --raw DIR --n-run N
      One look at every event from 2023-01-01 to 2026-10-24, both sides. N is the number of candidates
      the last-round file sends to the 2025-26 window (it sets the shared bar). Writes results/delisting_news.json.

There is no design stage: 13 events before 2025 are too few. The rule is fixed in the prereg.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod  # noqa: E402
import engine as eng  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
LIST_URL = (
    "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query?type=1&catalogId=161&pageNo={}&pageSize=50"
)
TITLE = re.compile(r"^Binance Will Delist (.+?) on (\d{4}-\d{2}-\d{2})")
FIRST, LAST = "2023-01-01", "2026-10-24"  # entry closes
WINDOW = ("2025-01-01", "2026-10-31")  # the account's return is judged here
HOLD_DAYS = 5
MIN_LISTED_DAYS = 7
SLOT = 0.10
SIDE_COST = 0.0005 + 0.0020  # fee + slippage, each side
STOP, STOP_SLIP = 0.30, 0.02
PRIOR_CANDIDATES = 18
SIDES = {"N-": -1.0, "N+": 1.0}


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    rows, page = [], 1
    while True:
        req = urllib.request.Request(LIST_URL.format(page), headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=40) as resp:  # noqa: S310 - fixed https host
            cats = json.load(resp)["data"]["catalogs"]
        if not cats or not cats[0]["articles"]:
            break
        rows += [{"id": a["id"], "title": a["title"], "t": a["releaseDate"]} for a in cats[0]["articles"]]
        page += 1
        time.sleep(0.3)
    (raw / "delisting.json").write_text(json.dumps(rows))
    print("announcements", len(rows))


def perp_for(token: str, columns: set[str]) -> str | None:
    for c in (f"{token}USDT", f"1000{token}USDT", f"1M{token}USDT"):
        if c in columns:
            return c
    return None


def events(raw: Path, m: data_mod.Market) -> pd.DataFrame:
    """One row per coin named in a 'Binance Will Delist ...' announcement that had a live USDT perpetual."""
    cols = set(m.close.columns)
    first = m.close.apply(lambda s: s.first_valid_index())
    last = m.close.apply(lambda s: s.last_valid_index())
    out = []
    for r in json.loads((raw / "delisting.json").read_text()):
        hit = TITLE.match(r["title"])
        if not hit:
            continue
        t = pd.Timestamp(r["t"], unit="ms", tz="UTC")
        day = t.normalize()  # the daily bar that closes first after the announcement
        tokens = [x for x in re.split(r",\s*|\s+and\s+|\s*&\s*", hit.group(1)) if re.fullmatch(r"[A-Z0-9]{2,10}", x)]
        for token in tokens:
            p = perp_for(token, cols)
            if p is None or first[p] is None:
                continue
            if first[p] > day - pd.Timedelta(days=MIN_LISTED_DAYS) or last[p] <= day + pd.Timedelta(days=1):
                continue
            out.append(
                {"announcement": r["id"], "time": t, "entry": day, "token": token, "perp": p, "last_day": last[p]}
            )
    ev = pd.DataFrame(out)
    return ev[
        (ev["entry"] >= pd.Timestamp(FIRST, tz="UTC")) & (ev["entry"] <= pd.Timestamp(LAST, tz="UTC"))
    ].reset_index(drop=True)


def position(m: data_mod.Market, perp: str, entry: pd.Timestamp, exit_day: pd.Timestamp, side: float) -> dict:
    """Daily returns of one position from the close of `entry` to the close of `exit_day` (or its stop)."""
    days = m.close.index[(m.close.index > entry) & (m.close.index <= exit_day)]
    value, fund_total, rets, stopped = 1.0, 0.0, {}, False
    for d in days:
        prev = m.close.at[d - pd.Timedelta(days=1), perp]
        o, hi, lo, c = (getattr(m, k).at[d, perp] for k in ("open", "high", "low", "close"))
        if np.isnan(c) or np.isnan(prev):
            break
        f = m.funding.at[d, perp]
        f = (eng.MISSING_FUNDING_LONG if side > 0 else 0.0) if np.isnan(f) else f
        worst = (lo if side > 0 else hi) / prev - 1.0
        if value * (1.0 + side * worst) - 1.0 <= -STOP:
            gap = value * (1.0 + side * (o / prev - 1.0))
            new = min(1.0 - STOP, gap) - STOP_SLIP
            stopped = True
        else:
            new = value * (1.0 + side * (c / prev - 1.0) - side * f)
            fund_total += -side * f
        rets[d] = new / value - 1.0
        value = new
        if stopped:
            break
    return {"rets": rets, "gross": value - 1.0, "funding": fund_total, "stopped": stopped}


def run(raw: Path, n_run: int) -> None:
    m = data_mod.build()
    ev = events(raw, m)
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (PRIOR_CANDIDATES + n_run))
    out: dict = {"events": len(ev), "announcements": int(ev["announcement"].nunique()), "t_bar": bar, "sides": {}}
    out["events_by_year"] = {int(y): int(n) for y, n in ev.groupby(ev["entry"].dt.year).size().items()}
    for name, side in SIDES.items():
        rows, daily = [], []
        for e in ev.itertuples():
            exit_day = min(e.entry + pd.Timedelta(days=HOLD_DAYS), e.last_day - pd.Timedelta(days=1))
            if exit_day <= e.entry:
                continue
            pos = position(m, e.perp, e.entry, exit_day, side)
            if not pos["rets"]:
                continue
            net = pos["gross"] - 2.0 * SIDE_COST
            rows.append(
                {
                    "announcement": e.announcement,
                    "entry": e.entry.date().isoformat(),
                    "token": e.token,
                    "net": net,
                    "funding": pos["funding"],
                    "days": len(pos["rets"]),
                    "stopped": pos["stopped"],
                }
            )
            s = pd.Series(pos["rets"])
            s.iloc[0] -= SIDE_COST
            s.iloc[-1] -= SIDE_COST
            daily.append(s)
        trades = pd.DataFrame(rows)
        by_ann = trades.groupby("announcement")["net"].mean()
        t_clustered = float(by_ann.mean() / by_ann.std(ddof=1) * np.sqrt(len(by_ann)))
        frame = pd.concat(daily, axis=1).reindex(m.close.index)
        n_open = frame.notna().sum(axis=1)
        weight = np.minimum(SLOT, 1.0 / n_open.where(n_open > 0)).fillna(0.0)
        account = frame.fillna(0.0).sum(axis=1) * weight
        acct = eng.window(account, *WINDOW)
        eq = (1.0 + acct).cumprod()
        years = {int(y): float((1.0 + v).prod() - 1.0) for y, v in account.groupby(account.index.year) if y >= 2023}
        stats = {
            "cagr": float(eq.iloc[-1] ** (eng.ANN / len(acct)) - 1.0),
            "max_dd": float(-(eq / eq.cummax().clip(lower=1.0) - 1.0).min()),
            "worst_day": float(acct.min()),
        }
        base = stats["cagr"] >= 0.10 and stats["max_dd"] <= 0.20 and years[2025] > 0 and years[2026] > 0
        out["sides"][name] = {
            "trades": len(trades),
            "mean_net_per_event": float(trades["net"].mean()),
            "median_net_per_event": float(trades["net"].median()),
            "share_positive": float((trades["net"] > 0).mean()),
            "mean_funding_per_event": float(trades["funding"].mean()),
            "stopped": int(trades["stopped"].sum()),
            "t_clustered": t_clustered,
            "worst_event": float(trades["net"].min()),
            "best_event": float(trades["net"].max()),
            "mean_by_year": {y: float(v) for y, v in trades.groupby(trades["entry"].str[:4])["net"].mean().items()},
            "account_2025_26": stats,
            "account_years": years,
            "verdict": "PASS" if base and t_clustered >= bar else "PROVISIONAL" if base else "FAIL",
            "trade_list": rows,
        }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "delisting_news.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    slim = {
        k: ({a: b for a, b in v.items() if a != "trade_list"} if isinstance(v, dict) else v)
        for k, v in out["sides"].items()
    }
    print(json.dumps({**{k: v for k, v in out.items() if k != "sides"}, "sides": slim}, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["download", "run"])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--n-run", type=int, default=2)
    args = ap.parse_args()
    if args.mode == "download":
        download(args.raw)
    else:
        run(args.raw, args.n_run)


if __name__ == "__main__":
    main()
