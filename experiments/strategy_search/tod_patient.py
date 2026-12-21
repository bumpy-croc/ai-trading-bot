"""The time-of-day rule entered and left with patient resting orders
(docs/research/experiments/2026-12-01_time-of-day-patient-prereg.md).

  python experiments/strategy_search/tod_patient.py download --raw DIR
      One-minute bars for BTCUSDT and ETHUSDT perpetuals, 20:00-23:59 UTC, 2020-02..2026-10. Data only.

  python experiments/strategy_search/tod_patient.py design --raw DIR
      Bars cut at 2024-12-31. Writes results/tod_patient_design.json and tod_patient_shortlist.json.

  python experiments/strategy_search/tod_patient.py exam --raw DIR
      Runs only what the committed shortlist names, once, on 2025-01-01..2026-10-31.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import quick_checks as qc  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
RULES = {"P1": "BTCUSDT", "P2": "ETHUSDT"}
MONTHS = pd.period_range("2020-02", "2026-10", freq="M")
DESIGN = ("2020-02-01", "2024-12-31")
SPLIT = ("2022-06-30", "2022-07-01")
EXAM = ("2025-01-01", "2026-10-31")
CUTOFF = pd.Timestamp("2024-12-31 23:59:59", tz="UTC")
FIRST_HOUR = 20  # the stored window is 20:00-23:59, minute 0 = 20:00
ENTRY_FROM, ENTRY_FORCE = 30, 90  # 20:30 first resting minute; market order at the 21:30 open
EXIT_FROM, EXIT_FORCE = 180, 239  # 23:00 first resting minute; market order at the 23:59 open
REF_BUY, REF_SELL = 60, 180  # 21:00 and 23:00 opens, for comparison only
MAKER, TAKER = 0.0002, 0.0006
SHARPE = 0.7
PRIOR_CANDIDATES = 18


def _month(symbol: str, month: pd.Period) -> pd.DataFrame | None:
    url = f"{BASE}/{symbol}/1m/{symbol}-1m-{month}.zip"
    raw = None
    for i in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - fixed https host
                raw = resp.read()
            break
        except Exception:  # noqa: BLE001 - retried
            time.sleep(2 * (i + 1))
    if raw is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1, 2, 3, 4], low_memory=False)
    df = df[pd.to_numeric(df[0], errors="coerce").notna()].astype(float)  # older files have no header row
    df.columns = ["t", "open", "high", "low", "close"]
    ts = pd.to_datetime(df["t"].astype("int64"), unit="ms", utc=True)
    df = df.set_index(ts).drop(columns="t")
    return df[df.index.hour >= FIRST_HOUR]


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for symbol in RULES.values():
        with ThreadPoolExecutor(8) as ex:
            parts = list(ex.map(lambda m, s=symbol: _month(s, m), MONTHS))
        missing = [str(m) for m, p in zip(MONTHS, parts, strict=True) if p is None]
        df = pd.concat([p for p in parts if p is not None]).sort_index()
        df = df[~df.index.duplicated()]
        df.to_pickle(raw / f"{symbol}_1m_evening.pkl")
        print(symbol, len(df), df.index[0], df.index[-1], "months missing:", missing)


def simulate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per day: entry and exit prices and how they were filled."""
    minute = (df.index.hour - FIRST_HOUR) * 60 + df.index.minute
    day = df.index.normalize()
    wide = {c: df[c].groupby([day, minute]).last().unstack() for c in ("open", "high", "low", "close")}
    full = wide["close"].reindex(columns=range(240)).notna().all(axis=1)
    o, h, lo, c = (wide[k].reindex(columns=range(240))[full].to_numpy() for k in ("open", "high", "low", "close"))
    days = wide["close"].index[full]

    bids = c[:, ENTRY_FROM - 1 : ENTRY_FORCE - 1]
    hit = lo[:, ENTRY_FROM:ENTRY_FORCE] < bids
    rested_in = hit.any(axis=1)
    first = hit.argmax(axis=1)
    buy = np.where(rested_in, bids[np.arange(len(days)), first], o[:, ENTRY_FORCE])

    asks = c[:, EXIT_FROM - 1 : EXIT_FORCE - 1]
    hit = h[:, EXIT_FROM:EXIT_FORCE] > asks
    rested_out = hit.any(axis=1)
    first = hit.argmax(axis=1)
    sell = np.where(rested_out, asks[np.arange(len(days)), first], o[:, EXIT_FORCE])

    fees = np.where(rested_in, MAKER, TAKER) + np.where(rested_out, MAKER, TAKER)
    return pd.DataFrame(
        {
            "gross": sell / buy - 1.0,
            "net": sell / buy - 1.0 - fees,
            "rested_in": rested_in,
            "rested_out": rested_out,
            "entry_vs_2100_bp": (buy / o[:, REF_BUY] - 1.0) * 1e4,
            "exit_vs_2300_bp": (sell / o[:, REF_SELL] - 1.0) * 1e4,
            "clock_gross": o[:, REF_SELL] / o[:, REF_BUY] - 1.0,
        },
        index=days,
    )


def summarise(sim: pd.DataFrame, start: str, end: str) -> dict:
    s = sim.loc[qc._ts(start) : qc._ts(end, True)]
    return {
        "after_fees": qc._metrics(s["net"]),
        "before_fees": qc._metrics(s["gross"]),
        "average_gross_bp": float(s["gross"].mean() * 1e4),
        "average_net_bp": float(s["net"].mean() * 1e4),
        "clock_to_clock_gross_bp": float(s["clock_gross"].mean() * 1e4),
        "entries_filled_resting": float(s["rested_in"].mean()),
        "exits_filled_resting": float(s["rested_out"].mean()),
        "entry_vs_2100_bp": float(s["entry_vs_2100_bp"].mean()),
        "exit_vs_2300_bp": float(s["exit_vs_2300_bp"].mean()),
        "days": int(len(s)),
    }


def load(raw: Path, symbol: str, end: pd.Timestamp | None) -> pd.DataFrame:
    df = pd.read_pickle(raw / f"{symbol}_1m_evening.pkl")
    return df.loc[:end] if end is not None else df


def design(raw: Path) -> None:
    out: dict = {}
    for rule, symbol in RULES.items():
        df = load(raw, symbol, CUTOFF)
        assert df.index[-1] <= CUTOFF
        sim = simulate(df)
        whole = summarise(sim, *DESIGN)
        halves = {"first": summarise(sim, DESIGN[0], SPLIT[0]), "second": summarise(sim, SPLIT[1], DESIGN[1])}
        ok = whole["after_fees"]["sharpe"] >= SHARPE and all(v["average_net_bp"] > 0 for v in halves.values())
        out[rule] = {"symbol": symbol, "design": whole, "halves": halves, "qualifies": bool(ok)}
    short = [k for k, v in out.items() if v["qualifies"]]
    out["shortlist"] = short
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tod_patient_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "tod_patient_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    for rule in RULES:
        v = out[rule]
        d = v["design"]
        print(
            f"{rule} {v['symbol']}: net {d['average_net_bp']:.2f} bp/day, gross {d['average_gross_bp']:.2f}, "
            f"clock {d['clock_to_clock_gross_bp']:.2f}; sharpe {d['after_fees']['sharpe']:.2f} "
            f"cagr {d['after_fees']['cagr']:.1%} dd {d['after_fees']['max_dd']:.1%}; "
            f"rested in {d['entries_filled_resting']:.0%} out {d['exits_filled_resting']:.0%}; "
            f"entry vs 21:00 {d['entry_vs_2100_bp']:.1f} bp, exit vs 23:00 {d['exit_vs_2300_bp']:.1f} bp"
        )
        print("   years", {y: round(x, 3) for y, x in d["after_fees"]["years"].items()})
        for k, hv in v["halves"].items():
            print(
                f"   {k}: net {hv['average_net_bp']:.2f} bp/day gross {hv['average_gross_bp']:.2f} sharpe {hv['after_fees']['sharpe']:.2f}"
            )
        print("   qualifies", v["qualifies"])
    print("shortlist", short)


def exam(raw: Path) -> None:
    short = json.loads((RESULTS / "tod_patient_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (PRIOR_CANDIDATES + len(short)))
    out: dict = {"t_bar": bar, "candidates": {}}
    for rule in short:
        s = summarise(simulate(load(raw, RULES[rule], None)), *EXAM)
        m = s["after_fees"]
        base = m["cagr"] >= 0.10 and m["max_dd"] <= 0.20 and all(v > 0 for v in m["years"].values())
        s["verdict"] = "PASS" if base and m["t_excess"] >= bar else "PROVISIONAL" if base else "FAIL"
        out["candidates"][rule] = s
    (RESULTS / "tod_patient_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["download", "design", "exam"])
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    {"download": download, "design": design, "exam": exam}[args.mode](args.raw)


if __name__ == "__main__":
    main()
