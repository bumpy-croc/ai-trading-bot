"""Time-of-day rules costed for a venue that charges retail accounts no fee
(docs/research/experiments/2026-12-01_zero-fee-time-of-day-prereg.md).

  python experiments/strategy_search/zero_fee.py design
      Hourly bars cut at 2024-12-31. Writes results/zero_fee_design.json and zero_fee_shortlist.json.

  python experiments/strategy_search/zero_fee.py exam
      Runs only what the committed shortlist names, once, on 2025-01-01..2026-10-31.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod  # noqa: E402
import quick_checks as qc  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
CUTOFF = pd.Timestamp("2024-12-31 23:59:59", tz="UTC")
DESIGN = ("2020-02-01", "2024-12-31")
SPLIT = ("2022-06-30", "2022-07-01")
EXAM = ("2025-01-01", "2026-10-31")
BUY_HOUR, SELL_HOUR = 21, 23
SESSION = (10, 16)  # New York local hours, Monday to Friday
COST = 0.0001  # per unit traded; no fee
COST_SENSITIVITY = (0.00005, 0.0002)
SHARPE = 0.7
PRIOR_CANDIDATES = 21
CLOCK = {"ZB": "BTCUSDT", "ZE": "ETHUSDT"}


def load(symbol: str, end: pd.Timestamp | None, funding: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_pickle(qc.HOURLY_DIR / f"{symbol}.pkl")
    f = funding[symbol].fillna(0.0)
    if end is not None:
        df, f = df.loc[:end], f.loc[:end]
    return df, f


def clock_rule(df: pd.DataFrame, funding: pd.Series, cost: float) -> pd.DataFrame:
    """Buy at the 21:00 open, sell at the 23:00 open. One row per day: gross and net return."""
    buy = df["open"][df.index.hour == BUY_HOUR]
    sell = df["open"][df.index.hour == SELL_HOUR]
    buy.index, sell.index = buy.index.normalize(), sell.index.normalize()
    gross = (sell / buy - 1.0).dropna()
    held = (SELL_HOUR - BUY_HOUR) / 24.0
    net = gross - 2.0 * cost - funding.reindex(gross.index).fillna(0.0) * held
    return pd.DataFrame({"gross": gross, "net": net})


def night_rule(df: pd.DataFrame, funding: pd.Series, cost: float) -> pd.DataFrame:
    """Long outside the New York session, short inside it. One row per UTC day."""
    local = df.index.tz_convert("America/New_York")
    inside = (local.weekday < 5) & (local.hour >= SESSION[0]) & (local.hour < SESSION[1])
    pos = pd.Series(np.where(inside, -1.0, 1.0), index=df.index)
    r = df["close"] / df["open"] - 1.0
    traded = pos.diff().abs().fillna(1.0)
    day = df.index.normalize()
    f_hour = funding.reindex(day).fillna(0.0).to_numpy() / 24.0
    gross_h = pos * r
    net_h = gross_h - traded * cost - pos.to_numpy() * f_hour
    gross = (1.0 + gross_h).groupby(day).prod() - 1.0
    net = (1.0 + net_h).groupby(day).prod() - 1.0
    return pd.DataFrame({"gross": gross, "net": net})


def candidates(end: pd.Timestamp | None, cost: float) -> dict[str, pd.DataFrame]:
    funding = data_mod.build().funding
    out = {}
    for rule, symbol in CLOCK.items():
        out[rule] = clock_rule(*load(symbol, end, funding), cost)
    out["ZX"] = ((out["ZB"] + out["ZE"]) / 2.0).dropna()
    out["ZN"] = night_rule(*load("BTCUSDT", end, funding), cost)
    return out


def summarise(sim: pd.DataFrame, start: str, end: str) -> dict:
    s = sim.loc[qc._ts(start) : qc._ts(end, True)]
    m = qc._metrics(s["net"])
    m["annual_vol"] = float(s["net"].std() * np.sqrt(365))
    m["average_gross_bp"] = float(s["gross"].mean() * 1e4)
    m["average_net_bp"] = float(s["net"].mean() * 1e4)
    m["worst_day"] = float(s["net"].min())
    return m


def design() -> None:
    base = candidates(CUTOFF, COST)
    sens = {c: candidates(CUTOFF, c) for c in COST_SENSITIVITY}
    out: dict = {"cost_per_side": COST, "candidates": {}}
    for rule, sim in base.items():
        assert sim.index[-1] <= CUTOFF
        whole = summarise(sim, *DESIGN)
        halves = {"first": summarise(sim, DESIGN[0], SPLIT[0]), "second": summarise(sim, SPLIT[1], DESIGN[1])}
        ok = whole["sharpe"] >= SHARPE and all(h["average_net_bp"] > 0 for h in halves.values())
        out["candidates"][rule] = {
            "design": whole,
            "halves": halves,
            "at_other_costs": {f"{c * 1e4:g}bp": summarise(sens[c][rule], *DESIGN) for c in COST_SENSITIVITY},
            "qualifies": bool(ok),
        }
    clock = [r for r in ("ZB", "ZE", "ZX") if out["candidates"][r]["qualifies"]]
    short = sorted(clock, key=lambda r: -out["candidates"][r]["design"]["sharpe"])[:1]
    if out["candidates"]["ZN"]["qualifies"]:
        short.append("ZN")
    out["shortlist"] = short
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "zero_fee_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "zero_fee_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    for rule, v in out["candidates"].items():
        d = v["design"]
        print(
            f"{rule}: gross {d['average_gross_bp']:.2f} bp/day net {d['average_net_bp']:.2f}; cagr {d['cagr']:.1%} "
            f"vol {d['annual_vol']:.1%} sharpe {d['sharpe']:.2f} dd {d['max_dd']:.1%} worst day {d['worst_day']:.1%}; "
            f"halves net {v['halves']['first']['average_net_bp']:.2f} / {v['halves']['second']['average_net_bp']:.2f} "
            f"(sharpe {v['halves']['first']['sharpe']:.2f} / {v['halves']['second']['sharpe']:.2f}); "
            f"qualifies {v['qualifies']}"
        )
        print("   years", {y: round(x, 3) for y, x in d["years"].items()})
        print(
            "   other costs", {k: (round(x["cagr"], 3), round(x["sharpe"], 2)) for k, x in v["at_other_costs"].items()}
        )
    print("shortlist", short)


def exam() -> None:
    short = json.loads((RESULTS / "zero_fee_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (PRIOR_CANDIDATES + len(short)))
    base = candidates(None, COST)
    sens = {c: candidates(None, c) for c in COST_SENSITIVITY}
    out: dict = {"t_bar": bar, "cost_per_side": COST, "candidates": {}}
    for rule in short:
        m = summarise(base[rule], *EXAM)
        ok = m["cagr"] >= 0.10 and m["max_dd"] <= 0.20 and all(v > 0 for v in m["years"].values())
        m["verdict"] = "PASS" if ok and m["t_excess"] >= bar else "PROVISIONAL" if ok else "FAIL"
        m["at_other_costs"] = {f"{c * 1e4:g}bp": summarise(sens[c][rule], *EXAM) for c in COST_SENSITIVITY}
        out["candidates"][rule] = m
    (RESULTS / "zero_fee_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["design", "exam"])
    args = ap.parse_args()
    {"design": design, "exam": exam}[args.mode]()


if __name__ == "__main__":
    main()
