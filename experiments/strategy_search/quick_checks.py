"""Time of day, and mood gauges for timing Bitcoin
(docs/research/experiments/2026-12-01_time-of-day-and-mood-prereg.md).

  python experiments/strategy_search/quick_checks.py design --raw DIR
      Hourly bars and gauges cut at 2024-12-31. Writes results/quick_design.json and quick_shortlist.json.
      DIR caches the three downloaded gauge series.

  python experiments/strategy_search/quick_checks.py exam --raw DIR
      Runs only what the committed shortlist names, once, on 2025-01-01..2026-10-31.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as data_mod  # noqa: E402
import engine as eng  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
HOURLY_DIR = data_mod.DATA_DIR / "hourly"
CUTOFF = pd.Timestamp("2024-12-31 23:59:59", tz="UTC")
HOUR_DESIGN = ("2020-01-01", "2024-12-31")
HOUR_SPLIT = "2022-06-30"
MOOD_DESIGN = ("2018-03-01", "2024-12-31")
EXAM = ("2025-01-01", "2026-10-31")
HOUR_RULES = {"H1": "BTCUSDT", "H2": "ETHUSDT"}
BUY_HOUR, SELL_HOUR = 21, 23
COST_TAKER, COST_MAKER = 0.0012, 0.0004  # round trip
SWITCH_COST = 0.0010
FEAR, GREED = 25, 75
STABLE_LOOKBACK = 30
LOW_Q, HIGH_Q = 0.20, 0.80
MIN_SWITCHES, SHARPE_EDGE, MAX_FALL = 8, 0.2, 0.50
HOUR_SHARPE = 0.7
PRIOR_CANDIDATES = 18


def _ts(day: str, end: bool = False) -> pd.Timestamp:
    t = pd.Timestamp(day, tz="UTC")
    return t + pd.Timedelta(hours=23, minutes=59) if end else t


def _metrics(r: pd.Series) -> dict:
    """Daily returns -> the figures used throughout the programme (Sharpe in excess of idle dollars)."""
    eq = (1.0 + r).cumprod()
    sd = r.std()
    ex = r - eng.RF_DAILY
    return {
        "cagr": float(eq.iloc[-1] ** (eng.ANN / len(r)) - 1.0) if eq.iloc[-1] > 0 else -1.0,
        "sharpe": float(ex.mean() / sd * np.sqrt(eng.ANN)) if sd > 0 else 0.0,
        "sharpe_rf0": float(r.mean() / sd * np.sqrt(eng.ANN)) if sd > 0 else 0.0,
        "t_excess": float(ex.mean() / sd * np.sqrt(len(r))) if sd > 0 else 0.0,
        "max_dd": float(-(eq / eq.cummax().clip(lower=1.0) - 1.0).min()),
        "days": int(len(r)),
        "years": {int(y): float((1.0 + v).prod() - 1.0) for y, v in r.groupby(r.index.year)},
    }


# ------------------------------------------------------------------- time of day


def load_hourly(symbol: str, end: pd.Timestamp | None) -> pd.DataFrame:
    df = pd.read_pickle(HOURLY_DIR / f"{symbol}.pkl")
    return df.loc[:end] if end is not None else df


def hour_table(df: pd.DataFrame, start: str, end: str) -> dict:
    d = df.loc[_ts(start) : _ts(end, True)]
    r = d["close"] / d["open"] - 1.0
    out = {}
    for h, v in r.groupby(r.index.hour):
        out[int(h)] = {"mean_bp": float(v.mean() * 1e4), "t": float(v.mean() / v.std() * np.sqrt(len(v)))}
    return out


def hour_rule(df: pd.DataFrame, cost: float) -> pd.Series:
    """Daily return of buying at the open of the 21:00 bar and selling at the close of the 22:00 bar."""
    buy = df["open"][df.index.hour == BUY_HOUR]
    sell = df["close"][df.index.hour == SELL_HOUR - 1]
    buy.index, sell.index = buy.index.normalize(), sell.index.normalize()
    return (sell / buy - 1.0 - cost).dropna()


def hours_design() -> dict:
    out: dict = {}
    for rule, symbol in HOUR_RULES.items():
        df = load_hourly(symbol, CUTOFF)
        assert df.index[-1] <= CUTOFF
        halves = {"first": (HOUR_DESIGN[0], HOUR_SPLIT), "second": ("2022-07-01", HOUR_DESIGN[1])}
        tables = {k: hour_table(df, *w) for k, w in halves.items()} | {"all": hour_table(df, *HOUR_DESIGN)}
        net, cheap, gross = hour_rule(df, COST_TAKER), hour_rule(df, COST_MAKER), hour_rule(df, 0.0)
        half_net = {k: float(net.loc[_ts(a) : _ts(b, True)].sum()) for k, (a, b) in halves.items()}
        m = _metrics(net)
        out[rule] = {
            "symbol": symbol,
            "first_bar": str(df.index[0]),
            "hours": tables,
            "hours_beyond_2": {k: sum(abs(v["t"]) > 2 for v in t.values()) for k, t in tables.items()},
            "before_costs": _metrics(gross),
            "average_gross_bp_a_day": float(gross.mean() * 1e4),
            "after_12bp": m,
            "after_4bp": _metrics(cheap),
            "half_sum_after_12bp": half_net,
            "qualifies": bool(m["sharpe"] >= HOUR_SHARPE and all(v > 0 for v in half_net.values())),
        }
    return out


# ------------------------------------------------------------------ mood gauges


def _get(url: str) -> dict | list:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https hosts
        return json.load(resp)


def fetch_gauges(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    if not (raw / "fng.json").exists():
        (raw / "fng.json").write_text(json.dumps(_get("https://api.alternative.me/fng/?limit=0&format=json")))
    if not (raw / "stables.json").exists():
        (raw / "stables.json").write_text(json.dumps(_get("https://stablecoins.llama.fi/stablecoincharts/all")))
    if not (raw / "coinmetrics.json").exists():
        rows, url = [], (
            "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets=btc"
            "&metrics=PriceUSD,CapMVRVCur&frequency=1d&start_time=2011-01-01&page_size=10000&paging_from=start"
        )
        while url:
            page = _get(url)
            rows += page["data"]
            url = page.get("next_page_url")
        (raw / "coinmetrics.json").write_text(json.dumps(rows))


def load_gauges(raw: Path, end: pd.Timestamp | None) -> pd.DataFrame:
    cm = pd.DataFrame(json.loads((raw / "coinmetrics.json").read_text()))
    cm.index = pd.to_datetime(cm["time"], utc=True).dt.normalize()
    df = pd.DataFrame({"price": pd.to_numeric(cm["PriceUSD"]), "mvrv": pd.to_numeric(cm["CapMVRVCur"])})
    fng = json.loads((raw / "fng.json").read_text())["data"]
    f = pd.Series({pd.Timestamp(int(x["timestamp"]), unit="s", tz="UTC").normalize(): float(x["value"]) for x in fng})
    st = json.loads((raw / "stables.json").read_text())
    s = pd.Series(
        {
            pd.Timestamp(int(x["date"]), unit="s", tz="UTC").normalize(): float(x["totalCirculatingUSD"]["peggedUSD"])
            for x in st
            if x.get("totalCirculatingUSD", {}).get("peggedUSD")
        }
    )
    df["fng"], df["stables"] = f[~f.index.duplicated()], s[~s.index.duplicated()]
    df = df.sort_index()
    return df.loc[:end] if end is not None else df


def _state_machine(enter: pd.Series, leave: pd.Series) -> pd.Series:
    pos, out = 0.0, []
    for e, x in zip(enter.to_numpy(), leave.to_numpy(), strict=True):
        if pos == 0.0 and e:
            pos = 1.0
        elif pos == 1.0 and x:
            pos = 0.0
        out.append(pos)
    return pd.Series(out, index=enter.index)


def mood_positions(df: pd.DataFrame) -> dict[str, pd.Series]:
    mv = df["mvrv"]
    low, high = mv.expanding(min_periods=365).quantile(LOW_Q), mv.expanding(min_periods=365).quantile(HIGH_Q)
    return {
        "G1": _state_machine(df["fng"] <= FEAR, df["fng"] >= GREED),
        "G2": (df["stables"] > df["stables"].shift(STABLE_LOOKBACK)).astype(float),
        "G3": _state_machine(mv < low, mv > high),
        "hold": pd.Series(1.0, index=df.index),
    }


def mood_returns(df: pd.DataFrame, pos: pd.Series) -> tuple[pd.Series, pd.Series]:
    """A reading stamped day t sets the position held from the price stamped t+2 to the price stamped t+3."""
    held = pos.shift(2).fillna(0.0)
    btc = df["price"].shift(-1) / df["price"] - 1.0
    switch = held.diff().abs().fillna(0.0)
    r = held * btc + (1.0 - held) * eng.RF_DAILY - switch * SWITCH_COST
    return r.dropna(), ((held.diff() > 0).astype(int))


def mood_design(raw: Path) -> dict:
    df = load_gauges(raw, CUTOFF)
    assert df.index[-1] <= CUTOFF
    out: dict = {}
    window = slice(_ts(MOOD_DESIGN[0]), _ts(MOOD_DESIGN[1], True))
    results = {}
    for k, pos in mood_positions(df).items():
        r, entries = mood_returns(df, pos)
        r = r.loc[window].iloc[:-1]  # the last day needs the next day's price
        results[k] = _metrics(r) | {
            "switches_into_bitcoin": int(entries.loc[window].sum()),
            "share_of_days_in_bitcoin": float(pos.shift(2).loc[window].mean()),
        }
    hold = results["hold"]
    for k, m in results.items():
        if k != "hold":
            m["qualifies"] = bool(
                m["switches_into_bitcoin"] >= MIN_SWITCHES
                and m["sharpe"] >= hold["sharpe"] + SHARPE_EDGE
                and m["max_dd"] <= MAX_FALL
            )
        out[k] = m
    return out


# ------------------------------------------------------------------------ stages


def design(raw: Path) -> None:
    fetch_gauges(raw)
    out = {"time_of_day": hours_design(), "mood": mood_design(raw)}
    hours = sorted(
        ((v["after_12bp"]["sharpe"], k) for k, v in out["time_of_day"].items() if v["qualifies"]), reverse=True
    )
    mood = sorted(((v["sharpe"], k) for k, v in out["mood"].items() if v.get("qualifies")), reverse=True)
    short = [k for _, k in hours[:2]] + [k for _, k in mood[:2]]
    out["shortlist"] = short
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "quick_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "quick_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    for k, v in out["time_of_day"].items():
        print(
            k,
            v["symbol"],
            "gross bp/day %.2f" % v["average_gross_bp_a_day"],
            "gross sharpe %.2f" % v["before_costs"]["sharpe_rf0"],
        )
        print("   after 12bp: sharpe %.2f cagr %.1f%%" % (v["after_12bp"]["sharpe"], 100 * v["after_12bp"]["cagr"]))
        print("   after 4bp: sharpe %.2f cagr %.1f%%" % (v["after_4bp"]["sharpe"], 100 * v["after_4bp"]["cagr"]))
        print("   halves", v["half_sum_after_12bp"], "hours beyond 2:", v["hours_beyond_2"], v["qualifies"])
        print(
            "   by hour (all):", {h: (round(x["mean_bp"], 1), round(x["t"], 1)) for h, x in v["hours"]["all"].items()}
        )
    for k, v in out["mood"].items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a != "years"})
        print("   ", {y: round(x, 2) for y, x in v["years"].items()})
    print("shortlist", short)


def exam(raw: Path) -> None:
    short = json.loads((RESULTS / "quick_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (PRIOR_CANDIDATES + len(short)))
    out: dict = {"t_bar": bar, "candidates": {}}
    window = slice(_ts(EXAM[0]), _ts(EXAM[1], True))
    for k in short:
        if k in HOUR_RULES:
            r = hour_rule(load_hourly(HOUR_RULES[k], None), COST_TAKER).loc[window]
        else:
            df = load_gauges(raw, None)
            r = mood_returns(df, mood_positions(df)[k])[0].loc[window]
        m = _metrics(r)
        base = m["cagr"] >= 0.10 and m["max_dd"] <= 0.20 and all(v > 0 for v in m["years"].values())
        m["verdict"] = "PASS" if base and m["t_excess"] >= bar else "PROVISIONAL" if base else "FAIL"
        out["candidates"][k] = m
    (RESULTS / "quick_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["design", "exam"])
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    {"design": design, "exam": exam}[args.mode](args.raw)


if __name__ == "__main__":
    main()
