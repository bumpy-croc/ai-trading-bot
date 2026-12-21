"""Selling one-week options on BTC and ETH at prices that actually traded on Deribit
(docs/research/experiments/2026-12-01_option-selling-prereg.md).

  python experiments/strategy_search/options.py download --raw DIR
      Every Deribit option trade for BTC and ETH between 08:05 and 10:05 UTC on each Friday from
      2019-12-27 to 2026-11-27, and the daily 08:00 UTC delivery prices. Data only.

  python experiments/strategy_search/options.py design --raw DIR
      Entries 2020-01-03..2024-12-20 only. Writes results/options_design.json and options_shortlist.json.

  python experiments/strategy_search/options.py exam --raw DIR
      Runs only what the committed shortlist names, once, on entries 2025-01-03..2026-10-23, with the
      size fixed in the design file. Writes results/options_exam.json.

Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics as st
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
HISTORY = "https://history.deribit.com/api/v2/public/"
LIVE = "https://www.deribit.com/api/v2/public/"
COINS = ("BTC", "ETH")
FIRST_FRIDAY, LAST_FRIDAY = dt.date(2019, 12, 27), dt.date(2026, 11, 27)
DESIGN = (dt.date(2020, 1, 3), dt.date(2024, 12, 20))
EXAM = (dt.date(2025, 1, 3), dt.date(2026, 10, 23))
AFTER = (dt.date(2026, 10, 30), dt.date(2026, 11, 20))  # reported, decides nothing

ATM_BAND, ATM_BAND_WIDE, ATM_MIN = 0.03, 0.05, 5
WING_BAND, WING_BAND_WIDE, WING_MIN = 0.02, 0.04, 3
ATM_HAIRCUT = {"BTC": 1.5, "ETH": 2.5}  # volatility points taken off when no taker-sell prices exist
WING_HAIRCUT = {"BTC": 2.5, "ETH": 4.0}
FEE, FEE_CAP = 0.0003, 0.125  # of the underlying per option, capped as a share of the option's price
SETTLE_FEE = 0.00015
HEDGE_COST = 0.0005  # of the amount traded
TARGET_VOL, MAX_L = 0.15, 1.0
SHORTLIST_SHARPE, SHORTLIST_YEARS, SHORTLIST_MAX = 0.5, 4, 2
PRIOR_CANDIDATES = 18  # candidates the 2025-01..2026-10 window had faced before this file
STRUCTURES = {"O1": "straddle held", "O2": "straddle hedged daily", "O3": "strangle held"}
WEEKS = 52.0
YEAR_SECONDS = 365.0 * 86400.0


# ---------------------------------------------------------------------- download


def _get(url: str, tries: int = 5) -> dict:
    err: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https hosts
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001 - retried, then re-raised
            err = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"failed after {tries} tries: {url}") from err


def fridays(first: dt.date, last: dt.date) -> list[dt.date]:
    out, d = [], first
    while d <= last:
        out.append(d)
        d += dt.timedelta(days=7)
    return out


def _download_one(raw: Path, coin: str, day: dt.date) -> int:
    f = raw / f"trades_{coin}_{day.isoformat()}.json"
    if f.exists():
        return 0
    t0 = int(dt.datetime(day.year, day.month, day.day, 8, 5, tzinfo=dt.UTC).timestamp() * 1000)
    t1 = t0 + 2 * 3600 * 1000
    rows, start = [], t0
    for _ in range(12):
        url = (
            f"{HISTORY}get_last_trades_by_currency_and_time?currency={coin}&kind=option"
            f"&start_timestamp={start}&end_timestamp={t1}&count=1000&sorting=asc"
        )
        res = _get(url)["result"]
        trades = res["trades"]
        rows += [
            [
                x["timestamp"],
                x["instrument_name"],
                x.get("iv"),
                x.get("mark_price"),
                x["price"],
                x["index_price"],
                x["direction"],
                x["amount"],
                x["trade_id"],
            ]
            for x in trades
        ]
        if not res.get("has_more") or not trades:
            break
        start = trades[-1]["timestamp"] + 1
    seen, uniq = set(), []
    for x in rows:
        if x[8] not in seen:
            seen.add(x[8])
            uniq.append(x)
    f.write_text(json.dumps(uniq))
    return len(uniq)


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [(c, d) for c in COINS for d in fridays(FIRST_FRIDAY, LAST_FRIDAY)]
    with ThreadPoolExecutor(6) as ex:
        n = sum(ex.map(lambda j: _download_one(raw, *j), jobs))
    print("new trades", n, "files", len(jobs))
    for coin in COINS:
        idx, data, off = f"{coin.lower()}_usd", [], 0
        while True:
            res = _get(f"{LIVE}get_delivery_prices?index_name={idx}&offset={off}&count=1000")["result"]
            data += res["data"]
            off += len(res["data"])  # the API returns fewer rows than asked for
            if not res["data"] or off >= res["records_total"]:
                break
        (raw / f"delivery_{idx}.json").write_text(json.dumps(data))
        print(idx, len(data))


# ----------------------------------------------------------------------- pricing


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black(f: float, k: float, vol: float, t: float) -> tuple[float, float, float]:
    """Call price, put price and call delta (zero interest)."""
    if t <= 0 or vol <= 0:
        return max(f - k, 0.0), max(k - f, 0.0), 1.0 if f > k else 0.0
    sd = vol * math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    call = f * _ncdf(d1) - k * _ncdf(d2)
    put = k * _ncdf(-d2) - f * _ncdf(-d1)
    return call, put, _ncdf(d1)


def _fee(price: float, underlying: float, rate: float) -> float:
    return min(rate * underlying, FEE_CAP * price)


# ------------------------------------------------------------------------- weeks


def _parse(name: str) -> tuple[dt.date, float, str] | None:
    parts = name.split("-")
    if len(parts) != 4:
        return None
    try:
        expiry = dt.datetime.strptime(parts[1], "%d%b%y").date()
        return expiry, float(parts[2]), parts[3]
    except ValueError:
        return None


def _median_vol(trades: list[dict], target, band: float, sells_only: bool) -> list[float]:
    out = []
    for x in trades:
        ref = x["index"] if target is None else target
        if abs(x["strike"] / ref - 1.0) <= band and (x["sell"] or not sells_only):
            out.append(x["iv"])
    return out


def load_delivery(raw: Path, coin: str) -> dict[dt.date, float]:
    rows = json.loads((raw / f"delivery_{coin.lower()}_usd.json").read_text())
    return {dt.date.fromisoformat(r["date"]): float(r["delivery_price"]) for r in rows}


def build_week(
    raw: Path, coin: str, day: dt.date, delivery: dict[dt.date, float], expiry: dt.date | None = None
) -> dict:
    """Everything the three structures need for one entry Friday, or a record of why it was skipped."""
    expiry = expiry or day + dt.timedelta(days=7)
    f = raw / f"trades_{coin}_{day.isoformat()}.json"
    if not f.exists():
        raise FileNotFoundError(f)
    trades = []
    for ts, name, iv, _mark, _price, index, direction, _amount, _tid in json.loads(f.read_text()):
        parsed = _parse(name)
        if parsed is None or parsed[0] != expiry or not iv or iv <= 0 or not index:
            continue
        trades.append(
            {"ts": ts, "strike": parsed[1], "iv": float(iv), "index": float(index), "sell": direction == "sell"}
        )
    out: dict = {"coin": coin, "entry": day.isoformat(), "expiry": expiry.isoformat(), "trades": len(trades)}
    if expiry not in delivery:
        return out | {"skipped": "no settlement price"}

    band, source = ATM_BAND, "taker sells"
    used = [x for x in trades if abs(x["strike"] / x["index"] - 1.0) <= band and x["sell"]]
    haircut = 0.0
    if len(used) < ATM_MIN:
        source, haircut = "all trades less haircut", ATM_HAIRCUT[coin]
        used = [x for x in trades if abs(x["strike"] / x["index"] - 1.0) <= band]
        if len(used) < ATM_MIN:
            band, source = ATM_BAND_WIDE, "all trades, wide band, less haircut"
            used = [x for x in trades if abs(x["strike"] / x["index"] - 1.0) <= band]
            if len(used) < ATM_MIN:
                return out | {"skipped": "too few trades near the money"}
    atm = (st.median(x["iv"] for x in used) - haircut) / 100.0
    s0 = st.median(x["index"] for x in used)
    t_entry = st.median(x["ts"] for x in used) / 1000.0
    t_expiry = dt.datetime(expiry.year, expiry.month, expiry.day, 8, tzinfo=dt.UTC).timestamp()
    t = (t_expiry - t_entry) / YEAR_SECONDS
    if atm <= 0 or t <= 0:
        return out | {"skipped": "bad volatility or time"}

    sd = atm * math.sqrt(t)
    wings = {}
    for side, k in (("put", s0 * math.exp(-sd)), ("call", s0 * math.exp(sd))):
        vols = _median_vol(trades, k, WING_BAND, sells_only=True)
        if len(vols) >= WING_MIN:
            wings[side] = (k, st.median(vols) / 100.0, "taker sells")
            continue
        vols = _median_vol(trades, k, WING_BAND_WIDE, sells_only=False)
        if len(vols) >= WING_MIN:
            wings[side] = (k, (st.median(vols) - WING_HAIRCUT[coin]) / 100.0, "all trades less haircut")
        else:
            wings[side] = (k, atm, "at-the-money volatility")

    path = [delivery.get(day + dt.timedelta(days=i)) for i in range(1, (expiry - day).days + 1)]  # daily, to settlement
    return out | {
        "s0": s0,
        "t": t,
        "atm_vol": atm,
        "atm_source": source,
        "atm_trades": len(used),
        "put_k": wings["put"][0],
        "put_vol": wings["put"][1],
        "put_source": wings["put"][2],
        "call_k": wings["call"][0],
        "call_vol": wings["call"][1],
        "call_source": wings["call"][2],
        "path": path,
        "settle": path[-1],
    }


def week_returns(w: dict) -> dict[str, float]:
    """Return of each structure on one unit of notional, after fees."""
    s0, t, vol, st_ = w["s0"], w["t"], w["atm_vol"], w["settle"]
    call, put, delta_call = black(s0, s0, vol, t)
    fees = _fee(call, s0, FEE) + _fee(put, s0, FEE)
    pay_call, pay_put = max(st_ - s0, 0.0), max(s0 - st_, 0.0)
    fees += _fee(pay_call, st_, SETTLE_FEE) + _fee(pay_put, st_, SETTLE_FEE)
    o1 = (call + put - pay_call - pay_put - fees) / s0

    # O2: hedge the short straddle with the future, at entry and at each 08:00 settlement before expiry
    hedge = 2.0 * delta_call - 1.0  # units of future held against the short straddle
    cost = HEDGE_COST * abs(hedge) * s0
    pnl, last = 0.0, s0
    for i, price in enumerate(w["path"]):
        if price is None:
            continue
        pnl += hedge * (price - last)
        last = price
        if i == len(w["path"]) - 1:
            cost += HEDGE_COST * abs(hedge) * price
            break
        remaining = (len(w["path"]) - 1 - i) / 365.0  # path[-1] is the settlement itself
        new = 2.0 * black(price, s0, vol, remaining)[2] - 1.0
        cost += HEDGE_COST * abs(new - hedge) * price
        hedge = new
    o2 = (call + put - pay_call - pay_put - fees + pnl - cost) / s0

    kc, kp = w["call_k"], w["put_k"]
    wc = black(s0, kc, w["call_vol"], t)[0]
    wp = black(s0, kp, w["put_vol"], t)[1]
    pc, pp = max(st_ - kc, 0.0), max(kp - st_, 0.0)
    wfees = _fee(wc, s0, FEE) + _fee(wp, s0, FEE) + _fee(pc, st_, SETTLE_FEE) + _fee(pp, st_, SETTLE_FEE)
    o3 = (wc + wp - pc - pp - wfees) / s0
    return {"O1": o1, "O2": o2, "O3": o3, "straddle_premium": (call + put) / s0, "strangle_premium": (wc + wp) / s0}


# ------------------------------------------------------------------------- stats


def stats(returns: list[tuple[dt.date, float]], periods: float = WEEKS) -> dict:
    r = [x for _, x in returns]
    n = len(r)
    if n < 3:
        return {"weeks": n}
    mean, sd = st.fmean(r), st.stdev(r)
    equity, peak, dd = 1.0, 1.0, 0.0
    for x in r:
        equity *= 1.0 + x
        peak = max(peak, equity)
        dd = max(dd, 1.0 - equity / peak)
    years: dict[str, float] = {}
    for d, x in returns:
        years[str(d.year)] = (1.0 + years.get(str(d.year), 0.0)) * (1.0 + x) - 1.0
    return {
        "weeks": n,
        "annual_return": equity ** (periods / n) - 1.0 if equity > 0 else -1.0,
        "annual_vol": sd * math.sqrt(periods),
        "sharpe": mean / sd * math.sqrt(periods) if sd > 0 else 0.0,
        "t": mean / sd * math.sqrt(n) if sd > 0 else 0.0,
        "largest_fall": dd,
        "worst_week": min(r),
        "losing_weeks": sum(x < 0 for x in r) / n,
        "years": years,
    }


def run(raw: Path, span: tuple[dt.date, dt.date]) -> dict:
    """Weekly records and per-unit-notional returns for each coin and each book over a span of entries."""
    weeks: dict[str, list[dict]] = {}
    for coin in COINS:
        delivery = load_delivery(raw, coin)
        rows = []
        for day in fridays(*span):
            w = build_week(raw, coin, day, delivery)
            if "skipped" not in w:
                w["returns"] = week_returns(w)
                adverse = [abs(p / w["s0"] - 1.0) for p in w["path"] if p]
                w["largest_daily_gap"] = max(adverse) if adverse else None
            rows.append(w)
        weeks[coin] = rows
    books: dict[str, list[tuple[dt.date, float]]] = {k: [] for k in STRUCTURES}
    coins: dict[str, dict[str, list[tuple[dt.date, float]]]] = {c: {k: [] for k in STRUCTURES} for c in COINS}
    for i, day in enumerate(fridays(*span)):
        for k in STRUCTURES:
            total = 0.0
            for coin in COINS:
                w = weeks[coin][i]
                if "returns" in w:
                    total += 0.5 * w["returns"][k]
                    coins[coin][k].append((day, w["returns"][k]))
            books[k].append((day, total))
    return {"weeks": weeks, "books": books, "coins": coins}


def describe(weeks: dict[str, list[dict]]) -> dict:
    out = {}
    for coin, rows in weeks.items():
        ok = [w for w in rows if "returns" in w]
        moves = [abs(w["settle"] / w["s0"] - 1.0) for w in ok]
        out[coin] = {
            "weeks": len(rows),
            "skipped": {
                r: sum(w.get("skipped") == r for w in rows) for r in {w["skipped"] for w in rows if "skipped" in w}
            },
            "priced_from": {s: sum(w["atm_source"] == s for w in ok) for s in {w["atm_source"] for w in ok}},
            "wings_priced_from": {
                s: sum((w["put_source"] == s) + (w["call_source"] == s) for w in ok)
                for s in {w["put_source"] for w in ok} | {w["call_source"] for w in ok}
            },
            "average_implied_vol": st.fmean(w["atm_vol"] for w in ok),
            "realised_vol_weekly_moves": math.sqrt(st.fmean(m * m for m in moves) * WEEKS),
            "average_straddle_premium": st.fmean(w["returns"]["straddle_premium"] for w in ok),
            "average_move": st.fmean(moves),
            "largest_move": max(moves),
            "largest_daily_gap_inside_a_week": max(w["largest_daily_gap"] for w in ok if w["largest_daily_gap"]),
        }
    return out


def scaled(returns: list[tuple[dt.date, float]], size: float) -> list[tuple[dt.date, float]]:
    return [(d, size * x) for d, x in returns]


def design(raw: Path) -> None:
    res = run(raw, DESIGN)
    out: dict = {"span": [d.isoformat() for d in DESIGN], "data": describe(res["weeks"]), "books": {}, "coins": {}}
    qualifying = []
    for k, name in STRUCTURES.items():
        unit = stats(res["books"][k])
        size = min(MAX_L, TARGET_VOL / unit["annual_vol"])
        s = stats(scaled(res["books"][k], size))
        positive_years = sum(v > 0 for v in s["years"].values())
        ok = s["sharpe"] >= SHORTLIST_SHARPE and positive_years >= SHORTLIST_YEARS
        out["books"][k] = {
            "name": name,
            "size": size,
            "per_unit": unit,
            "sized": s,
            "positive_years": positive_years,
            "qualifies": ok,
        }
        if ok:
            qualifying.append((s["sharpe"], k))
        out["coins"][k] = {c: stats(res["coins"][c][k]) for c in COINS}
    short = [k for _, k in sorted(qualifying, reverse=True)[:SHORTLIST_MAX]]
    out["shortlist"] = short
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "options_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "options_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    print(json.dumps(out, indent=1, sort_keys=True))


def _bar(n: int) -> float:
    return st.NormalDist().inv_cdf(1.0 - 0.05 / n)


def exam(raw: Path) -> None:
    short = json.loads((RESULTS / "options_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    sizes = json.loads((RESULTS / "options_design.json").read_text())["books"]
    res, after = run(raw, EXAM), run(raw, AFTER)
    bar = _bar(PRIOR_CANDIDATES + len(short))
    out: dict = {"span": [d.isoformat() for d in EXAM], "t_bar": bar, "data": describe(res["weeks"]), "books": {}}
    for k in short:
        size = sizes[k]["size"]
        s = stats(scaled(res["books"][k], size))
        base = s["annual_return"] >= 0.10 and s["largest_fall"] <= 0.20 and all(v > 0 for v in s["years"].values())
        verdict = "PASS" if base and s["t"] >= bar else "PROVISIONAL" if base else "FAIL"
        out["books"][k] = {
            "name": STRUCTURES[k],
            "size": size,
            "sized": s,
            "verdict": verdict,
            "coins": {c: stats(scaled(res["coins"][c][k], size)) for c in COINS},
            "after_window": [(d.isoformat(), size * x) for d, x in after["books"][k]],
        }
    (RESULTS / "options_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


# ----------------------------------------------------- one-month options (last round)
# docs/research/experiments/2026-12-01_last-round-three-leads-prereg.md, Lead 1.

MONTHLY_DESIGN = (dt.date(2020, 1, 31), dt.date(2024, 12, 27))  # settlement dates
MONTHLY_EXAM = (dt.date(2025, 1, 31), dt.date(2026, 10, 30))
MONTHLY = {"MB": ("BTC",), "ME": ("ETH",), "MX": ("BTC", "ETH")}
MONTHLY_PRIOR = 18


def last_fridays(first: dt.date, last: dt.date) -> list[dt.date]:
    days = fridays(first, last)
    return [d for d in days if (d + dt.timedelta(days=7)).month != d.month]


def run_monthly(raw: Path, span: tuple[dt.date, dt.date]) -> dict:
    """Hedged one-month straddles settling inside `span`, per unit notional, keyed by settlement date."""
    ends = last_fridays(FIRST_FRIDAY, LAST_FRIDAY)
    pairs = [(a, b) for a, b in zip(ends, ends[1:], strict=False) if span[0] <= b <= span[1]]
    months: dict[str, list[dict]] = {}
    for coin in COINS:
        delivery = load_delivery(raw, coin)
        rows = []
        for entry, expiry in pairs:
            w = build_week(raw, coin, entry, delivery, expiry)
            if "skipped" not in w:
                w["returns"] = week_returns(w)
            rows.append(w)
        months[coin] = rows
    series: dict[str, list[tuple[dt.date, float]]] = {k: [] for k in MONTHLY}
    for i, (_entry, expiry) in enumerate(pairs):
        for k, coins in MONTHLY.items():
            total = sum(months[c][i]["returns"]["O2"] / len(coins) for c in coins if "returns" in months[c][i])
            series[k].append((expiry, total))
    return {"months": months, "series": series}


def describe_monthly(months: dict[str, list[dict]]) -> dict:
    out = {}
    for coin, rows in months.items():
        ok = [w for w in rows if "returns" in w]
        daily = []
        for w in ok:
            last = w["s0"]
            for price in w["path"]:
                if price:
                    daily.append(math.log(price / last))
                    last = price
        out[coin] = {
            "months": len(rows),
            "skipped": sum("skipped" in w for w in rows),
            "priced_from": {s: sum(w["atm_source"] == s for w in ok) for s in {w["atm_source"] for w in ok}},
            "average_implied_vol": st.fmean(w["atm_vol"] for w in ok),
            "realised_vol_daily": math.sqrt(st.fmean(x * x for x in daily) * 365.0),
            "average_straddle_premium": st.fmean(w["returns"]["straddle_premium"] for w in ok),
            "average_days": st.fmean(len(w["path"]) for w in ok),
        }
    return out


def monthly_design(raw: Path) -> None:
    res = run_monthly(raw, MONTHLY_DESIGN)
    out: dict = {"data": describe_monthly(res["months"]), "candidates": {}}
    qualifying = []
    for k in MONTHLY:
        unit = stats(res["series"][k], 12.0)
        size = min(MAX_L, TARGET_VOL / unit["annual_vol"])
        s = stats(scaled(res["series"][k], size), 12.0)
        positive = sum(v > 0 for v in s["years"].values())
        ok = s["sharpe"] >= SHORTLIST_SHARPE and positive >= SHORTLIST_YEARS
        out["candidates"][k] = {"size": size, "per_unit": unit, "sized": s, "positive_years": positive, "qualifies": ok}
        if ok:
            qualifying.append((s["sharpe"], k))
    short = [k for _, k in sorted(qualifying, reverse=True)[:1]]
    out["shortlist"] = short
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "options_monthly_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "options_monthly_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    print(json.dumps(out, indent=1, sort_keys=True))


def monthly_exam(raw: Path, n_run: int) -> None:
    """`n_run`: how many candidates the last-round file actually sends to the window (sets the shared bar)."""
    short = json.loads((RESULTS / "options_monthly_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    sizes = json.loads((RESULTS / "options_monthly_design.json").read_text())["candidates"]
    res = run_monthly(raw, MONTHLY_EXAM)
    bar = _bar(MONTHLY_PRIOR + n_run)
    out: dict = {"t_bar": bar, "data": describe_monthly(res["months"]), "candidates": {}}
    for k in short:
        s = stats(scaled(res["series"][k], sizes[k]["size"]), 12.0)
        base = s["annual_return"] >= 0.10 and s["largest_fall"] <= 0.20 and all(v > 0 for v in s["years"].values())
        s["verdict"] = "PASS" if base and s["t"] >= bar else "PROVISIONAL" if base else "FAIL"
        out["candidates"][k] = {"size": sizes[k]["size"], "sized": s}
    (RESULTS / "options_monthly_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["download", "design", "exam", "monthly-design", "monthly-exam"])
    ap.add_argument("--n-run", type=int, default=1, help="candidates the last round sends to the exam window")
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "monthly-exam":
        monthly_exam(args.raw, args.n_run)
        return
    {"download": download, "design": design, "exam": exam, "monthly-design": monthly_design}[args.mode](args.raw)


if __name__ == "__main__":
    main()
