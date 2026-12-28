"""Following Hyperliquid vaults chosen by their past record
(docs/research/experiments/2026-12-01_vault-following-prereg.md).

  python experiments/strategy_search/vaults.py download --raw DIR
      The list of all vaults and `vaultDetails` for every vault whose value or cumulative profit
      ever reached $1,000 in the list's summary. Data only.

  python experiments/strategy_search/vaults.py design --raw DIR
      Decision dates 2024-03-31..2025-05-31. Writes results/vaults_design.json and vaults_shortlist.json.

  python experiments/strategy_search/vaults.py exam --raw DIR
      Runs only what the committed shortlist names, once, on decision dates 2025-06-30..2026-10-31.

Standard library only.
"""

from __future__ import annotations

import argparse
import bisect
import calendar
import datetime as dt
import json
import math
import statistics as st
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
LIST_URL = "https://stats-data.hyperliquid.xyz/Mainnet/vaults"
INFO_URL = "https://api.hyperliquid.xyz/info"
DAY_MS = 86_400_000
DESIGN = ((2024, 3), (2025, 5))
EXAM = ((2025, 6), (2026, 10))
MIN_EVER = 1000.0  # download filter on the list's summary series
MIN_DENOMINATOR = 100.0
MIN_VALUE = 10_000.0
MIN_AGE_DAYS, RECORD_DAYS, STEADY_AGE_DAYS, HOLD_DAYS = 90, 90, 180, 30
FALL_FLOOR = 0.05
PICKS = 10
DEFAULT_SHARE = 0.10
RF_ANNUAL = 0.04
SHORTLIST = {"annual_return": 0.15, "positive_months": 0.60, "largest_fall": 0.25}
RULES = {"V1": "hot hands", "V2": "steady record", "V3": "biggest"}


# ---------------------------------------------------------------------- download


def _summary_max(v: dict) -> float:
    series = dict(v["pnls"]).get("allTime") or []
    return max((abs(float(x)) for x in series), default=0.0)


def _details(addr: str) -> dict | None:
    body = json.dumps({"type": "vaultDetails", "vaultAddress": addr}).encode()
    for i in range(8):
        try:
            req = urllib.request.Request(INFO_URL, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=40) as resp:  # noqa: S310 - fixed https host
                return json.load(resp)
        except Exception:  # noqa: BLE001 - rate limits and timeouts are retried
            time.sleep(3 * (i + 1))
    return None


def download(raw: Path) -> None:
    (raw / "raw").mkdir(parents=True, exist_ok=True)
    listing = raw / "vaults_list.json"
    if not listing.exists():
        req = urllib.request.Request(LIST_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - fixed https host
            listing.write_bytes(resp.read())
    vaults = json.loads(listing.read_text())
    todo = [
        v["summary"]["vaultAddress"]
        for v in vaults
        if _summary_max(v) >= MIN_EVER or float(v["summary"]["tvl"]) >= MIN_EVER
    ]

    def one(addr: str) -> int:
        f = raw / "raw" / f"{addr}.json"
        if f.exists():
            return 0
        d = _details(addr)
        if d is None:
            return -1
        keep = {
            k: d.get(k)
            for k in ("name", "vaultAddress", "leader", "leaderCommission", "isClosed", "relationship", "allowDeposits")
        }
        keep["allTime"] = dict(d["portfolio"]).get("allTime")
        f.write_text(json.dumps(keep))
        return 1

    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, todo))
    print("vaults", len(vaults), "wanted", len(todo), "new", res.count(1), "failed", res.count(-1))


# -------------------------------------------------------------------------- data


class Vault:
    """Sample times, account values and the return of each interval between samples."""

    def __init__(self, summary: dict, details: dict, withdrawals_at_end: bool = False):
        self.name = summary["name"]
        self.address = summary["vaultAddress"]
        self.created = int(summary["createTimeMillis"])
        self.kind = (summary.get("relationship") or {}).get("type", "normal")
        share = details.get("leaderCommission")
        self.share = DEFAULT_SHARE if share is None else float(share)
        hist = details.get("allTime") or {}
        av = [(int(t), float(x)) for t, x in hist.get("accountValueHistory") or []]
        pnl = {int(t): float(x) for t, x in hist.get("pnlHistory") or []}
        rows = [(t, a, pnl[t]) for t, a in av if t in pnl]
        self.ts = [r[0] for r in rows]
        self.value = [r[1] for r in rows]
        self.ret: list[float | None] = [None]  # ret[i] covers the interval from sample i-1 to sample i
        for i in range(1, len(rows)):
            dp = rows[i][2] - rows[i - 1][2]
            flows = rows[i][1] - rows[i - 1][1] - dp
            # Preregistered: half the net flow. Sensitivity (not preregistered): net withdrawals are assumed
            # to leave at the end of the interval, so they do not shrink the capital that bore the result.
            denom = rows[i - 1][1] + 0.5 * (max(flows, 0.0) if withdrawals_at_end else flows)
            if denom < MIN_DENOMINATOR:
                self.ret.append(0.0 if dp == 0.0 else None)
            else:
                self.ret.append(max(dp / denom, -1.0))

    def le(self, t: int) -> int | None:
        i = bisect.bisect_right(self.ts, t) - 1
        return i if i >= 0 else None

    def ge(self, t: int) -> int | None:
        i = bisect.bisect_left(self.ts, t)
        return i if i < len(self.ts) else None

    def record(self, i: int, j: int) -> float | None:
        """Compound return from sample i to sample j; None if any interval in between is unusable."""
        total = 1.0
        for k in range(i + 1, j + 1):
            if self.ret[k] is None:
                return None
            total *= 1.0 + self.ret[k]
        return total - 1.0

    def holding(self, i: int, j: int) -> tuple[float, int]:
        """Compound return from sample i to j, an unusable interval counted as zero; and how many there were."""
        total, bad = 1.0, 0
        for k in range(i + 1, j + 1):
            if self.ret[k] is None:
                bad += 1
            else:
                total *= 1.0 + self.ret[k]
        return total - 1.0, bad

    def steady(self, j: int, t: int) -> float | None:
        """Return over the longest usable run ending at sample j divided by its largest fall (floored)."""
        i = j
        while i > 0 and self.ret[i] is not None:
            i -= 1
        if t - self.ts[i] < STEADY_AGE_DAYS * DAY_MS:
            return None
        level, peak, fall = 1.0, 1.0, 0.0
        for k in range(i + 1, j + 1):
            level *= 1.0 + self.ret[k]
            peak = max(peak, level)
            fall = max(fall, 1.0 - level / peak)
        return (level - 1.0) / max(fall, FALL_FLOOR)


def load(raw: Path, withdrawals_at_end: bool = False) -> list[Vault]:
    out = []
    for v in json.loads((raw / "vaults_list.json").read_text()):
        f = raw / "raw" / f"{v['summary']['vaultAddress']}.json"
        if f.exists():
            vault = Vault(v["summary"], json.loads(f.read_text()), withdrawals_at_end)
            if vault.kind == "normal" and len(vault.ts) >= 3:
                out.append(vault)
    return out


def month_ends(span: tuple[tuple[int, int], tuple[int, int]]) -> list[dt.date]:
    (y, m), (y1, m1) = span
    out = []
    while (y, m) <= (y1, m1):
        out.append(dt.date(y, m, calendar.monthrange(y, m)[1]))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _ms(d: dt.date) -> int:
    return int(dt.datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=dt.UTC).timestamp() * 1000)


# ------------------------------------------------------------------------- rules


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 10:
        return None

    def ranks(v: list[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    try:
        return st.correlation(rx, ry)
    except st.StatisticsError:
        return None


def decide(vaults: list[Vault], day: dt.date) -> dict:
    """Everything known and everything that followed for one decision date."""
    t = _ms(day)
    rows = []
    for v in vaults:
        if v.created > t - MIN_AGE_DAYS * DAY_MS:
            continue
        b, h0 = v.le(t), v.ge(t + 1)
        if b is None or h0 is None or v.value[b] < MIN_VALUE:
            continue
        h1 = v.ge(t + HOLD_DAYS * DAY_MS)
        if h1 is None:
            h1 = len(v.ts) - 1
        gross, bad = v.holding(h0, h1)
        a = v.le(t - RECORD_DAYS * DAY_MS)
        hot = v.record(a, b) if a is not None and a < b else None
        rows.append(
            {
                "name": v.name,
                "address": v.address,
                "value": v.value[b],
                "hot": hot,
                "steady": v.steady(b, t),
                "gross": gross,
                "net": gross * (1.0 - v.share) if gross > 0 else gross,
                "days": (v.ts[h1] - v.ts[h0]) / DAY_MS,
                "unusable": bad,
            }
        )

    def top(key: str) -> list[dict]:
        have = [r for r in rows if r[key] is not None]
        return sorted(have, key=lambda r: (-r[key], r["address"]))[:PICKS]

    picks = {"V1": top("hot"), "V2": top("steady"), "V3": top("value"), "V0": rows}
    both = [r for r in rows if r["hot"] is not None]
    return {
        "date": day.isoformat(),
        "eligible": len(rows),
        "returns": {k: (st.fmean(r["net"] for r in p) if p else 0.0) for k, p in picks.items()},
        "names": {k: [r["name"] for r in p] for k, p in picks.items() if k != "V0"},
        "average_days_held": st.fmean(r["days"] for r in rows) if rows else None,
        "unusable_intervals": sum(r["unusable"] for r in rows),
        "persistence": _spearman([r["hot"] for r in both], [r["gross"] for r in both]),
        "top_decile_gross": _decile(both, top_end=True),
        "bottom_decile_gross": _decile(both, top_end=False),
    }


def _decile(rows: list[dict], top_end: bool) -> float | None:
    if len(rows) < 20:
        return None
    ordered = sorted(rows, key=lambda r: (r["hot"], r["address"]), reverse=top_end)
    return st.fmean(r["gross"] for r in ordered[: len(rows) // 10])


def stats(r: list[float]) -> dict:
    n = len(r)
    level, peak, fall = 1.0, 1.0, 0.0
    for x in r:
        level *= 1.0 + x
        peak = max(peak, level)
        fall = max(fall, 1.0 - level / peak)
    sd = st.stdev(r) if n > 1 else 0.0
    rf = (1.0 + RF_ANNUAL) ** (1.0 / 12.0) - 1.0
    return {
        "months": n,
        "annual_return": level ** (12.0 / n) - 1.0 if level > 0 else -1.0,
        "annual_vol": sd * math.sqrt(12.0),
        "positive_months": sum(x > 0 for x in r) / n,
        "largest_fall": fall,
        "worst_month": min(r),
        "t_excess": (st.fmean(r) - rf) / sd * math.sqrt(n) if sd > 0 else 0.0,
        "total": level - 1.0,
    }


def run(raw: Path, span: tuple[tuple[int, int], tuple[int, int]], withdrawals_at_end: bool = False) -> dict:
    vaults = load(raw, withdrawals_at_end)
    months = [decide(vaults, d) for d in month_ends(span)]
    out: dict = {"vaults_loaded": len(vaults), "months": months, "rules": {}}
    for k in ("V0", "V1", "V2", "V3"):
        out["rules"][k] = stats([m["returns"][k] for m in months])
    pers = [m["persistence"] for m in months if m["persistence"] is not None]
    out["persistence"] = {
        "months": len(pers),
        "mean": st.fmean(pers) if pers else None,
        "t": st.fmean(pers) / st.stdev(pers) * math.sqrt(len(pers)) if len(pers) > 2 else None,
        "positive_months": sum(p > 0 for p in pers),
    }
    spread = [
        m["top_decile_gross"] - m["bottom_decile_gross"]
        for m in months
        if m["top_decile_gross"] is not None and m["bottom_decile_gross"] is not None
    ]
    out["top_minus_bottom_decile"] = {"mean": st.fmean(spread) if spread else None, "months": len(spread)}
    return out


def design(raw: Path) -> None:
    out = run(raw, DESIGN)
    base = out["rules"]["V0"]
    qualifying = []
    for k in RULES:
        s = out["rules"][k]
        ok = (
            s["annual_return"] >= SHORTLIST["annual_return"]
            and s["positive_months"] >= SHORTLIST["positive_months"]
            and s["largest_fall"] <= SHORTLIST["largest_fall"]
            and s["total"] > base["total"]
        )
        s["qualifies"] = ok
        if ok:
            qualifying.append((s["annual_return"] / s["annual_vol"] if s["annual_vol"] > 0 else 0.0, k))
    short = [k for _, k in sorted(qualifying, reverse=True)[:1]]
    out["shortlist"] = short
    alt = run(raw, DESIGN, withdrawals_at_end=True)
    out["sensitivity_withdrawals_at_end"] = {k: alt[k] for k in ("rules", "persistence", "top_minus_bottom_decile")}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "vaults_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "vaults_shortlist.json").write_text(json.dumps({"shortlist": short}, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "months"}, indent=1, sort_keys=True))


def exam(raw: Path) -> None:
    short = json.loads((RESULTS / "vaults_shortlist.json").read_text())["shortlist"]
    if not short:
        print("empty shortlist: the exam is not run")
        return
    out = run(raw, EXAM)
    base = out["rules"]["V0"]
    out["verdicts"] = {}
    for k in short:
        s = out["rules"][k]
        ok = s["annual_return"] >= 0.10 and s["largest_fall"] <= 0.20 and s["total"] > base["total"]
        out["verdicts"][k] = "PASS" if ok and s["t_excess"] >= 2.0 else "PROVISIONAL" if ok else "FAIL"
    out["rules"] = {k: v for k, v in out["rules"].items() if k in (*short, "V0")}
    for m in out["months"]:
        m["returns"] = {k: v for k, v in m["returns"].items() if k in (*short, "V0")}
        m["names"] = {k: v for k, v in m["names"].items() if k in short}
    (RESULTS / "vaults_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in out.items() if k != "months"}, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["download", "design", "exam"])
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    {"download": download, "design": design, "exam": exam}[args.mode](args.raw)


if __name__ == "__main__":
    main()
