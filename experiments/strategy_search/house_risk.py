"""What exploits have cost money left on futures venues
(docs/research/experiments/2026-12-01_house-vaults-replication-prereg.md, Part B).

  python experiments/strategy_search/house_risk.py download --raw DIR
      DefiLlama's protocol list, hack list and the deposit history of every "Derivatives" protocol.

  python experiments/strategy_search/house_risk.py run --raw DIR
      Writes results/house_risk.json. A measurement, not a strategy: no window is used.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
API = "https://api.llama.fi"
CATEGORY = "Derivatives"
START, END = "2021-01-01", "2026-11-30"
AT_RISK = 20e6
LOOKBACK_DAYS = 7
YOUNG_YEARS = 2.0


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - fixed https host
        return json.load(resp)


def download(raw: Path) -> None:
    (raw / "tvl").mkdir(parents=True, exist_ok=True)
    protocols = _get(f"{API}/protocols")
    (raw / "protocols.json").write_text(json.dumps(protocols))
    (raw / "hacks.json").write_text(json.dumps(_get(f"{API}/hacks")))

    def one(p: dict) -> int:
        f = raw / "tvl" / f"{p['slug']}.json"
        if f.exists():
            return 0
        for i in range(4):
            try:
                d = _get(f"{API}/protocol/{p['slug']}")
                tvl = [[x["date"], x["totalLiquidityUSD"]] for x in d.get("tvl", [])]
                row = {"id": d.get("id"), "name": d.get("name"), "slug": p["slug"], "parent": d.get("parentProtocol")}
                f.write_text(json.dumps(row | {"tvl": tvl}))
                return 1
            except Exception:  # noqa: BLE001 - retried
                time.sleep(3 * (i + 1))
        print("failed", p["slug"])
        return 0

    with ThreadPoolExecutor(4) as ex:
        n = sum(ex.map(one, [p for p in protocols if p.get("category") == CATEGORY]))
    print("fetched", n, "of", len(list((raw / "tvl").glob("*.json"))))


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def families(raw: Path) -> tuple[dict[str, pd.Series], dict[str, list[str]], dict[str, str]]:
    """Daily deposits per family (a parent protocol and its versions count as one), member names, id -> family."""
    series, names, by_id = defaultdict(list), defaultdict(list), {}
    for f in sorted((raw / "tvl").glob("*.json")):
        d = json.loads(f.read_text())
        if not d["tvl"]:
            continue
        fam = d["parent"] or str(d["id"])
        s = pd.Series({pd.Timestamp(t, unit="s", tz="UTC").normalize(): float(v) for t, v in d["tvl"]})
        series[fam].append(s[~s.index.duplicated(keep="last")])
        names[fam].append(d["name"])
        by_id[str(d["id"])] = fam
        by_id[fam] = fam
    total = {k: pd.concat(v, axis=1).sort_index().ffill().fillna(0.0).sum(axis=1) for k, v in series.items()}
    return total, dict(names), by_id


def run(raw: Path) -> None:
    tvl, names, by_id = families(raw)
    by_name = {}
    for fam, members in names.items():
        for n in members:
            by_name[_norm(n)] = fam
    months = pd.date_range(START, END, freq="MS", tz="UTC")
    exposure = []  # (family, month, deposits, age in years)
    for fam, s in tvl.items():
        born = s[s > 0].index[0] if (s > 0).any() else None
        for mth in months:
            v = s.asof(mth)
            if born is not None and pd.notna(v) and v >= AT_RISK:
                exposure.append((fam, mth, float(v), (mth - born).days / 365.25))
    exp = pd.DataFrame(exposure, columns=["family", "month", "deposits", "age"])
    at_risk = set(zip(exp["family"], exp["month"], strict=True))

    events, unmatched = [], []
    lo, hi = pd.Timestamp(START, tz="UTC"), pd.Timestamp(END, tz="UTC")
    for h in json.loads((raw / "hacks.json").read_text()):
        day = pd.Timestamp(h["date"], unit="s", tz="UTC").normalize()
        if not lo <= day <= hi:
            continue
        fam = by_id.get(str(h.get("defillamaId"))) or by_name.get(_norm(h["name"]))
        if fam is None:
            continue
        month = day.replace(day=1)
        before = float(tvl[fam].asof(day - pd.Timedelta(days=LOOKBACK_DAYS)))
        row = {
            "date": day.date().isoformat(),
            "name": h["name"],
            "amount": float(h.get("amount") or 0.0),
            "returned": float(h.get("returnedFunds") or 0.0),
            "deposits_before": before,
            "technique": h.get("technique"),
        }
        if (fam, month) not in at_risk:
            unmatched.append(row)
            continue
        row["loss_fraction"] = min(1.0, max(0.0, row["amount"] - row["returned"]) / before)
        row["loss_fraction_ignoring_returns"] = min(1.0, row["amount"] / before)
        row["age_years"] = float(exp[(exp["family"] == fam) & (exp["month"] == month)]["age"].iloc[0])
        events.append(row)

    years = len(exp) / 12.0
    ev = pd.DataFrame(events)
    dollar_years = float(exp["deposits"].sum() / 12.0)
    young = exp["age"] < YOUNG_YEARS

    def rate(frame: pd.DataFrame, col: str, yrs: float) -> float:
        return float(frame[col].sum() / yrs) if yrs > 0 and len(frame) else 0.0

    out = {
        "universe": {"families_with_history": len(tvl), "families_ever_at_risk": int(exp["family"].nunique())},
        "protocol_years_at_risk": years,
        "events": len(ev),
        "annual_loss_rate": rate(ev, "loss_fraction", years),
        "annual_loss_rate_ignoring_returns": rate(ev, "loss_fraction_ignoring_returns", years),
        "annual_loss_rate_deposit_weighted": float((ev["amount"] - ev["returned"]).clip(lower=0).sum() / dollar_years),
        "annual_loss_rate_deposit_weighted_ignoring_returns": float(ev["amount"].sum() / dollar_years),
        "events_per_protocol_year": len(ev) / years,
        "young": {
            "protocol_years": float(young.sum() / 12.0),
            "events": int((ev["age_years"] < YOUNG_YEARS).sum()),
            "annual_loss_rate": rate(ev[ev["age_years"] < YOUNG_YEARS], "loss_fraction", young.sum() / 12.0),
        },
        "older": {
            "protocol_years": float((~young).sum() / 12.0),
            "events": int((ev["age_years"] >= YOUNG_YEARS).sum()),
            "annual_loss_rate": rate(ev[ev["age_years"] >= YOUNG_YEARS], "loss_fraction", (~young).sum() / 12.0),
        },
        "by_year": {
            int(y): {
                "protocol_years": float((exp["month"].dt.year == y).sum() / 12.0),
                "events": int((ev["date"].str[:4] == str(y)).sum()),
                "sum_loss_fraction": float(ev[ev["date"].str[:4] == str(y)]["loss_fraction"].sum()),
            }
            for y in sorted(exp["month"].dt.year.unique())
        },
        "event_list": sorted(events, key=lambda r: r["date"]),
        "matched_but_not_at_risk": sorted(unmatched, key=lambda r: -r["amount"])[:15],
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "house_risk.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps({k: v for k, v in out.items() if k not in ("event_list", "matched_but_not_at_risk")}, indent=1))
    for r in out["event_list"]:
        print(
            f"  {r['date']} {r['name'][:28]:28s} taken ${r['amount'] / 1e6:7.1f}m returned ${r['returned'] / 1e6:6.1f}m "
            f"deposits ${r['deposits_before'] / 1e6:7.1f}m loss {r['loss_fraction']:.1%} "
            f"(ignoring returns {r['loss_fraction_ignoring_returns']:.1%}) age {r['age_years']:.1f}y"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["download", "run"])
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    {"download": download, "run": run}[args.mode](args.raw)


if __name__ == "__main__":
    main()
