"""Being the house: hedged liquidity vaults on futures venues
(docs/research/experiments/2026-12-01_house-vaults-prereg.md).

  python experiments/strategy_search/house.py download --raw DIR
      Daily pool-token prices (DefiLlama) and the HLP history (Hyperliquid). Data only.

  python experiments/strategy_search/house.py design --raw DIR
      Data cut at 2024-12-31. Writes results/house_design.json and house_shortlist.json.

  python experiments/strategy_search/house.py exam --raw DIR
      Runs only what the committed shortlist names, once, on 2025-01-01..2026-10-31.

Part two (docs/research/experiments/2026-12-01_house-vaults-replication-prereg.md), the same rule on the other
GMX pools listed before 2024-07-01: alt-download, alt-design, alt-exam (same arguments).
"""

from __future__ import annotations

import argparse
import json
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
import quick_checks as qc  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
TOKENS = {
    "JLP": "solana:27G8MtK7VtTcCHkpASjSDdkWWYfoqT6ggEuKidVJidD4",
    "GM_ETH": "arbitrum:0x70d95587d40A2caf56bd97485aB3Eec10Bee6336",
    "GM_BTC": "arbitrum:0x47c031236e19d024b42f8AE6780E44A573170703",
    "gDAI": "arbitrum:0xd85E038593d7A098614721EaE955EC2022B9B91B",
}
HLP = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
HEDGES = {"JLP": ["SOLUSDT", "ETHUSDT", "BTCUSDT"], "GM_ETH": ["ETHUSDT"], "GM_BTC": ["BTCUSDT"]}
FIRST = "2023-03-01"
CUT = pd.Timestamp("2024-12-31", tz="UTC")  # last design day
EXAM = ("2025-01-01", "2026-10-31")
LOOKBACK, MIN_OBS = 60, 30
ENTRY_COST, HEDGE_COST, MARGIN, BASKET_COST = 0.0010, 0.0007, 0.30, 0.0010
MIN_CAGR, MAX_FALL, MIN_SHARPE = 0.10, 0.10, 1.0
PRIOR_CANDIDATES = 22
RF_MONTH = 1.04 ** (1.0 / 12.0) - 1.0

# Part two: GMX (Arbitrum) trading markets listed before 2024-07-01, other than the two above.
# name: (market token, [coin the pool holds, coin its customers trade if different])
ALT = {
    "NEAR": ("0x63Dc80EE90F26363B3FCD609007CC9e14c8991BE", ["ETHUSDT", "NEARUSDT"]),
    "OP": ("0x4fDd333FF9cA409df583f306B6F5a7fFdE790739", ["OPUSDT"]),
    "ARB": ("0xC25cEf6061Cf5dE5eb761b50E4743c1F5D7E5407", ["ARBUSDT"]),
    "DOGE": ("0x6853EA96FF216fAb11D2d930CE3C508556A4bdc4", ["ETHUSDT", "DOGEUSDT"]),
    "XRP": ("0x0CCB4fAa6f1F1B30911619f1184082aB4E25813c", ["ETHUSDT", "XRPUSDT"]),
    "LINK": ("0x7f1fa204bb700853D36994DA19F830b6Ad18455C", ["LINKUSDT"]),
    "UNI": ("0xc7Abb2C5f3BF3CEB389dF0Eecd6120D451170B50", ["UNIUSDT"]),
    "GMX": ("0x55391D178Ce46e7AC8eaAEa50A72D1A5a8A622Da", ["GMXUSDT"]),
    "LINK_ETH": ("0xF913B4748031EF569898ED91e5BA0d602bB93298", ["ETHUSDT", "LINKUSDT"]),
    "AAVE": ("0x1CbBa6346F110c8A5ea739ef2d1eb182990e4EB2", ["AAVEUSDT"]),
    "BNB": ("0x2d340912Aa47e33c90Efb078e69E70EFe2B34b9B", ["BNBUSDT"]),
    "LTC": ("0xD9535bB5f58A1a75032416F2dFe7880C30575a41", ["ETHUSDT", "LTCUSDT"]),
    "AVAX": ("0x7BbBf946883a5701350007320F525c5379B8178A", ["AVAXUSDT"]),
    "ETH_SINGLE": ("0x450bb6774Dd8a756274E0ab4107953259d2ac541", ["ETHUSDT"]),
    "BTC_SINGLE": ("0x7C11F78Ce78768518D743E81Fdfa2F860C6b9A77", ["BTCUSDT"]),
    "ATOM": ("0x248C35760068cE009a13076D573ed3497A47bCD4", ["ETHUSDT", "ATOMUSDT"]),
    "SOL": ("0x09400D9DB990D5ed3f35D7be61DfAEB900Af03C9", ["SOLUSDT"]),
}
ALT_HEDGE_COST = 0.0012
ALT_LISTED_BEFORE = pd.Timestamp("2024-07-01", tz="UTC")
ALT_MIN_POOLS = 3
ALT_PRIOR_CANDIDATES = 23


def _get(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https hosts
        return json.load(resp)


def _chart(coin: str) -> list:
    end = int(pd.Timestamp("2026-11-03", tz="UTC").timestamp())
    rows, start = [], int(pd.Timestamp(FIRST, tz="UTC").timestamp())
    while start < end:
        got = _get(f"https://coins.llama.fi/chart/{coin}?start={start}&span=300&period=1d")["coins"].get(coin, {})
        rows += [[p["timestamp"], p["price"]] for p in got.get("prices", [])]
        start += 300 * 86400
        time.sleep(0.5)
    return rows


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, coin in TOKENS.items():
        rows = _chart(coin)
        (raw / f"{name}.json").write_text(json.dumps(rows))
        print(name, len(rows))
    details = _get("https://api.hyperliquid.xyz/info", {"type": "vaultDetails", "vaultAddress": HLP})
    (raw / "HLP.json").write_text(json.dumps(details))
    print("HLP samples", len(dict(details["portfolio"])["allTime"]["accountValueHistory"]))


def token_returns(raw: Path, name: str) -> pd.Series:
    """Return of day D (00:00 UTC of D to 00:00 of D+1) from prices stamped near midnight."""
    rows = json.loads((raw / f"{name}.json").read_text())
    ts = pd.to_datetime([r[0] for r in rows], unit="s", utc=True).round("D")
    p = pd.Series([float(r[1]) for r in rows], index=ts)
    p = p[~p.index.duplicated(keep="last")].sort_index()
    # A missing day (a handful per series) carries the last price, so its move lands on the next day.
    p = p.reindex(pd.date_range(p.index[0], p.index[-1], freq="D")).ffill()
    return (p.shift(-1) / p - 1.0).dropna()


def hedged(rp: pd.Series, m: data_mod.Market, coins: list[str], cost: float = HEDGE_COST) -> pd.DataFrame:
    """Daily return on capital of one dollar in the pool with a weekly regression hedge."""
    rc = (m.close[coins] / m.close[coins].shift(1) - 1.0).reindex(rp.index)
    fund = m.funding[coins].reindex(rp.index).fillna(0.0)
    ok = rc.notna().all(axis=1)
    rp, rc, fund = rp[ok], rc[ok], fund[ok]
    h = pd.DataFrame(np.nan, index=rp.index, columns=coins)
    current = None
    for i, d in enumerate(rp.index):
        if d.weekday() == 0 and i >= MIN_OBS:
            lo = max(0, i - LOOKBACK)
            x = np.column_stack([np.ones(i - lo), rc.iloc[lo:i].to_numpy()])
            beta = np.linalg.lstsq(x, rp.iloc[lo:i].to_numpy(), rcond=None)[0][1:]
            current = np.clip(beta, 0.0, 1.0)
        if current is not None:
            h.loc[d] = current
    live = h.notna().all(axis=1)
    h, rp, rc, fund = h[live], rp[live], rc[live], fund[live]
    change = h.diff().abs().sum(axis=1)
    change.iloc[0] = h.iloc[0].sum()
    pnl = rp - (h * rc).sum(axis=1) + (h * fund).sum(axis=1) - cost * change
    pnl.iloc[0] -= ENTRY_COST
    capital = 1.0 + MARGIN * h.sum(axis=1)
    return pd.DataFrame(
        {
            "net": pnl / capital,
            "pool": rp,
            "hedge": -(h * rc).sum(axis=1),
            "funding": (h * fund).sum(axis=1),
            "hedge_size": h.sum(axis=1),
        }
    )


def hlp_returns(raw: Path) -> pd.Series:
    hist = dict(json.loads((raw / "HLP.json").read_text())["portfolio"])["allTime"]
    pnl = {int(t): float(x) for t, x in hist["pnlHistory"]}
    rows = [(int(t), float(a), pnl[int(t)]) for t, a in hist["accountValueHistory"] if int(t) in pnl]
    out = {}
    for prev, cur in zip(rows[:-1], rows[1:], strict=True):
        dp = cur[2] - prev[2]
        denom = prev[1] + 0.5 * (cur[1] - prev[1] - dp)
        if denom <= 0:
            continue
        days = pd.date_range(
            pd.Timestamp(prev[0], unit="ms", tz="UTC").normalize(),
            pd.Timestamp(cur[0], unit="ms", tz="UTC").normalize(),
            freq="D",
            inclusive="left",
        )
        if len(days):
            daily = (1.0 + dp / denom) ** (1.0 / len(days)) - 1.0
            out.update(dict.fromkeys(days, daily))
    return pd.Series(out).sort_index()


def members(raw: Path, end: pd.Timestamp | None) -> dict[str, pd.Series]:
    m = data_mod.build()
    hj = hedged(token_returns(raw, "JLP"), m, HEDGES["JLP"])["net"]
    ge = hedged(token_returns(raw, "GM_ETH"), m, HEDGES["GM_ETH"])["net"]
    gb = hedged(token_returns(raw, "GM_BTC"), m, HEDGES["GM_BTC"])["net"]
    hd = token_returns(raw, "gDAI")
    hd.iloc[0] -= ENTRY_COST
    out = {"HJ": hj, "HG": ((ge + gb) / 2.0).dropna(), "HD": hd, "HL": hlp_returns(raw)}
    last = end if end is not None else pd.Timestamp(EXAM[1], tz="UTC")
    return {k: v.loc[:last] for k, v in out.items()}


def monthly(r: pd.Series) -> pd.Series:
    return (1.0 + r).groupby([r.index.year, r.index.month]).prod() - 1.0


def describe(r: pd.Series) -> dict:
    s = qc._metrics(r)
    mo = monthly(r) - RF_MONTH
    s["annual_vol"] = float(r.std() * np.sqrt(365))
    s["sharpe_monthly"] = float(mo.mean() / mo.std() * np.sqrt(12)) if mo.std() > 0 else 0.0
    s["t_monthly"] = float(mo.mean() / mo.std() * np.sqrt(len(mo))) if mo.std() > 0 else 0.0
    s["months"] = int(len(mo))
    s["worst_day"] = float(r.min())
    s["worst_month"] = float(monthly(r).min())
    s["first_day"] = r.index[0].date().isoformat()
    return s


def basket(parts: dict[str, pd.Series]) -> pd.Series:
    """Equal weight in every member that has started, reset at each month start, 10 bp on the amounts moved."""
    frame = pd.DataFrame(parts)
    frame = frame.loc[frame.notna().any(axis=1).idxmax() :]
    out, w = {}, None
    for d, row in frame.iterrows():
        have = row.notna()
        cost = 0.0
        if w is None or d.day == 1 or (have & (w == 0)).any():
            target = have / have.sum()
            cost = BASKET_COST * (float((target - w).abs().sum()) if w is not None else 1.0)
            w = target.astype(float)
        r = float((w * row.fillna(0.0)).sum())
        out[d] = r - cost
        w = w * (1.0 + row.fillna(0.0)) / (1.0 + r)
    return pd.Series(out)


def design(raw: Path) -> None:
    parts = members(raw, CUT)
    out: dict = {"members": {}}
    for name, r in parts.items():
        assert r.index[-1] <= CUT
        s = describe(r)
        sharpe = s["sharpe_monthly"] if name == "HL" else s["sharpe"]
        s["qualifies"] = bool(s["cagr"] >= MIN_CAGR and s["max_dd"] <= MAX_FALL and sharpe >= MIN_SHARPE)
        out["members"][name] = s
    good = [k for k, v in out["members"].items() if v["qualifies"]]
    out["qualifying"] = good
    out["shortlist"] = ["HB"] if len(good) >= 2 else good
    if len(good) >= 2:
        out["basket_design"] = describe(basket({k: parts[k] for k in good}))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "house_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "house_shortlist.json").write_text(
        json.dumps({"shortlist": out["shortlist"], "members": good}, indent=1)
    )
    for name, s in out["members"].items():
        print(
            f"{name}: from {s['first_day']} cagr {s['cagr']:.1%} vol {s['annual_vol']:.1%} sharpe {s['sharpe']:.2f} "
            f"(monthly {s['sharpe_monthly']:.2f}) dd {s['max_dd']:.1%} worst day {s['worst_day']:.1%} "
            f"worst month {s['worst_month']:.1%} qualifies {s['qualifies']}"
        )
        print("   years", {y: round(x, 3) for y, x in s["years"].items()})
    print("shortlist", out["shortlist"], good)
    if "basket_design" in out:
        b = out["basket_design"]
        print(
            f"HB design: cagr {b['cagr']:.1%} vol {b['annual_vol']:.1%} sharpe {b['sharpe']:.2f} dd {b['max_dd']:.1%}"
        )


def exam(raw: Path) -> None:
    short = json.loads((RESULTS / "house_shortlist.json").read_text())
    if not short["shortlist"]:
        print("empty shortlist: the exam is not run")
        return
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (PRIOR_CANDIDATES + 1))
    parts = members(raw, None)
    r = (
        basket({k: parts[k] for k in short["members"]})
        if short["shortlist"] == ["HB"]
        else parts[short["shortlist"][0]]
    )
    s = describe(eng.window(r, *EXAM))
    ok = s["cagr"] >= 0.10 and s["max_dd"] <= 0.20 and all(v > 0 for v in s["years"].values())
    s["verdict"] = "PASS" if ok and s["t_monthly"] >= bar else "PROVISIONAL" if ok else "FAIL"
    out = {
        "t_bar": bar,
        "candidate": short["shortlist"][0],
        "result": s,
        "members_in_exam_window": {k: describe(eng.window(parts[k], *EXAM)) for k in short["members"]},
    }
    (RESULTS / "house_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


def alt_download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, (token, _) in ALT.items():
        rows = _chart(f"arbitrum:{token}")
        (raw / f"ALT_{name}.json").write_text(json.dumps(rows))
        first = pd.Timestamp(rows[0][0], unit="s", tz="UTC").date() if rows else None
        print(name, len(rows), first)


def alt_members(raw: Path, end: pd.Timestamp | None) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Hedged daily returns of every eligible pool, and why the others were left out."""
    m = data_mod.build()
    out, skipped = {}, {}
    last = end if end is not None else pd.Timestamp(EXAM[1], tz="UTC")
    for name, (_, coins) in ALT.items():
        rows = json.loads((raw / f"ALT_{name}.json").read_text())
        if not rows or pd.Timestamp(rows[0][0], unit="s", tz="UTC") >= ALT_LISTED_BEFORE:
            skipped[name] = "no prices before 2024-07-01"
            continue
        if any(c not in m.close.columns for c in coins):
            skipped[name] = "a hedge coin has no perpetual in the panel"
            continue
        r = hedged(token_returns(raw, f"ALT_{name}"), m, coins, ALT_HEDGE_COST)["net"].loc[:last]
        if r.empty:
            skipped[name] = "no usable days"
            continue
        out[name] = r
    return out, skipped


def alt_design(raw: Path) -> None:
    parts, skipped = alt_members(raw, CUT)
    out: dict = {"pools": {}, "skipped": skipped}
    for name, r in parts.items():
        assert r.index[-1] <= CUT
        s = describe(r)
        s["qualifies"] = bool(s["cagr"] >= MIN_CAGR and s["max_dd"] <= MAX_FALL and s["sharpe"] >= MIN_SHARPE)
        out["pools"][name] = s
    good = [k for k, v in out["pools"].items() if v["qualifies"]]
    out["qualifying"] = good
    out["shortlist"] = ["HA"] if len(good) >= ALT_MIN_POOLS else []
    if out["shortlist"]:
        out["basket_design"] = describe(basket({k: parts[k] for k in good}))
    (RESULTS / "house_alt_design.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RESULTS / "house_alt_shortlist.json").write_text(
        json.dumps({"shortlist": out["shortlist"], "members": good}, indent=1)
    )
    for name, s in out["pools"].items():
        print(
            f"{name}: from {s['first_day']} cagr {s['cagr']:.1%} vol {s['annual_vol']:.1%} sharpe {s['sharpe']:.2f} "
            f"dd {s['max_dd']:.1%} worst day {s['worst_day']:.1%} qualifies {s['qualifies']}"
        )
    print("skipped", skipped)
    print("shortlist", out["shortlist"], good)
    if "basket_design" in out:
        b = out["basket_design"]
        print(
            f"HA design: cagr {b['cagr']:.1%} vol {b['annual_vol']:.1%} sharpe {b['sharpe']:.2f} dd {b['max_dd']:.1%}"
        )


def alt_exam(raw: Path) -> None:
    short = json.loads((RESULTS / "house_alt_shortlist.json").read_text())
    if not short["shortlist"]:
        print("empty shortlist: the exam is not run")
        return
    bar = NormalDist().inv_cdf(1.0 - 0.05 / (ALT_PRIOR_CANDIDATES + 1))
    parts, _ = alt_members(raw, None)
    s = describe(eng.window(basket({k: parts[k] for k in short["members"]}), *EXAM))
    ok = s["cagr"] >= 0.10 and s["max_dd"] <= 0.20 and all(v > 0 for v in s["years"].values())
    s["verdict"] = "PASS" if ok and s["t_monthly"] >= bar else "PROVISIONAL" if ok else "FAIL"
    out = {
        "t_bar": bar,
        "candidate": "HA",
        "result": s,
        "pools_in_exam_window": {k: describe(eng.window(parts[k], *EXAM)) for k in short["members"]},
    }
    (RESULTS / "house_alt_exam.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["download", "design", "exam", "alt-download", "alt-design", "alt-exam"])
    ap.add_argument("--raw", type=Path, required=True)
    args = ap.parse_args()
    modes = {
        "download": download,
        "design": design,
        "exam": exam,
        "alt-download": alt_download,
        "alt-design": alt_design,
        "alt-exam": alt_exam,
    }
    modes[args.mode](args.raw)


if __name__ == "__main__":
    main()
