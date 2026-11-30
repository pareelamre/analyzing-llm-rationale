#!/usr/bin/env python3
"""The pre-registered volatility-premium timing test (docs/fund.md, "Volatility-premium timing").

The put-spread tests' trades (Nasdaq-100, Nifty, Bank Nifty), split by whether implied volatility was
above realized volatility over the 20 sessions to the decision day. Writes
reports/fund_put_vrp_timing_eval.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import fmean, pstdev
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyzing_llm_rationale import index_forecast as ifc  # noqa: E402


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bank = _module("fund_banknifty_put_eval")
ndx = _module("fund_ndx_put_eval")
nifty = bank.nifty
SESSIONS = 20
THROUGH = date(2026, 11, 27)
DRAWS, SEED = 4000, 20261130


def realized(closes: list[tuple[date, float]], k: int) -> Optional[float]:
    """Annualized realized volatility (percent) of the SESSIONS daily log returns ending at index k."""
    if k < SESSIONS:
        return None
    r = [math.log(closes[j][1] / closes[j - 1][1]) for j in range(k - SESSIONS + 1, k + 1)]
    return pstdev(r) * math.sqrt(252) * 100


def tag(trades: list[dict], closes: list[tuple[date, float]]) -> list[dict]:
    pos = {d.isoformat(): k for k, (d, _c) in enumerate(closes)}
    out = []
    for t in trades:
        rv = realized(closes, pos[t["day"]])
        if rv:
            out.append({"day": t["day"], "return": t["return"], "implied": float(t["vol"]), "realized": rv, "keep": float(t["vol"]) > rv})
    return out


def boot(diff: list[tuple[float, bool]]) -> list[float]:
    """95% interval of mean(kept) - mean(all) over bootstrap draws of trades."""
    rng, n, out = random.Random(SEED), len(diff), []
    for _ in range(DRAWS):
        s = [diff[rng.randrange(n)] for _ in range(n)]
        kept = [r for r, k in s if k]
        if kept:
            out.append(fmean(kept) - fmean(r for r, _k in s))
    out.sort()
    return [round(out[int(0.025 * len(out))], 5), round(out[int(0.975 * len(out)) - 1], 5)]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fund_put_vrp_timing_eval.json")
    ap.add_argument("--through", type=date.fromisoformat, default=THROUGH)
    args = ap.parse_args(argv)
    ser = {}
    for name, key in (("banknifty", bank.BANK_KEY), ("nifty", ifc.INDICES[0][1]), ("vix", ifc.VIX_KEY)):
        ser[name] = ifc.daily_closes(key, ifc.HISTORY_START, args.through)
    vxn = ndx.fred(ndx.SERIES["vxn"])
    have = {d for d, _v in vxn}
    ndxc = [(d, c) for d, c in ndx.fred(ndx.SERIES["ndx"]) if d in have and d <= args.through]
    groups = {"Nasdaq-100": tag(ndx.run(ndxc, vxn)["put_spread"], ndxc),
              "Bank Nifty": tag(bank.run(ser["banknifty"], ser["nifty"], ser["vix"])["put_spread"], ser["banknifty"])}
    nif = bank.run(ser["nifty"], ser["nifty"], ser["vix"])["put_spread"]
    groups["Nifty"] = tag(nif, ser["nifty"])
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "rule": "docs/fund.md, Volatility-premium timing", "groups": {}}
    pooled: list[tuple[float, bool]] = []
    for name, rows in groups.items():
        a = [r["return"] for r in rows]
        k = [r["return"] for r in rows if r["keep"]]
        s = [r["return"] for r in rows if not r["keep"]]
        pooled += [(r["return"], r["keep"]) for r in rows]
        report["groups"][name] = {"trades": len(a), "kept": len(k), "mean_all": round(fmean(a), 5),
                                  "mean_kept": round(fmean(k), 5) if k else None, "mean_skipped": round(fmean(s), 5) if s else None,
                                  "kept_minus_all": round(fmean(k) - fmean(a), 5) if k else None,
                                  "worst_all": round(min(a), 4), "worst_kept": round(min(k), 4) if k else None,
                                  "losses_all": round(fmean(x < 0 for x in a), 4), "losses_kept": round(fmean(x < 0 for x in k), 4) if k else None}
        print(name, report["groups"][name])
    ci = boot(pooled)
    report["pooled_kept_minus_all_ci95"] = ci
    ok = all(g["kept_minus_all"] is not None and g["kept_minus_all"] >= 0.02 for g in report["groups"].values()) and ci[0] > 0
    half = all(g["kept"] >= 0.5 * g["trades"] for g in report["groups"].values())
    report["verdict"] = "GO" if ok and half else "NO-GO"
    print("pooled difference 95%", ci, report["verdict"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
