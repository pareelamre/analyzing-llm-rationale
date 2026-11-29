#!/usr/bin/env python3
"""The pre-registered VIX-sizing test (docs/fund.md, "Sizing put spreads by VIX").

The published put-spread trades (Nasdaq-100, Nifty, Bank Nifty) sold 1.25 times when the volatility index
is above its median over the 252 sessions before, and 0.75 times when it is not. Compares the
return per unit of money at risk with selling the same size every time. Writes
reports/fund_put_vix_sizing_eval.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import fmean, median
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
WINDOW, UP, DOWN = 252, 1.25, 0.75
THROUGH = date(2026, 11, 27)
DRAWS, SEED = 4000, 20261130


def weight(index: dict[date, float], day: date) -> Optional[float]:
    """UP if the volatility index is above its median over the WINDOW sessions before ``day``, else DOWN."""
    before = sorted(d for d in index if d < day)[-WINDOW:]
    if len(before) < WINDOW or day not in index:
        return None
    return UP if index[day] > median(index[d] for d in before) else DOWN


def rows(trades: list[dict], vol: list[tuple[date, float]]) -> list[tuple[float, float]]:
    index = dict(vol)
    out = []
    for t in trades:
        w = weight(index, date.fromisoformat(t["day"]))
        if w is not None:
            out.append((t["return"], w))
    return out


def edge(rs: list[tuple[float, float]]) -> float:
    """Return per rupee at risk, weighted, minus the same-size return."""
    return sum(r * w for r, w in rs) / sum(w for _r, w in rs) - fmean(r for r, _w in rs)


def boot(rs: list[tuple[float, float]]) -> list[float]:
    rng, n = random.Random(SEED), len(rs)
    out = sorted(edge([rs[rng.randrange(n)] for _ in range(n)]) for _ in range(DRAWS))
    return [round(out[int(0.025 * DRAWS)], 5), round(out[int(0.975 * DRAWS) - 1], 5)]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fund_put_vix_sizing_eval.json")
    ap.add_argument("--through", type=date.fromisoformat, default=THROUGH)
    args = ap.parse_args(argv)
    ser = {name: ifc.daily_closes(key, ifc.HISTORY_START, args.through)
           for name, key in (("banknifty", bank.BANK_KEY), ("nifty", ifc.INDICES[0][1]), ("vix", ifc.VIX_KEY))}
    vxn = ndx.fred(ndx.SERIES["vxn"])
    have = {d for d, _v in vxn}
    ndxc = [(d, c) for d, c in ndx.fred(ndx.SERIES["ndx"]) if d in have and d <= args.through]
    groups = {"Nasdaq-100": (ndx.run(ndxc, vxn)["put_spread"], vxn),
              "Nifty": (bank.run(ser["nifty"], ser["nifty"], ser["vix"])["put_spread"], ser["vix"]),
              "Bank Nifty": (bank.run(ser["banknifty"], ser["nifty"], ser["vix"])["put_spread"], ser["vix"])}
    report = {"generated_at": datetime.now(timezone.utc).isoformat(), "rule": "docs/fund.md, Sizing put spreads by VIX", "groups": {}}
    pooled: list[tuple[float, float]] = []
    for name, (trades, vol) in groups.items():
        rs = rows(trades, vol)
        pooled += rs
        hi, lo = [r for r, w in rs if w == UP], [r for r, w in rs if w == DOWN]
        report["groups"][name] = {"trades": len(rs), "above_median": len(hi), "mean_all": round(fmean(r for r, _ in rs), 5),
                                  "mean_above": round(fmean(hi), 5), "mean_below": round(fmean(lo), 5),
                                  "weighted_minus_same_size": round(edge(rs), 5), "ci95": boot(rs)}
        print(name, report["groups"][name])
    report["pooled"] = {"trades": len(pooled), "weighted_minus_same_size": round(edge(pooled), 5), "ci95": boot(pooled)}
    ok = all(g["weighted_minus_same_size"] >= 0.01 for g in report["groups"].values()) and report["pooled"]["ci95"][0] > 0
    report["verdict"] = "GO" if ok else "NO-GO"
    print("pooled", report["pooled"], report["verdict"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
