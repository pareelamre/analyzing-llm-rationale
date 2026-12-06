#!/usr/bin/env python3
"""The pre-registered turn-of-the-month test (docs/fund.md, "Turn of the month", 2026-12-06).

Long the index from the close of the second-to-last session of each month to the close of the third
session of the next, less the risk-free return over the days held and the round-trip cost. Nifty 50 and
Nifty Bank from Upstox's open daily candles, the Nasdaq-100 from FRED. Writes reports/fund_tom_eval.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from statistics import fmean, pstdev
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyzing_llm_rationale import index_forecast as ifc  # noqa: E402

THROUGH = date(2026, 12, 4)
POST = date(2013, 1, 1)
INDIA_RF = 0.065
COST = {"nifty": 0.0006, "banknifty": 0.0006, "ndx": 0.0010}
KEYS = {"nifty": "NSE_INDEX|Nifty 50", "banknifty": "NSE_INDEX|Nifty Bank"}
MIN_TRADES, DRAWS, SEED = 150, 4000, 20261206
SHARE = 0.20
WINDOW = 4  # daily returns held: the month's last session and the next month's first three


def _ndx():
    spec = importlib.util.spec_from_file_location("fund_ndx_put_eval", ROOT / "scripts" / "fund_ndx_put_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rf_on(rates: list[tuple[date, float]], day: date) -> float:
    """The latest annual rate (as a fraction) on or before ``day``."""
    lo, hi, best = 0, len(rates) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        if rates[mid][0] <= day:
            best, lo = rates[mid][1], mid + 1
        else:
            hi = mid - 1
    return (best or 0.0) / 100.0


def trades(closes: list[tuple[date, float]], cost: float, rate) -> tuple[list[dict], list[float]]:
    """Each month's turn trade, and every other four-session window's net return (for description)."""
    month_end = [i for i in range(len(closes) - 1) if closes[i + 1][0].month != closes[i][0].month]
    out, starts = [], set()
    for last in month_end:
        entry, exit_ = last - 1, last + 3
        if entry < 0 or exit_ >= len(closes):
            continue
        out.append(_trade(closes, entry, exit_, cost, rate))
        starts.update(range(entry - WINDOW + 1, exit_ + 1))
    others = [_trade(closes, i, i + WINDOW, cost, rate)["return"] for i in range(0, len(closes) - WINDOW, WINDOW)
              if i not in starts and i + WINDOW not in starts]
    return out, others


def _trade(closes, entry: int, exit_: int, cost: float, rate) -> dict:
    (d0, c0), (d1, c1) = closes[entry], closes[exit_]
    rf = rate(d0) * (d1 - d0).days / 365.0
    return {"entry": d0.isoformat(), "exit": d1.isoformat(), "index_return": c1 / c0 - 1, "return": c1 / c0 - 1 - rf - cost}


def interval(values: list[float]) -> Optional[list[float]]:
    if len(values) < 10:
        return None
    rng = random.Random(SEED)
    draws = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(DRAWS))
    return [round(draws[int(0.025 * DRAWS)], 6), round(draws[int(0.975 * DRAWS) - 1], 6)]


def fund_path(rows: list[dict], share: float) -> dict:
    equity, peak, worst = 1.0, 1.0, 0.0
    for r in rows:
        equity *= 1 + share * r["return"]
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1)
    years = (date.fromisoformat(rows[-1]["exit"]) - date.fromisoformat(rows[0]["entry"])).days / 365.25
    return {"annual_return": round(equity ** (1 / years) - 1, 4), "largest_fall": round(worst, 4)}


def summary(rows: list[dict]) -> dict:
    rets = [r["return"] for r in rows]
    by_year: dict[str, list[float]] = {}
    for r in rows:
        by_year.setdefault(r["entry"][:4], []).append(r["return"])
    return {"trades": len(rets), "first": rows[0]["entry"], "last": rows[-1]["exit"], "mean_return": round(fmean(rets), 6),
            "mean_return_ci": interval(rets), "stdev": round(pstdev(rets), 5), "win_share": round(fmean(r > 0 for r in rets), 4),
            "worst": round(min(rets), 5), "years_positive": f"{sum(fmean(v) > 0 for v in by_year.values())}/{len(by_year)}"}


def verdict(all_: dict, post: dict) -> str:
    ok = lambda s: s["trades"] >= MIN_TRADES and s["mean_return_ci"] and s["mean_return_ci"][0] > 0  # noqa: E731
    return "GO" if ok(all_) and post["mean_return_ci"] and post["mean_return_ci"][0] > 0 else "NO-GO"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "tom_eval")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fund_tom_eval.json")
    args = ap.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    ndx = _ndx()

    def cached(name, load):
        path = args.cache / f"{name}.json"
        if not path.is_file():
            path.write_text(json.dumps([(d.isoformat(), c) for d, c in load()]))
        return [(date.fromisoformat(d), float(c)) for d, c in json.loads(path.read_text()) if date.fromisoformat(d) <= THROUGH]

    series = {name: cached(name, lambda k=key: ifc.daily_closes(k, ifc.HISTORY_START, THROUGH)) for name, key in KEYS.items()}
    series["ndx"] = cached("ndx", lambda: ndx.fred("NASDAQ100"))
    bills = cached("dtb3", lambda: ndx.fred("DTB3"))
    rates = {"nifty": lambda d: INDIA_RF, "banknifty": lambda d: INDIA_RF, "ndx": lambda d: rf_on(bills, d)}
    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "rule": "docs/fund.md, Turn of the month (pre-registered 2026-12-06)", "indices": {}}
    for name, closes in series.items():
        rows, others = trades(closes, COST[name], rates[name])
        all_, post = summary(rows), summary([r for r in rows if r["entry"] >= POST.isoformat()])
        report["indices"][name] = {
            "data": [closes[0][0].isoformat(), closes[-1][0].isoformat()], "cost_round_trip": COST[name],
            "verdict": verdict(all_, post), "all": all_, "since_2013": post,
            "description_only": {"other_four_session_windows": {"windows": len(others), "mean_return": round(fmean(others), 6),
                                                                "mean_return_ci": interval(others)},
                                 f"fund_at_{int(SHARE * 100)}pct_per_trade": fund_path(rows, SHARE),
                                 "since_2013_fund": fund_path([r for r in rows if r["entry"] >= POST.isoformat()], SHARE)},
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for name, r in report["indices"].items():
        print(name, r["verdict"], r["data"], "all", {k: r["all"][k] for k in ("trades", "mean_return", "mean_return_ci", "win_share", "years_positive")},
              "| since 2013", {k: r["since_2013"][k] for k in ("trades", "mean_return", "mean_return_ci")}, "|", r["description_only"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
