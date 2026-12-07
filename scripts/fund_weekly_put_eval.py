#!/usr/bin/env python3
"""The pre-registered weekly Nifty put-spread test (docs/fund.md, "Weekly Nifty put spreads", 2026-12-06).

The Nifty put-spread backtest (scripts/fund_nifty_premium_eval.py) at the 5-session horizon: every 5
sessions the index model is refit, fund_options picks the put credit spread, priced with Black-76 at
India VIX with half-spreads and the 2% charges, held to the close 5 sessions later. Writes
reports/fund_weekly_put_eval.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyzing_llm_rationale import index_forecast as ifc  # noqa: E402

THROUGH = date(2026, 12, 4)
SINCE = "2019-01-01"
MIN_TRADES = 300


def _nifty():
    spec = importlib.util.spec_from_file_location("fund_nifty_premium_eval", ROOT / "scripts" / "fund_nifty_premium_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.H = 5  # the only change: decisions, model horizon, option prices and holds are 5 sessions
    mod.RISK_SHARES = (0.02, 0.05)
    return mod


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "tom_eval")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fund_weekly_put_eval.json")
    args = ap.parse_args(argv)
    nifty = _nifty()
    args.cache.mkdir(parents=True, exist_ok=True)
    series = {}
    for name, key in (("nifty", nifty.NIFTY_KEY), ("vix", ifc.VIX_KEY)):
        path = args.cache / f"{name}.json"
        if not path.is_file():
            path.write_text(json.dumps([(d.isoformat(), c) for d, c in ifc.daily_closes(key, ifc.HISTORY_START, THROUGH)]))
        series[name] = [(date.fromisoformat(d), float(c)) for d, c in json.loads(path.read_text()) if date.fromisoformat(d) <= THROUGH]
    trades = nifty.run(series["nifty"], series["vix"])["put_spread"]
    all_, recent = nifty.summary(trades), nifty.summary([t for t in trades if t["day"] >= SINCE])
    ok = lambda s: s.get("trades", 0) >= MIN_TRADES and s.get("mean_return_ci") and s["mean_return_ci"][0] > 0  # noqa: E731
    go = ok(all_) and recent.get("mean_return_ci") and recent["mean_return_ci"][0] > 0
    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "rule": "docs/fund.md, Weekly Nifty put spreads (pre-registered 2026-12-06)",
              "data": {"nifty": [series["nifty"][0][0].isoformat(), series["nifty"][-1][0].isoformat()],
                       "pricing": "Black-76 at India VIX (a 30-day volatility), flat; half-spread max(0.5 pt, 1%) per leg; 2% charges"},
              "backtest_verdict": "GO" if go else "NO-GO",
              "note": "A GO still needs the live check: the market's price of the picked spread at least 80% of the model's.",
              "put_spread": all_, "since_2019": recent}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    keys = ("trades", "mean_return", "mean_return_ci", "win_share", "worst", "years_positive", "fund_at_2pct_risk", "fund_at_5pct_risk")
    print(report["backtest_verdict"], "all", {k: all_.get(k) for k in keys})
    print("since 2019", {k: recent.get(k) for k in keys})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
