#!/usr/bin/env python3
"""The live check of the weekly put-spread test (docs/fund.md, "Weekly Nifty put spreads", 2026-12-06).

The spread the weekly rule would sell now on Nifty's weekly options, picked as the sleeve picks it (index
model at the 5-session horizon, fund_options), and its credit at the market's prices against Black-76 at
India VIX, the backtest's pricing. PASS if the market's credit is at least 80% of the model's.
Usage: fund_weekly_put_live_check.py [--label preview]  (prints JSON; writes reports/fund_weekly_put_live_check.json)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


from analyzing_llm_rationale import fund_options as fo  # noqa: E402
from analyzing_llm_rationale import fund_universe as fu  # noqa: E402
from analyzing_llm_rationale import index_forecast as ifc  # noqa: E402

TARGET, LOW, HIGH = 5.0, 3.0, 8.0
PASS_SHARE = 0.80


def black_put(forward: float, strike: float, sd: float) -> float:
    if sd <= 0:
        return max(strike - forward, 0.0)
    d1 = math.log(forward / strike) / sd + sd / 2
    n = NormalDist().cdf
    return strike * n(-(d1 - sd)) - forward * n(-d1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", default="live check")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fund_weekly_put_live_check.json")
    args = ap.parse_args(argv)
    now = datetime.now(timezone.utc)
    forecast = json.loads((ROOT / "static" / "index_forecast_live.json").read_text())
    fc = {f["name"]: f for f in forecast["indices"]}["Nifty 50"]
    quote_fn, source = fo.quote_source(os.environ.get("UPSTOX_ANALYTICS_TOKEN", "").strip() or None, now=now)
    name, spot_key = fo.INDEX_OPTIONS["NIFTY"]
    spot_q = quote_fn([spot_key]).get(spot_key) or {}
    spot = spot_q["last"]
    priced_at = datetime.fromisoformat(spot_q["at"]) if spot_q.get("at") else now
    holidays = [datetime.fromisoformat(d).date() for d in forecast.get("holidays") or []]
    chains = fo.option_contracts(fu.upstox_options("NSE"), "NIFTY", priced_at.astimezone(fo.IST).date())
    band = [(abs(tau - TARGET), e, tau) for e in chains if LOW <= (tau := fo.sessions_left(priced_at, e, holidays)) <= HIGH]
    _gap, expiry, tau = min(band)
    levels_p = [float(x) for x in (forecast.get("model") or {}).get("quantiles") or (0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95)]
    levels, returns = fo.return_quantiles(fc["horizons"], float(fc["close"]), tau, levels_p)
    wanted = fo._wanted(chains[expiry], spot, fo.Distribution(levels, returns, spot, spot))
    raw = quote_fn([c["instrument_key"] for c in wanted])
    forward, parity = fo._forward(wanted, raw, spot)
    dist = fo.Distribution(levels, returns, spot, forward)
    s = next(c for c in fo.candidate_structures(wanted, forward, dist) if c.kind == "put_spread")
    vix = ifc.daily_closes(ifc.VIX_KEY, priced_at.date().replace(day=1) if priced_at.day > 7 else priced_at.date().replace(month=priced_at.month - 1 or 12), priced_at.date())[-1]
    sd = vix[1] / 100 * math.sqrt(tau / 252)
    legs = []
    for leg in s.legs:
        q = raw.get(leg.key) or {}
        mid = (q["bid"] + q["ask"]) / 2 if q.get("bid") is not None and q.get("ask") is not None else q.get("last")
        legs.append({"strike": leg.strike, "sign": leg.sign, "market": mid, "last": q.get("last"), "model": black_put(forward, leg.strike, sd),
                     "volume": q.get("volume")})
    market = -sum(lg["sign"] * lg["market"] for lg in legs)
    model = -sum(lg["sign"] * lg["model"] for lg in legs)
    out = {"label": args.label, "at": now.isoformat(timespec="seconds"), "priced_at": priced_at.isoformat(), "prices": source,
           "spot": spot, "forward": round(forward, 1), "expiry": expiry.isoformat(), "sessions_left": round(tau, 2), "india_vix": vix,
           "legs": legs, "market_credit": round(market, 2), "model_credit": round(model, 2),
           "share": round(market / model, 3) if model > 0 else None}
    out["verdict"] = "PASS" if out["share"] is not None and out["share"] >= PASS_SHARE else "FAIL"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
