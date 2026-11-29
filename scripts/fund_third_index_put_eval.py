#!/usr/bin/env python3
"""The pre-registered third-index put-spread test (docs/fund.md, "A third index for put spreads").

The Bank Nifty test's rule, unchanged, on Nifty Financial Services and Nifty Next 50: same decision
days' rule, index model, strikes, Black-76 pricing at India VIX times the realized-volatility ratio,
costs and charges. Writes reports/fund_third_index_put_eval.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from datetime import date, datetime, timezone
from pathlib import Path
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
nifty = bank.nifty

CANDIDATES = {"FINNIFTY": ("Nifty Financial Services", "NSE_INDEX|Nifty Fin Service"),
              "NIFTYNXT50": ("Nifty Next 50", "NSE_INDEX|Nifty Next 50")}
THROUGH = date(2026, 11, 27)
#: Two candidates are tested, so each must clear a 97.5% interval (Bonferroni).
LEVEL = 0.975


def interval(rets: list[float], level: float = LEVEL, draws: int = 2000, seed: int = 20261129) -> list[float]:
    rng = random.Random(seed)
    n = len(rets)
    means = sorted(sum(rng.choices(rets, k=n)) / n for _ in range(draws))
    tail = (1 - level) / 2
    return [round(means[int(tail * draws)], 5), round(means[min(draws - 1, int((1 - tail) * draws))], 5)]


def on_days(index: list, nif: list, vix: list, days: list[str]) -> dict[str, float]:
    """The index's put-spread return on the given decision days (the candidate's), as ``bank.run`` prices it."""
    vix_by_day, pos, out = dict(vix), {d.isoformat(): k for k, (d, _c) in enumerate(index)}, {}
    for day in days:
        d = date.fromisoformat(day)
        k = pos.get(day)
        if k is None or k + nifty.H >= len(index):
            continue
        ratio, v = bank.vol_ratio(index, nif, d), vix_by_day.get(d)
        dist = nifty.model_distribution(index[: k + 1], [x for x in vix if x[0] <= d]) if ratio and v else None
        entry = bank.ndx.decide(dist, index[k][1], v * ratio).get("put_spread") if dist is not None else None
        if entry:
            out[day] = nifty.net_return(entry, index[k + nifty.H][1])
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "third_index_put_eval")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fund_third_index_put_eval.json")
    ap.add_argument("--through", type=date.fromisoformat, default=THROUGH)
    args = ap.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    keys = {"nifty": ifc.INDICES[0][1], "vix": ifc.VIX_KEY, "banknifty": bank.BANK_KEY,
            **{s: key for s, (_n, key) in CANDIDATES.items()}}
    series = {}
    for name, key in keys.items():
        path = args.cache / f"{name}.json"
        if not path.is_file():
            path.write_text(json.dumps([(d.isoformat(), c) for d, c in ifc.daily_closes(key, ifc.HISTORY_START, args.through)]))
        series[name] = [(date.fromisoformat(d), float(c)) for d, c in json.loads(path.read_text())
                        if date.fromisoformat(d) <= args.through]
    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "rule": "docs/fund.md, A third index for put spreads (pre-registered 2026-11-29)", "level": LEVEL, "candidates": {}}
    for sym, (label, _key) in CANDIDATES.items():
        trades = bank.run(series[sym], series["nifty"], series["vix"])
        rets = [t["return"] for t in trades["put_spread"]]
        ci = interval(rets) if len(rets) >= 2 else None
        summ = nifty.summary(trades["put_spread"])
        both = {}
        days = [t["day"] for t in trades["put_spread"]]
        nifty_days = {t["day"]: t["return"] for t in trades["nifty"]}
        for other, by_day in (("banknifty", on_days(series["banknifty"], series["nifty"], series["vix"], days)),
                              ("nifty", nifty_days)):
            pair = [(t["return"], by_day[t["day"]]) for t in trades["put_spread"] if t["day"] in by_day]
            rho = bank.correlation([a for a, _ in pair], [b for _, b in pair])
            both[other] = {"decisions": len(pair), "rho": round(rho, 4) if rho is not None else None}
        go = summ.get("trades", 0) >= nifty.MIN_TRADES and ci is not None and ci[0] > 0
        report["candidates"][sym] = {"label": label, "verdict": "GO" if go else "NO-GO", "ci97_5": ci, "correlation": both, **summ,
                                     "unscaled_india_vix": nifty.summary(trades["unscaled"])}
        r = report["candidates"][sym]
        print(sym, r["verdict"], {k: r.get(k) for k in ("trades", "first", "last", "mean_return", "ci97_5", "stdev", "win_share", "worst", "years_positive")}, both)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
