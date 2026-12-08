"""Early profit-taking on the index put spreads (docs/fund.md, Taking profit early on the put spreads).

The published put-spread tests sell one spread at a time per index and hold it 21 sessions to expiry. This test
prices the held spread at every later close (Black-76 at that day's volatility over the sessions left, the tests'
half-spreads) and closes it once closing keeps at least half of the most it can earn, after paying the fund's 2%
charges per rupee at risk again; a new spread is then sold at the same close by the unchanged rule. The baseline is
the same simulation with no early close. Pre-registered 2026-12-08, before any result.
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
from statistics import fmean
from typing import Callable, NamedTuple, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyzing_llm_rationale import fund_options as fo  # noqa: E402
from analyzing_llm_rationale import index_forecast as ifc  # noqa: E402


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bank = _module("fund_banknifty_put_eval")
ndx = _module("fund_ndx_put_eval")
nifty = bank.nifty
H = nifty.H
TAKE = 0.5
SHARE = 0.05
THROUGH = date(2026, 12, 4)
DRAWS, SEED = 4000, 20261208
MIN_YEARLY_GAIN = 0.01
MAX_DEEPER_FALL = 0.02


class Index(NamedTuple):
    """One index as its published test trades it."""
    name: str
    closes: list[tuple[date, float]]
    vol: Callable[[int], Optional[float]]  # annual volatility (percent) at the close of session i
    entry: Callable[[int], Optional[dict]]  # the spread the published rule sells at session i, or None
    half: Callable[[float, float], float]  # half-spread for a leg: (mid, forward) -> points
    start: int


def leg_quotes(s: fo.Structure, forward: float, vol: float, sessions_left: int,
               half: Callable[[float, float], float]) -> dict[str, dict]:
    sd = vol / 100 * math.sqrt(sessions_left / 252)
    out = {}
    for leg in s.legs:
        mid = nifty.black(forward, leg.strike, sd, leg.type)
        h = half(mid, forward)
        out[leg.key] = {"bid": max(mid - h, 0.0), "ask": mid + h, "last": mid, "source": "book"}
    return out


def close_value(s: fo.Structure, forward: float, vol: float, sessions_left: int,
                half: Callable[[float, float], float]) -> Optional[float]:
    """What selling the structure back fetches at a close (each leg at its bid or ask)."""
    q = s.quote(leg_quotes(s, forward, vol, sessions_left, half))
    return q["bid"] if q else None


def early_net(value: float, cost: float) -> float:
    """Net return per rupee at risk when closed early: charges paid at the sale and again at the close."""
    return (value - cost - 2 * nifty.orch.OPTION_COST * cost) / cost


def max_net(s: fo.Structure, cost: float) -> float:
    """The most a spread can earn per rupee at risk, held to expiry."""
    return (s.const - cost - nifty.orch.OPTION_COST * cost) / cost


def simulate(ix: Index, take: Optional[float]) -> list[dict]:
    """One spread at a time; with ``take`` a spread closes once it keeps that share of its most."""
    trades, i, n = [], ix.start, len(ix.closes)
    while i + H < n:
        entry = ix.entry(i)
        if entry is None:
            i += H
            continue
        s, cost = entry["structure"], entry["cost"]
        exit_i, ret, early = i + H, None, False
        if take is not None and max_net(s, cost) > 0:  # a spread whose credit can't beat its charges is held
            target = take * max_net(s, cost)
            for j in range(i + 1, i + H):
                v = ix.vol(j)
                if not v:
                    continue
                value = close_value(s, ix.closes[j][1], v, i + H - j, ix.half)
                if value is not None and early_net(value, cost) >= target:
                    exit_i, ret, early = j, early_net(value, cost), True
                    break
        if ret is None:
            ret = nifty.net_return(entry, ix.closes[i + H][1])
        trades.append({"sold": ix.closes[i][0].isoformat(), "closed": ix.closes[exit_i][0].isoformat(),
                       "sessions": exit_i - i, "early": early, "cost": round(cost, 4), "return": round(ret, 6)})
        i = exit_i
    return trades


def yearly(trades: list[dict]) -> dict[int, float]:
    out: dict[int, float] = {}
    for t in trades:
        y = int(t["closed"][:4])
        out[y] = out.get(y, 0.0) + t["return"]
    return out


def fund_path(trades: list[dict], share: float) -> dict:
    equity, peak, worst = 1.0, 1.0, 0.0
    for t in sorted(trades, key=lambda t: t["closed"]):
        equity *= 1 + share * t["return"]
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1)
    if not trades:
        return {"annual_return": None, "largest_fall": 0.0}
    years = (date.fromisoformat(max(t["closed"] for t in trades)) - date.fromisoformat(min(t["sold"] for t in trades))).days / 365.25
    return {"annual_return": round(equity ** (1 / years) - 1, 4) if years > 0 and equity > 0 else None,
            "largest_fall": round(worst, 4)}


def summary(trades: list[dict]) -> dict:
    r = [t["return"] for t in trades]
    y = yearly(trades)
    return {"trades": len(trades), "early_closes": sum(t["early"] for t in trades),
            "mean_sessions": round(fmean(t["sessions"] for t in trades), 2) if trades else None,
            "mean_return": round(fmean(r), 5) if r else None, "win_share": round(fmean(x > 0 for x in r), 4) if r else None,
            "worst": round(min(r), 4) if r else None, "years": len(y), "mean_yearly_sum": round(fmean(y.values()), 5) if y else None,
            f"fund_at_{int(SHARE * 100)}pct_risk": fund_path(trades, SHARE)}


def year_differences(hold: list[dict], take: list[dict]) -> list[float]:
    a, b = yearly(hold), yearly(take)
    return [b.get(y, 0.0) - a.get(y, 0.0) for y in sorted(set(a) | set(b))]


def boot(diffs: list[float]) -> list[float]:
    rng, n, out = random.Random(SEED), len(diffs), []
    for _ in range(DRAWS):
        out.append(fmean(diffs[rng.randrange(n)] for _ in range(n)))
    out.sort()
    return [round(out[int(0.025 * DRAWS)], 5), round(out[int(0.975 * DRAWS) - 1], 5)]


def verdict(groups: dict[str, dict], ci: list[float]) -> str:
    gain = all(g["take"]["mean_yearly_sum"] - g["hold"]["mean_yearly_sum"] >= MIN_YEARLY_GAIN for g in groups.values())
    key = f"fund_at_{int(SHARE * 100)}pct_risk"
    fall = all(g["take"][key]["largest_fall"] >= g["hold"][key]["largest_fall"] - MAX_DEEPER_FALL for g in groups.values())
    return "GO" if gain and ci[0] > 0 and fall else "NO-GO"


def _start(closes: list[tuple[date, float]], have: set[date]) -> int:
    return next(j for j in range(len(closes)) if j >= ifc.WARMUP_SESSIONS + 260 and closes[j][0] in have)


def indices(ser: dict[str, list[tuple[date, float]]], ndxc: list[tuple[date, float]], vxn: list[tuple[date, float]]) -> list[Index]:
    vix_by_day, vxn_by_day = dict(ser["vix"]), dict(vxn)
    nif, bnk = ser["nifty"], ser["banknifty"]

    def nifty_half(mid: float, _forward: float) -> float:
        return max(nifty.MIN_HALF_SPREAD, nifty.HALF_SPREAD_SHARE * mid)

    def share_half(mid: float, forward: float) -> float:
        return max(ndx.MIN_HALF_SHARE * forward, nifty.HALF_SPREAD_SHARE * mid)

    def nifty_entry(i: int) -> Optional[dict]:
        day, spot = nif[i]
        v = vix_by_day.get(day)
        dist = nifty.model_distribution(nif[: i + 1], [x for x in ser["vix"] if x[0] <= day]) if v else None
        return nifty.decide(dist, spot, v)["legs"].get("put_spread") if dist else None

    ratio_cache: dict[date, Optional[float]] = {}

    def ratio(day: date) -> Optional[float]:
        if day not in ratio_cache:
            ratio_cache[day] = bank.vol_ratio(bnk, nif, day)
        return ratio_cache[day]

    def bank_vol(i: int) -> Optional[float]:
        day = bnk[i][0]
        v, r = vix_by_day.get(day), ratio(day)
        return v * r if v and r else None

    def bank_entry(i: int) -> Optional[dict]:
        day, spot = bnk[i]
        vol = bank_vol(i)
        dist = nifty.model_distribution(bnk[: i + 1], [x for x in ser["vix"] if x[0] <= day]) if vol else None
        return bank._put(ndx.decide(dist, spot, vol)) if dist else None

    def ndx_entry(i: int) -> Optional[dict]:
        day, spot = ndxc[i]
        v = vxn_by_day.get(day)
        dist = nifty.model_distribution(ndxc[: i + 1], [x for x in vxn if x[0] <= day]) if v else None
        return ndx.decide(dist, spot, v).get("put_spread") if dist else None

    return [
        Index("Nifty", nif, lambda i: vix_by_day.get(nif[i][0]), nifty_entry, nifty_half, _start(nif, set(vix_by_day))),
        Index("Bank Nifty", bnk, bank_vol, bank_entry, share_half, _start(bnk, set(vix_by_day))),
        Index("Nasdaq-100", ndxc, lambda i: vxn_by_day.get(ndxc[i][0]), ndx_entry, share_half, nifty.ifc.WARMUP_SESSIONS + 260),
    ]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "put_takeprofit_eval")
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "fund_put_takeprofit_eval.json")
    ap.add_argument("--through", type=date.fromisoformat, default=THROUGH)
    args = ap.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    ser = {}
    for name, key in (("banknifty", bank.BANK_KEY), ("nifty", ifc.INDICES[0][1]), ("vix", ifc.VIX_KEY)):
        path = args.cache / f"{name}.json"
        if not path.is_file():
            path.write_text(json.dumps([(d.isoformat(), c) for d, c in ifc.daily_closes(key, ifc.HISTORY_START, args.through)]))
        ser[name] = [(date.fromisoformat(d), float(c)) for d, c in json.loads(path.read_text()) if date.fromisoformat(d) <= args.through]
    fred = {}
    for name in ("ndx", "vxn"):
        path = args.cache / f"{name}.json"
        if not path.is_file():
            path.write_text(json.dumps([(d.isoformat(), c) for d, c in ndx.fred(ndx.SERIES[name])]))
        fred[name] = [(date.fromisoformat(d), float(c)) for d, c in json.loads(path.read_text()) if date.fromisoformat(d) <= args.through]
    have = {d for d, _v in fred["vxn"]}
    ndxc = [(d, c) for d, c in fred["ndx"] if d in have]
    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "rule": "docs/fund.md, Taking profit early on the put spreads (pre-registered 2026-12-08)",
              "take": TAKE, "through": args.through.isoformat(), "groups": {}}
    diffs: list[float] = []
    for ix in indices(ser, ndxc, fred["vxn"]):
        hold, take = simulate(ix, None), simulate(ix, TAKE)
        d = year_differences(hold, take)
        diffs += d
        report["groups"][ix.name] = {"hold": summary(hold), "take": summary(take),
                                     "yearly_gain": round(fmean(d), 5), "years": len(d)}
        print(ix.name, json.dumps(report["groups"][ix.name]))
    ci = boot(diffs)
    report["pooled_yearly_gain_ci95"] = ci
    report["verdict"] = verdict(report["groups"], ci)
    print("pooled yearly gain 95%", ci, report["verdict"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
