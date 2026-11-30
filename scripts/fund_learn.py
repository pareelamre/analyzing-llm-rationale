#!/usr/bin/env python3
"""Foresea's weekly learning step (docs/fund.md, "Learning every week").

Refits the fund's blended odds on every market settled so far and keeps the new fit only if it beats the one in
use on markets neither of them was fitted on. Then writes what the model got wrong lately, by topic,
and what the fund lost money on, for the next tests. Runs in GitHub Actions on a copy of the track-record store;
it never changes a trading rule, only the numbers in configs/fund_blend.json, and only when the test says so.

Usage: python scripts/fund_learn.py STORE.duckdb [--today YYYY-MM-DD] [--dry-run]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyzing_llm_rationale import fund_orchestrator as orch  # noqa: E402

BLEND = ROOT / "configs" / "fund_blend.json"
OUT = ROOT / "reports" / "learning"
#: Both fits are judged on markets that settled after the blend in use was fitted: the newest half of them, at
#: least MIN_HOLDOUT. Fewer than that and nothing changes.
HOLDOUT_SHARE, MIN_HOLDOUT = 0.50, 60
#: The new fit must beat the one in use by this much Brier, and be better in this share of bootstrap draws.
MIN_GAIN, MIN_PROB, DRAWS, SEED = 0.0005, 0.90, 2000, 20261201


def _trainer():
    spec = importlib.util.spec_from_file_location("train_fund_blend", ROOT / "scripts" / "train_fund_blend.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def probability(params: dict[str, Any], row: dict) -> float:
    return orch.blend_probability(row["p"], row["m"], params)


def per_market(rows: list[dict], value) -> dict[str, float]:
    """Market -> its mean squared error, so a market with many snapshots counts once."""
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["market"], []).append((value(r) - r["y"]) ** 2)
    return {m: float(np.mean(v)) for m, v in by.items()}


def split(rows: list[dict], after: str = "") -> tuple[list[dict], list[dict], int]:
    """Fit rows, hold-out rows and how many markets settled after ``after``, the last day the blend in use was
    fitted on. Only those can be held out: on any earlier one the blend in use has already seen the answer."""
    last: dict[str, str] = {}
    for r in rows:
        last[r["market"]] = max(last.get(r["market"], ""), r["resolved"])
    # A market seen by the fit in use may get later snapshots; its first settlement day decides.
    first: dict[str, str] = {}
    for r in rows:
        first[r["market"]] = min(first.get(r["market"], r["resolved"]), r["resolved"])
    new = sorted((m for m in last if not after or first[m][:10] > after), key=lambda m: last[m])
    hold = set(new[-max(MIN_HOLDOUT, int(round(HOLDOUT_SHARE * len(new)))):]) if len(new) >= MIN_HOLDOUT else set()
    return [r for r in rows if r["market"] not in hold], [r for r in rows if r["market"] in hold], len(new)


def compare(current: dict[str, Any], refit: dict[str, Any], holdout: list[dict]) -> dict[str, Any]:
    old, new = per_market(holdout, lambda r: probability(current, r)), per_market(holdout, lambda r: probability(refit, r))
    price = per_market(holdout, lambda r: r["m"])
    diff = np.array([new[m] - old[m] for m in old])
    rng = np.random.default_rng(SEED)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(DRAWS)]
    gain = -float(diff.mean())
    return {"holdout_markets": len(old), "brier_price": round(float(np.mean(list(price.values()))), 5),
            "brier_in_use": round(float(np.mean(list(old.values()))), 5), "brier_new": round(float(np.mean(list(new.values()))), 5),
            "gain": round(gain, 5), "share_better": round(float(np.mean(np.array(boots) < 0)), 4),
            "adopt": bool(gain >= MIN_GAIN and float(np.mean(np.array(boots) < 0)) >= MIN_PROB)}


def weak_spots(con, today: date) -> list[dict]:
    """Domains where the model is worse than the price on markets settled in the last 60 days."""
    try:
        rows = con.execute("""
            SELECT domain, count(DISTINCT platform || ':' || ident) AS n,
                   avg((model_probability - outcome) * (model_probability - outcome)) AS model,
                   avg((market_probability - outcome) * (market_probability - outcome)) AS price
            FROM forecast_snapshot
            WHERE resolved AND outcome IS NOT NULL AND model IS NOT NULL AND model != 'crowd-follow'
              AND model_probability IS NOT NULL AND market_probability IS NOT NULL AND resolved_ts >= ?
            GROUP BY domain HAVING count(DISTINCT platform || ':' || ident) >= 5""",
                           [(today - timedelta(days=60)).isoformat()]).fetchall()
    except Exception as exc:  # aqg: the report is a summary; a missing column must not stop the refit
        return [{"domain": "(unavailable)", "note": f"{type(exc).__name__}"}]
    out = [{"domain": r[0], "markets": int(r[1]), "model_brier": round(float(r[2]), 4), "price_brier": round(float(r[3]), 4),
            "worse_than_price": round(float(r[2] - r[3]), 4)} for r in rows]
    return sorted(out, key=lambda r: -r["worse_than_price"])


def fund_losses(board: dict[str, Any], now: datetime) -> list[dict]:
    out = []
    for t in board.get("trades") or []:
        ts = datetime.fromisoformat(str(t.get("ts")).replace("Z", "+00:00"))
        pnl = float(t.get("realized_pnl_usd") or 0.0)
        if pnl <= -5.0 and now - ts <= timedelta(days=7):
            out.append({"when": str(t["ts"])[:10], "label": t.get("label"), "side": t.get("side"), "purpose": t.get("purpose"),
                        "pnl_usd": round(pnl, 2), "analyst": max(t.get("attribution") or {"unknown": 1}, key=(t.get("attribution") or {"unknown": 1}).get)})
    return sorted(out, key=lambda r: r["pnl_usd"])


def write_report(result: dict[str, Any], weak: list[dict], losses: list[dict], today: date) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{today.isoformat()}.json").write_text(json.dumps({"date": today.isoformat(), "blend": result, "weak_domains": weak,
                                                                "fund_losses_7d": losses}, indent=2) + "\n")
    c = result
    if c.get("holdout_markets"):
        judged = (f"On the {c['holdout_markets']} newest settled markets, which neither fit has seen, Brier {c.get('brier_in_use')} in use, "
                  f"{c.get('brier_new')} new, price alone {c.get('brier_price')} (better in {c.get('share_better')} of draws; "
                  f"the bar is {MIN_GAIN} and {MIN_PROB}).")
    else:
        judged = f"Not judged: {c.get('reason', 'no settled markets')}."
    lines = [f"# What Foresea learned, week to {today.isoformat()}", "",
             f"**Blended odds:** {'new fit adopted' if c.get('adopt') else 'kept as they were'}. {judged}", "",
             "**Where the model is worse than the price** (markets settled in 60 days):"]
    lines += [f"- {w['domain']}: {w.get('markets')} markets, model {w.get('model_brier')} against price {w.get('price_brier')}" for w in weak[:8] if w.get("worse_than_price", 0) > 0] or ["- none with five or more settled markets"]
    lines += ["", "**What the fund lost money on this week:**"]
    lines += [f"- {x['when']} {x['side']} {str(x['label'])[:70]}: {x['pnl_usd']:+.2f} ({x['analyst']}, {x['purpose']})" for x in losses[:6]] or ["- nothing over $5"]
    lines += ["", "*Only the blend's numbers can change here, and only when the new fit wins on markets it was not fitted on. "
              "Every other lesson becomes a test before it becomes a rule.*", ""]
    (OUT / "latest.md").write_text("\n".join(lines))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("store", type=Path)
    ap.add_argument("--today", type=date.fromisoformat, default=None)
    ap.add_argument("--dry-run", action="store_true", help="report only; never write configs/fund_blend.json")
    args = ap.parse_args(argv)
    import duckdb

    trainer = _trainer()
    today = args.today or datetime.now(timezone.utc).date()
    rows = trainer.load(args.store)
    current = json.loads(BLEND.read_text(encoding="utf-8"))
    since = str((current.get("trained_on") or {}).get("resolved_through") or "")
    fit_rows, holdout, fresh = split(rows, since)
    result: dict[str, Any] = {"markets": len({r["market"] for r in rows}), "fitted_on": len({r["market"] for r in fit_rows}),
                              "in_use_fitted_through": since, "settled_since": fresh}
    if not holdout or not fit_rows:
        result.update(adopt=False, reason=f"{fresh} markets settled since the blend in use was fitted; {MIN_HOLDOUT} are needed to judge")
    else:
        model = trainer.fit(fit_rows)
        candidate = {**current, "coef": [round(float(c), 6) for c in model.coef_[0]], "intercept": round(float(model.intercept_[0]), 6)}
        result.update(compare(current, candidate, holdout))
        if result["adopt"] and not args.dry_run:
            final = trainer.fit(rows)
            new = {**current, "coef": [round(float(c), 6) for c in final.coef_[0]], "intercept": round(float(final.intercept_[0]), 6),
                   "trained_on": {"markets": result["markets"], "snapshots": len(rows), "resolved_through": max(r["resolved"] for r in rows)[:10]},
                   "time_split_test": {"learned": today.isoformat(), **{k: v for k, v in result.items() if k != "adopt"}},
                   "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            if any(not math.isfinite(x) for x in [*new["coef"], new["intercept"]]):
                result.update(adopt=False, reason="fit is not finite")
            else:
                BLEND.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    con = duckdb.connect(str(args.store), read_only=True)
    weak = weak_spots(con, today)
    con.close()
    board_path = ROOT / "static" / "fund_live.json"
    board = json.loads(board_path.read_text()) if board_path.exists() else {}
    losses = fund_losses(board, datetime.now(timezone.utc))
    write_report(result, weak, losses, today)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
