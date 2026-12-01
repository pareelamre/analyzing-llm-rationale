"""Scores part A (trades) and part B (live books) of the check, by the README. Reads private files; prints totals only.

Committed before part A was scored. Part B's numbers had been seen by then.
"""
import json
import os
from collections import defaultdict

import numpy as np

R = os.path.expanduser("~/local-llm/market-archive/check")
DRAWS, SEED = 4000, 20261201


def main():
    rows, n, untraded, miss, deep, dollars = [], 0, 0, 0, 0, []
    for line in open(f"{R}/trades.jsonl"):
        b = json.loads(line)
        n += 1
        if b.get("miss"):
            miss += 1
            continue
        deep += bool(b.get("deep"))
        # [time, taker side, outcome index (0 Yes, 1 No), price, size]
        no = [(t, p if o == 1 else 1 - p, s) for t, side, o, p, s in b["trades"] if (side, o) in (("BUY", 1), ("SELL", 0))]
        if not no:
            untraded += 1
            continue
        c = min(no)[1]                                     # the first such trade
        cost = c + 0.05 * c * (1 - c)
        if cost <= 0:
            continue
        dollars.append(sum(q * s for _, q, s in no))
        rows.append(((0.0 if b["y"] else 1.0) / cost - 1.0, b["event"], (b["topic"], b["day"]), cost - (1 - b["p"] + 0.02), b["day"]))
    print("A questions", n, "no condition or feed", miss, "too deep to page", deep, "nobody bought No in the 24 hours", untraded, "bets", len(rows))
    x = np.array([r[0] for r in rows])
    by = defaultdict(list)
    for r in rows:
        by[r[2]].append(r[0])
    sums, counts = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
    pick = np.random.default_rng(SEED).integers(0, len(sums), (DRAWS, len(sums)))
    lo, hi = np.percentile(sums[pick].sum(1) / counts[pick].sum(1), [2.5, 97.5])
    gap = np.array([r[3] for r in rows])
    events, days = len({r[1] for r in rows}), len({r[4] for r in rows})
    print(f"A return {x.mean():+.4f} per dollar, 95% [{lo:+.4f}, {hi:+.4f}], events {events}, days {days}")
    print("A real cost above the assumed one, quartiles", np.percentile(gap, [25, 50, 75]).round(3), "dollars of No bought in the 24 hours, quartiles", np.percentile(dollars, [25, 50, 75]).round(0))
    a_ok = x.mean() > 0 and lo > 0 and events >= 200 and days >= 60
    d = json.load(open(f"{R}/books.json"))
    t = [z for z in d if z["cost50"] is not None]
    g = np.array([z["cost50"] - z["assumed"] for z in t])
    spread = [(1 if z["ask"] is None else z["ask"]) - (z["bid"] or 0) for z in d]
    print("B questions", len(d), "with $50 of No on offer", len(t), "median spread", round(float(np.median(spread)), 3), "real cost above assumed: median", round(float(np.median(g)), 3), "share within 5 cents", round(float((g <= 0.05).mean()), 3))
    b_ok = float(np.median(g)) <= 0.05
    print("A", "holds" if a_ok else "fails", "| B", "holds" if b_ok else "fails", "->", "GO ON" if a_ok and b_ok else "NO LEAD")


if __name__ == "__main__":
    main()
