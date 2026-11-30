"""Scores the price-bias test by its README. Reads the private archive; prints totals only."""
import json
import math
import os
from collections import defaultdict
from datetime import datetime

import numpy as np

R = os.path.expanduser("~/local-llm/market-archive")
AGES, EDGES = (1, 7, 28), (2, 5, 10, 20, 35, 50, 65, 80, 90, 95, 98)
SPLIT = datetime.fromisoformat("2026-06-01T00:00:00+00:00").timestamp()
MIN_EVENTS, MIN_DAYS, MIN_RETURN, FDR, DRAWS, SEED = 300, 60, 0.02, 0.05, 4000, 20261130


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def band(p):
    for lo, hi in zip(EDGES, EDGES[1:]):
        if lo <= p * 100 < hi:
            return lo
    return None


def bets(venue):
    """(cell, event, cluster, test, net return per dollar) for every question, age and side."""
    sample = {q["id"]: q for q in json.load(open(f"{R}/sample_{venue}.json"))}
    seen, out, stats = set(), [], defaultdict(int)
    for line in open(f"{R}/prices_{venue}.jsonl"):
        r = json.loads(line)
        if r["id"] in seen or r["id"] not in sample:
            continue
        seen.add(r["id"])
        q = sample[r["id"]]
        opened, closed = ts(q["opened"]), ts(q["closed"])
        for age in AGES:
            # The first daily close at or after that age, if the question was still open then.
            row = next((x for x in sorted(r["h"]) if opened + age * 86400 <= x[0] < opened + (age + 1) * 86400), None)
            if row is None or row[0] >= closed:
                continue
            if venue == "poly":
                p = row[1]
                buy = {"yes": p + 0.02, "no": 1 - p + 0.02}
            else:
                _, _, bid, ask, vol = row
                if bid is None or ask is None or bid <= 0 or ask >= 1 or ask - bid > 0.10 + 1e-9:
                    stats["no book"] += 1
                    continue
                if (vol or 0) < 50 or sum(x[4] or 0 for x in r["h"] if x[0] <= row[0]) < 100:
                    stats["thin"] += 1
                    continue
                p = (bid + ask) / 2
                buy = {"yes": ask + 0.07 * ask * (1 - ask), "no": (1 - bid) + 0.07 * bid * (1 - bid)}
            b = band(p)
            if b is None:
                continue
            cluster = (venue, q["topic"], q["closed"][:10])
            for side, cost in buy.items():
                if cost < 1:
                    won = q["y"] == (1 if side == "yes" else 0)
                    out.append(((venue, q["topic"], age, b, side), q["event"], cluster, closed >= SPLIT, (1.0 if won else 0.0) / cost - 1.0))
    print(venue, "questions", len(seen), "bets", len(out), dict(stats))
    return out


def clustered(rows):
    """Mean return, its cluster-robust standard error, events, clusters."""
    x = np.array([r[4] for r in rows])
    m = x.mean()
    by = defaultdict(float)
    for r, v in zip(rows, x):
        by[r[2]] += v - m
    g = len(by)
    se = math.sqrt(sum(v * v for v in by.values()) * g / max(g - 1, 1)) / len(x)
    return m, se, len({r[1] for r in rows}), g


def main():
    cells = defaultdict(lambda: ([], []))
    for venue in ("poly", "kalshi"):
        for b in bets(venue):
            cells[b[0]][b[3]].append(b)
    tested = []
    for cell, (fit, test) in cells.items():
        if not fit:
            continue
        m, se, events, days = clustered(fit)
        if events >= MIN_EVENTS and days >= MIN_DAYS and se > 0:
            tested.append((0.5 * math.erfc(m / se / math.sqrt(2)), m, se, events, days, cell, test))
    tested.sort(key=lambda t: t[0])
    k = max([i + 1 for i, t in enumerate(tested) if t[0] <= FDR * (i + 1) / len(tested)], default=0)
    chosen = [t for t in tested[:k] if t[1] >= MIN_RETURN]
    print("cells", len(cells), "big enough to judge", len(tested), "pass the false-discovery rate", k, "chosen", len(chosen))
    print("mean fit return over all judged cells", round(float(np.mean([t[1] for t in tested])), 4))
    for t in tested[:15]:
        mt = clustered(t[6]) if t[6] else (float("nan"), 0, 0, 0)
        print("  ", t[5], f"p {t[0]:.5f} fit {t[1]:+.3f} (se {t[2]:.3f}, {t[3]} events, {t[4]} days) | test {mt[0]:+.3f} ({mt[2]} events)", "CHOSEN" if t in chosen else "")
    if not chosen:
        print("NO LEAD: no cell chosen")
        return
    rows = [b for t in chosen for b in t[6]]
    if not rows:
        print("NO PASS: no test bets")
        return
    m, se, events, days = clustered(rows)
    by = defaultdict(list)
    for r in rows:
        by[r[2]].append(r[4])
    sums, counts = np.array([sum(v) for v in by.values()]), np.array([len(v) for v in by.values()])
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, len(sums), (DRAWS, len(sums)))
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ok = m > 0 and lo > 0 and events >= 200 and days >= 60
    print(f"TEST pooled: return {m:+.4f} per dollar, 95% [{lo:+.4f}, {hi:+.4f}], bets {len(rows)}, events {events}, days {days}")
    print("PASS" if ok else "NO PASS")


if __name__ == "__main__":
    main()
