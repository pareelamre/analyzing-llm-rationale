"""Score the paper-training test (rules: docs/research/paper-training-test-2026-11-29/README.md)."""
import json, re, sys
from collections import defaultdict
import numpy as np
res, questions = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
q = {x["id"]: x for x in questions}
def stem(t): return " ".join(re.sub(r"[\d.,$%#]+", "#", t.lower()).split()[:6])
def boot(d, groups, n=10000):
    rng = np.random.default_rng(20261129); keys = sorted(set(groups)); idx = defaultdict(list)
    for i, g in enumerate(groups): idx[g].append(i)
    sums = np.array([d[idx[k]].sum() for k in keys]); cnt = np.array([len(idx[k]) for k in keys])
    pick = rng.integers(0, len(keys), (n, len(keys)))
    m = sums[pick].sum(1) / cnt[pick].sum(1)
    return np.percentile(m, [2.5, 97.5]), len(keys)
out = {}
for key in ("p", "logit_p"):
    b = {r["id"]: r for r in res["base"]}; t = {r["id"]: r for r in res["trained"]}
    ids = [i for i in b if i in t and i in q]
    for name, sel in (("all", ids), ("fund", [i for i in ids if q[i]["fund"]])):
        y = np.array([q[i]["outcome"] for i in sel], float)
        pb = np.array([b[i][key] for i in sel]); pt = np.array([t[i][key] for i in sel])
        d = (pt - y) ** 2 - (pb - y) ** 2
        (lo, hi), k = boot(d, [stem(q[i]["question"]) for i in sel])
        print(f"{key:8s} {name:5s} n={len(sel)} clusters={k} base Brier {((pb-y)**2).mean():.4f} trained {((pt-y)**2).mean():.4f} "
              f"diff {d.mean():+.4f} 95% CI [{lo:+.4f}, {hi:+.4f}] mean|change| {np.abs(pt-pb).mean():.3f}")
        out[f"{key}/{name}"] = {"n": len(sel), "diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}
print("market Brier (reference, near settlement):", round(float(np.mean([(q[i]["market"] - q[i]["outcome"]) ** 2 for i in q])), 4))
print("parse failures base/trained:", sum(not r["parsed"] for r in res["base"]), sum(not r["parsed"] for r in res["trained"]))
p = out["p/all"]
print("PASS" if p["diff"] <= -0.005 and p["hi"] < 0 else "NO PASS")
