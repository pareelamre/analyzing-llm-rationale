import json, numpy as np
from collections import defaultdict
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
Q = list(json.load(open("qprices.json")).values()); M = json.load(open("markets.json"))
Q.sort(key=lambda m: m["closed"])
pool = sorted(M, key=lambda m: m["closed"]); pc = np.array([datetime.fromisoformat(m["closed"]).timestamp() for m in pool]); py = np.array([1.0 if m["yes"] else 0.0 for m in pool]); pe = np.array([m["event"] for m in pool])
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True); P = vec.fit_transform([m["q"] for m in pool]); T = vec.transform([m["q"] for m in Q])
def lg(p): p = np.clip(p, 0.01, 0.99); return np.log(p / (1 - p))
feat = []; used = 0
for i, m in enumerate(Q):
    asof = datetime.fromisoformat(m["closed"]).timestamp() - 14 * 86400; ok = (pc < asof) & (pe != m["event"])
    prior = py[pc < asof].mean() if (pc < asof).sum() > 50 else 0.28
    s = np.asarray((P @ T[i].T).todense()).ravel(); s = np.where(ok, s, 0.0); top = np.argsort(-s)[:20]; top = top[s[top] >= 0.2]
    w = s[top]; br = ((w * py[top]).sum() + 5 * prior) / (w.sum() + 5); feat.append((br, len(top))); used += len(top) > 0
br = np.array([f[0] for f in feat]); n = np.array([f[1] for f in feat]); price = np.array([m["price"] for m in Q]); y = np.array([1.0 if m["yes"] else 0.0 for m in Q])
print("questions", len(Q), "with at least one similar past market", used, "median neighbours", int(np.median(n)))
cut = int(0.6 * len(Q)); tr, te = np.arange(cut), np.arange(cut, len(Q))
def fit(cols, idx):
    X = np.column_stack([np.ones(len(idx))] + [lg(c[idx]) for c in cols]); w = np.zeros(X.shape[1])
    for _ in range(8000):
        p = 1 / (1 + np.exp(-X @ w)); w -= 0.3 * (X.T @ (p - y[idx])) / len(idx)
    return w
def pred(cols, w, idx): return 1 / (1 + np.exp(-(np.column_stack([np.ones(len(idx))] + [lg(c[idx]) for c in cols]) @ w)))
wp = fit([price], tr); wb = fit([price, br], tr); pp, pb = pred([price], wp, te), pred([price, br], wb, te)
ev = np.array([Q[i]["event"] for i in te]); d = (pb - y[te]) ** 2 - (pp - y[te]) ** 2
by = defaultdict(list)
for k, e in enumerate(ev): by[e].append(k)
rng = np.random.default_rng(20261201); keys = list(by); S = np.array([d[by[k]].sum() for k in keys]); C = np.array([len(by[k]) for k in keys])
pick = rng.integers(0, len(keys), (4000, len(keys))); boot = S[pick].sum(1) / C[pick].sum(1); lo, hi = np.percentile(boot, [2.5, 97.5])
print("weights price-only", wp.round(3), "price+base rate", wb.round(3))
print(f"test Brier: price {((pp - y[te]) ** 2).mean():.5f}  with base rate {((pb - y[te]) ** 2).mean():.5f}  diff {d.mean():+.5f}  95% [{lo:+.5f}, {hi:+.5f}]")
print("PASS" if d.mean() <= -0.001 and hi < 0 else "NO PASS")
m10 = n[te] >= 10
print("only questions with 10+ similar past ones:", m10.sum(), f"diff {d[m10].mean():+.5f}" if m10.any() else "")
print("base rate on its own, Brier", ((br[te] - y[te]) ** 2).mean().round(4), "always the overall rate", ((y[tr].mean() - y[te]) ** 2).mean().round(4))
