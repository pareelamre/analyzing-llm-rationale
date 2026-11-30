import json, numpy as np
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
Q = {q["id"]: q for q in json.load(open("questions.json"))}; A = json.load(open("gate2.json"))
rows = sorted([{**Q[a["id"]], **a} for a in A], key=lambda r: r["closed"])
def lg(p): p = np.clip(p, 0.01, 0.99); return np.log(p / (1 - p))
price = np.array([r["price"] for r in rows]); p = np.array([r["p"] for r in rows]); y = np.array([float(r["y"]) for r in rows]); ev = np.array([r["event"] for r in rows])
print("answers", len(rows), "unreadable", sum(not r["parsed"] for r in rows), "events", len(set(ev)), "yes", round(y.mean(), 4))
cut = int(0.6 * len(rows)); tr, te = slice(0, cut), slice(cut, None); print("fit to", rows[cut - 1]["closed"][:10], "test from", rows[cut]["closed"][:10], "n", len(rows) - cut)
def fit(cols):
    m = LogisticRegression(C=1e8, max_iter=5000).fit(np.column_stack([lg(c[tr]) for c in cols]), y[tr]); X = np.column_stack([lg(c[te]) for c in cols])
    return m.predict_proba(X)[:, 1], (m.intercept_[0].round(3), m.coef_[0].round(3))
pp, wp = fit([price]); pb, wb = fit([price, p]); d = (pb - y[te]) ** 2 - (pp - y[te]) ** 2
by = defaultdict(list)
for k, e in enumerate(ev[te]): by[e].append(k)
S = np.array([d[v].sum() for v in by.values()]); C = np.array([len(v) for v in by.values()]); rng = np.random.default_rng(20261201)
pick = rng.integers(0, len(S), (4000, len(S))); b = S[pick].sum(1) / C[pick].sum(1); lo, hi = np.percentile(b, [2.5, 97.5])
print("weights price-only", wp, "blend", wb)
print(f"Brier test: price fitted {((pp-y[te])**2).mean():.5f} raw {((price[te]-y[te])**2).mean():.5f} blend {((pb-y[te])**2).mean():.5f} model alone {((p[te]-y[te])**2).mean():.5f} base {((y[tr].mean()-y[te])**2).mean():.5f}")
print(f"diff {d.mean():+.5f} 95% [{lo:+.5f}, {hi:+.5f}]  events {len(S)}  corr(model, price) {np.corrcoef(p, price)[0,1]:.3f}  corr logit {np.corrcoef(lg(p), lg(price))[0,1]:.3f}")
print("PASS" if d.mean() <= -0.001 and hi < 0 else "NO PASS")
import re
F = re.compile(r"\b(fed|rate|cpi|inflation|gdp|unemployment|recession|bitcoin|btc|ethereum|eth|oil|gold|s&p|nasdaq|tariff|stock|price)\b", re.I)
m = np.array([bool(F.search(r["q"])) for r in rows])[te]; print("economy/crypto/markets words:", m.sum(), f"diff {d[m].mean():+.5f}")
print("in-sample both weights whole set (reference):", LogisticRegression(C=1e8, max_iter=5000).fit(np.column_stack([lg(price), lg(p)]), y).coef_.round(3))
