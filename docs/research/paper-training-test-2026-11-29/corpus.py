"""Open arXiv papers on our topics from the Common Pile (openly licensed full text), for the paper-training test.

Writes /content/pile.jsonl: {id, title, text, score, topics} for CC BY, CC0 and public-domain papers only.
"""
import gzip, json, os, re, sys, urllib.request
from collections import Counter
from pathlib import Path

PAT = json.load(open("/content/patterns.json"))
TOPICS = [(n, w, re.compile(p, re.I)) for n, w, p in PAT["topics"]]
FORECASTING = re.compile(PAT["forecasting"], re.I)
CORE = {n for n, w, _ in TOPICS if w >= 4} | {"quant-trading", "macro-rates"}
OPEN = re.compile(r"licenses/by/\d|publicdomain|Public Domain|CC0", re.I)
import multiprocessing as mp

base = "https://huggingface.co/datasets/common-pile/arxiv_papers/resolve/main/"
api = "https://huggingface.co/api/datasets/common-pile/arxiv_papers"
FILES = sorted(s["rfilename"] for s in json.load(urllib.request.urlopen(api))["siblings"] if s["rfilename"].endswith(".jsonl.gz"))


def shard(name):
    path, n, kept, done = f"/content/{name}", Counter(), [], f"/content/part_{name}.json"
    if os.path.exists(done):
        return name
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(base + name, path); break
        except Exception as e:
            print(name, "download failed", type(e).__name__, e, flush=True)
    else:
        return name + " FAILED"
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line); n["papers"] += 1
            lic = str((r.get("metadata") or {}).get("license") if isinstance(r.get("metadata"), dict) else r.get("metadata"))
            if not OPEN.search(lic) or re.search(r"by-(sa|nc|nd)", lic):
                continue
            n["open"] += 1
            t = r["text"]
            if len(t) < 4000:
                continue
            head = t[:3000]
            hits = [(a, w) for a, w, p in TOPICS if p.search(head)]
            core = [w for a, w in hits if a in CORE]
            if not core or not (FORECASTING.search(head) or re.search(r"\b(trading|portfolio|asset|price|return|risk premium|options?|futures|volatility|hedg\w+|market)\b", head, re.I)):
                continue
            strong = sorted(core, reverse=True)
            score = strong[0] + (strong[1] if len(strong) > 1 else 0) + (2 if FORECASTING.search(head) else 0)
            title = re.sub(r"\s+", " ", t.split("\n", 1)[0].lstrip("# ")).strip()[:200]
            kept.append({"id": "arxiv:" + r["id"], "title": title, "text": t, "score": score, "topics": [a for a, w in hits]})
    os.remove(path)
    json.dump({"n": dict(n), "kept": kept}, open(done, "w"))
    print(name, dict(n), "kept", len(kept), flush=True)
    return name


with mp.Pool(2) as pool:
    print("finished", pool.map(shard, FILES, chunksize=1)[-3:], flush=True)
out = []
stats = Counter()
for name in FILES:
    f = f"/content/part_{name}.json"
    if os.path.exists(f):
        d = json.load(open(f)); out += d["kept"]; stats.update(d["n"])
print("files", len(FILES), "read", sum(os.path.exists(f"/content/part_{n}.json") for n in FILES), dict(stats), flush=True)
out.sort(key=lambda x: (-x["score"], x["id"]))
with open("/content/pile.jsonl", "w") as fh:
    for x in out:
        fh.write(json.dumps(x) + "\n")
c = Counter(t for x in out for t in x["topics"])
print("TOTAL kept", len(out), "chars", sum(len(x["text"]) for x in out), "~tokens", sum(len(x["text"]) for x in out) // 4)
print(c.most_common(16)); print([x["title"][:90] for x in out[:12]])
