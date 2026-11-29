import sys, json, re
from collections import Counter
d = json.load(open(sys.argv[1]))
PERSONAL = re.compile(r"\b(I|I'm|I'll|me|my|mine|myself|we|our|us|LWCW|Less\.?Online|Manifold|Manifest|mana|trader|traders|resolves? to|mod 2|coinflip|coin flip|this market|short fuse|bot)\b", re.I)
KEEP = {"geopolitics", "economics", "technology", "crypto", "elections", "science", "society", "finance", "politics"}
FUND = {"economics", "crypto", "geopolitics", "elections", "finance", "politics"}
seen, rows = set(), []
for x in d:
    if x["source"] != "manifold" or (x.get("created_time") or "") < "2026-03-02": continue
    q = x["question"].strip()
    if q in seen or len(q) < 25 or len(q) > 300 or PERSONAL.search(q.replace("U.S.", "US").replace("US", "")): continue
    if x["domain"] not in KEEP | {"other"}: continue
    seen.add(q)
    rows.append({"id": x["id"], "question": q, "outcome": x["outcome"], "created": x["created_time"][:10],
                 "resolved": x["resolve_time"][:10], "market": x["market_probability"], "domain": x["domain"],
                 "fund": x["domain"] in FUND, "kept": x["domain"] in KEEP})
core = [r for r in rows if r["kept"]]
print(len(rows), "clean;", len(core), "in the kept domains;", sum(r["fund"] for r in core), "fund-relevant; yes rate", sum(r["outcome"] for r in core) / len(core))
print(Counter(r["domain"] for r in core))
json.dump(core, open(sys.argv[2], "w"), indent=1)
for r in core[:10]: print(r["outcome"], r["created"], r["resolved"], r["question"][:100])
