import sys, json, hashlib, re
from pathlib import Path
code, kb, out = sys.argv[1:4]
sys.path.insert(0, code + "/src")
from analyzing_llm_rationale import knowledge_watch as w
core = {'prediction-markets','llm-forecasting','calibration-scoring','pairs-relative-value','commodities','options-volatility','india','macro-rates'}
cards = [json.loads(l) for l in open(kb + '/papers/cards/2026-11.jsonl')]
sel = [c for c in cards if set(c.get('topics') or []) & core and c.get('pdf_url') and str(c.get('licence')).lower() == 'cc-by']
cr = w.Crawler(); rows = []
for c in sel:
    r = cr.fetch(c['pdf_url'], max_bytes=20 * 1024 * 1024)
    row = {"id": c["id"], "title": c["title"], "venue": c.get("venue"), "licence": c["licence"], "url": c["pdf_url"], "topics": c["topics"], "status": r.status, "why": r.error}
    body = r.body if hasattr(r, "body") else b""
    if r.ok and body[:5] == b"%PDF-":
        name = re.sub(r"[^a-z0-9]+", "-", c["id"].lower())[:60] + ".pdf"
        (Path(out) / name).write_bytes(body); row["file"] = name; row["bytes"] = len(body); row["sha256"] = hashlib.sha256(body).hexdigest()
    elif r.ok: row["why"] = f"not a PDF ({r.content_type if hasattr(r,'content_type') else ''})"
    rows.append(row)
json.dump(rows, open(out + "/index.json", "w"), indent=1)
for r in rows: print(r["status"], "OK " + str(r.get("bytes")) if r.get("file") else "-- " + str(r["why"])[:70], "|", r["title"][:60])
