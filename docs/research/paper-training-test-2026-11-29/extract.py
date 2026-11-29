import sys, json, re
from pathlib import Path
import pypdfium2 as pdfium
src, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for r in json.load(open(src / "index.json")):
    if not r.get("file"): continue
    doc = pdfium.PdfDocument(str(src / r["file"]))
    pages = [p.get_textpage().get_text_bounded() for p in doc]
    t = "\n".join(pages).replace("\r", "")
    t = re.sub(r"-\n(?=[a-z])", "", t)
    m = [x.start() for x in re.finditer(r"\n\s*(?:\d+\.?\s*)?(References|REFERENCES|Bibliography|Reference List)\s*\n", t)]
    if m and m[-1] > 0.4 * len(t): t = t[:m[-1]]
    t = re.sub(r"[ \t]+", " ", t); t = re.sub(r"\n{3,}", "\n\n", t).strip()
    rows.append({"id": r["id"], "title": r["title"], "venue": r["venue"], "licence": r["licence"], "url": r["url"], "pages": len(pages), "text": t})
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
tot = 0
for r in rows:
    tot += len(r["text"]); print(f'{len(r["text"]):7d} {r["pages"]:3d}p {r["title"][:80]}')
print(len(rows), "papers", tot, "chars ~", tot // 4, "tokens")
