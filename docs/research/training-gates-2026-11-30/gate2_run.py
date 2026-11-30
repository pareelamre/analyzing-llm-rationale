import json, math, os, re, subprocess, sys, time
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
import torch
import transformers
from transformers import AutoProcessor, AutoTokenizer
MODEL = "Qwen/Qwen3.5-9B"; OUT = Path("/content/out"); OUT.mkdir(parents=True, exist_ok=True); T0 = time.time()
def log(*a): print(f"[{(time.time()-T0)/60:6.1f} min]", *a, flush=True)
qs = json.load(open("/content/questions.json")); LIMIT = int(os.environ.get("LIMIT", "0")); qs = qs[:LIMIT] if LIMIT else qs
log("gpu", torch.cuda.get_device_name(0), "questions", len(qs))
try: tok = AutoProcessor.from_pretrained(MODEL).tokenizer
except Exception: tok = AutoTokenizer.from_pretrained(MODEL)
model = transformers.AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}); model.eval()
log("loaded")
P = ("The question below was asked on {asof}.\n\nQuestion: {q}\n\nReply with only your probability that the answer is Yes, "
     "as a whole number from 0 to 100.")
rows = []
with torch.inference_mode():
    for i, q in enumerate(qs):
        text = tok.apply_chat_template([{"role": "user", "content": P.format(asof=q["asof"], q=q["q"])}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, return_tensors="pt").to(0)
        g = model.generate(**ids, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
        s = tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\d+(?:\.\d+)?", s); v = float(m.group()) if m else 50.0
        p = v if m and "." in m.group() and v <= 1 else v / 100
        rows.append({"id": q["id"], "p": min(max(p, 0.01), 0.99), "raw": s.strip()[:12], "parsed": bool(m)})
        if i % 100 == 99: (OUT / "gate2.json").write_text(json.dumps(rows)); log(i + 1, "/", len(qs))
(OUT / "gate2.json").write_text(json.dumps(rows)); log("DONE", len(rows))
