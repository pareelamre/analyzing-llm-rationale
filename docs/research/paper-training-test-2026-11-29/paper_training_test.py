"""Does training Qwen3.5-9B on open forecasting papers improve its forecasts? Runs on a Colab GPU.

Reads /content/papers.jsonl and /content/eval_questions.json, writes /content/out/results.json.
Plan and pass mark: docs/research/paper-training-test-2026-11-29/README.md (fixed before any score).
"""
import json, math, os, random, re, subprocess, sys, time
from pathlib import Path

# Colab ships an old torchao that the new peft refuses to import.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)

import numpy as np
import torch

MODEL = os.environ.get("MODEL", "Qwen/Qwen3.5-9B")
QUANT = os.environ.get("QUANT", "")                # "4bit" only on a 24 GB card
LIMIT = int(os.environ.get("LIMIT", "0"))          # smoke test: first N questions / papers
TRAIN_MIN = float(os.environ.get("TRAIN_MIN", "60"))   # training stops after this many minutes
SEQ, BATCH, ACCUM, LR, RANK = 1024, 2, 4, 1e-4, 16
SEED, HELD_OUT, HELD_PILE = 20261129, 2, 10
OUT = Path("/content/out"); OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
papers = [json.loads(l) for l in open("/content/papers.jsonl")]
pile = [json.loads(l) for l in open("/content/pile.jsonl")] if os.path.exists("/content/pile.jsonl") else []
questions = json.load(open("/content/eval_questions.json"))
if LIMIT:
    papers, questions, pile = papers[:max(4, LIMIT // 5)], questions[:LIMIT], pile[:30]
log(MODEL, "papers", len(papers), "pile", len(pile), "questions", len(questions), "gpu", torch.cuda.get_device_name(0))

from transformers import AutoProcessor, AutoTokenizer  # noqa: E402
import transformers  # noqa: E402

kw = {"dtype": torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, "device_map": {"": 0}}
if QUANT == "4bit":
    from transformers import BitsAndBytesConfig
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=kw["dtype"])
try:
    tok = AutoProcessor.from_pretrained(MODEL).tokenizer
except Exception:
    tok = AutoTokenizer.from_pretrained(MODEL)
for cls in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForCausalLM"):
    try:
        model = getattr(transformers, cls).from_pretrained(MODEL, **kw)
        log("loaded with", cls); break
    except Exception as e:
        log(cls, "failed:", type(e).__name__, str(e)[:160])
else:
    sys.exit("could not load the model")
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

PROMPT = ("You are a careful forecaster. The question below was asked on {created}.\n\n"
          "Question: {question}\n\n"
          "Reply with only your probability that the answer is Yes, as a whole number from 0 to 100.")
YESNO = ("You are a careful forecaster. The question below was asked on {created}.\n\n"
         "Question: {question}\n\nWill the answer be Yes? Reply with one word, Yes or No.")


def chat(text):
    try:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes", " Yes")]
no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no", " No")]


@torch.inference_mode()
def forecast(tag):
    model.eval(); rows = []
    for i, q in enumerate(questions):
        ids = tok(chat(PROMPT.format(**q)), return_tensors="pt").to(0)
        g = model.generate(**ids, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.decode(g[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\d+(?:\.\d+)?", text)
        v = float(m.group()) if m else 50.0
        p = v if m and "." in m.group() and v <= 1 else v / 100
        ids = tok(chat(YESNO.format(**q)), return_tensors="pt").to(0)
        lg = torch.log_softmax(model(**ids).logits[0, -1].float(), -1)
        ly, ln = torch.logsumexp(lg[yes_ids], 0).item(), torch.logsumexp(lg[no_ids], 0).item()
        rows.append({"id": q["id"], "p": min(max(p, 0.01), 0.99), "raw": text.strip()[:12], "parsed": bool(m),
                     "logit_p": 1 / (1 + math.exp(min(max(ln - ly, -30), 30)))})
        if i % 50 == 0:
            log(tag, i, "/", len(questions))
    return rows


@torch.inference_mode()
def lm_loss(chunks):
    model.eval(); tot = 0.0
    for c in chunks:
        ids = torch.tensor([c]).to(0)
        tot += model(input_ids=ids, labels=ids).loss.item()
    return tot / max(1, len(chunks))


def chunks_of(ps):
    out = []
    for p in ps:
        ids = tok.encode(f"{p['title']}\n\n{p['text']}", add_special_tokens=False)
        out += [ids[i:i + SEQ] for i in range(0, len(ids) - SEQ // 4, SEQ)]
    return [c for c in out if len(c) > 64]


order = list(range(len(papers))); random.Random(SEED).shuffle(order)
held = [papers[i] for i in order[:HELD_OUT]]; core = [papers[i] for i in order[HELD_OUT:]]
pile_order = list(range(len(pile))); random.Random(SEED).shuffle(pile_order)
held_pile = [pile[i] for i in pile_order[:HELD_PILE]]
held_ids = {p["id"] for p in held_pile}
pool = core + [p for p in pile if p["id"] not in held_ids]          # collected papers, then the pile by score
held_c = chunks_of(held + [dict(p, text=p["text"][:40000]) for p in held_pile])
log("held-out chunks", len(held_c), "pool papers", len(pool))
res = {"model": MODEL, "quant": QUANT, "n_questions": len(questions), "held_titles": [p["title"] for p in held],
       "pool_papers": len(pool), "config": dict(SEQ=SEQ, BATCH=BATCH, ACCUM=ACCUM, LR=LR, RANK=RANK, TRAIN_MIN=TRAIN_MIN)}


def save():
    (OUT / "results.json").write_text(json.dumps(res))


res["base"] = forecast("base"); save()
res["held_loss_base"] = lm_loss(held_c); log("held-out loss before", round(res["held_loss_base"], 4)); save()

from peft import LoraConfig, get_peft_model  # noqa: E402
if QUANT == "4bit":
    from peft import prepare_model_for_kbit_training
    model = prepare_model_for_kbit_training(model)
linear = (torch.nn.Linear,)
if QUANT == "4bit":
    import bitsandbytes as bnb
    linear += (bnb.nn.Linear4bit,)
names = sorted({n for n, m in model.named_modules() if isinstance(m, linear)
                and "visual" not in n and "vision" not in n and "lm_head" not in n and ".layers." in n})
log("lora targets", len(names), names[0] if names else None)
model = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.05, bias="none",
                                         target_modules=names, task_type="CAUSAL_LM"))
model.enable_input_require_grads(); model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)


def batches():
    """Chunks of the best papers first (the pool is score-ordered), shuffled within blocks of 256."""
    buf = []
    for p in pool:
        buf += chunks_of([p])
        while len(buf) >= 256:
            block = buf[:256]; buf = buf[256:]; random.shuffle(block)
            for j in range(0, len(block), BATCH):
                yield block[j:j + BATCH]
    random.shuffle(buf)
    for j in range(0, len(buf), BATCH):
        yield buf[j:j + BATCH]


def step_loss(batch):
    L = max(map(len, batch))
    ids = torch.full((len(batch), L), tok.pad_token_id); lab = torch.full((len(batch), L), -100)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for b, c in enumerate(batch):
        ids[b, :len(c)] = torch.tensor(c); lab[b, :len(c)] = torch.tensor(c); att[b, :len(c)] = 1
    return model(input_ids=ids.to(0), attention_mask=att.to(0), labels=lab.to(0)).loss


model.train(); micro = 0; t_train = time.time(); total = None; tokens = 0; sched = None
for batch in batches():
    if micro == 12:                                   # speed is known: how many micro-steps fit the budget?
        rate = (time.time() - t_train) / 12
        total = max(20, int(TRAIN_MIN * 60 / rate)); updates = max(1, total // ACCUM)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / max(1, updates // 20)) * 0.5 *
                                                  (1 + math.cos(math.pi * min(1, s / updates))))
        log("rate", round(rate, 2), "s per micro-step; planned micro-steps", total)
    if total and micro >= total or time.time() - t_train > TRAIN_MIN * 60:
        break
    loss = step_loss(batch) / ACCUM; loss.backward(); micro += 1; tokens += sum(map(len, batch))
    if micro % ACCUM == 0:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad()
        if sched: sched.step()
    if micro % 50 == 0:
        log("micro", micro, "of", total, "loss", round(loss.item() * ACCUM, 4))
res["train"] = {"micro_steps": micro, "tokens": tokens, "minutes": round((time.time() - t_train) / 60, 1)}
res["held_loss"] = lm_loss(held_c); log("trained", res["train"], "held-out loss", round(res["held_loss"], 4)); save()

model.gradient_checkpointing_disable()
res["trained"] = forecast("trained"); save()
model.save_pretrained("/content/out/adapter")

y = np.array([q["outcome"] for q in questions], float)
for key in ("p", "logit_p"):
    a = np.array([r[key] for r in res["base"]]); b = np.array([r[key] for r in res["trained"]])
    res[f"brier_{key}"] = {"base": float(((a - y) ** 2).mean()), "trained": float(((b - y) ** 2).mean())}
save()
log("DONE", res["brier_p"], res["brier_logit_p"])
