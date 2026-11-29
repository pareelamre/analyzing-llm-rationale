# Does training on forecasting papers improve the model? (pre-registered 2026-11-29)

Owner, 2026-11-29: "I'm more interested in training the model with the research papers regarding
quantitative finance and prediction markets to improve our forecasting performance on the fund"
and "yes, run it" to a small test. This page was committed before any score existed.

## Question

Does fine-tuning Qwen3.5-9B on open papers about forecasting, prediction markets and quantitative
finance improve its probability forecasts on questions it could not have seen settled?

## Data

- **Training:** the 19 CC BY papers from Foresea's paper cards that our crawler may read (26 matched,
  7 were refused by their sites and not worked around; file SHA-256
  `6255b5e892abd573a935d5a1ea896d08d578e53e11f6f571912f92d86a2583ca`), then openly licensed arXiv papers from the Common Pile
  (`common-pile/arxiv_papers`; CC BY, CC0 and public domain only), kept if their first 3,000
  characters match Foresea's topic patterns and a forecasting or trading word, best score first.
  References are cut from the 19 papers. Paper text is never committed. Held out: 2 of the 19 and
  10 from the pile. The pile: all 22 files read (304,048 papers, 288,923 with an open licence), 4,212
  kept, 4,046 after removing files whose text is LaTeX or keyword junk, the best 900 used (score 6
  or more, text cut at 60,000 characters, about 11.4M tokens; best score first). SHA-256 of the file:
  `a2af33dde46d779f6ab05ae6457b9d31f0a5a8a89a099220863684c38032701b`.
- **Scoring:** 429 settled Manifold questions from `data/kg_dataset_live.json`, created on or after
  2026-03-02 (Hugging Face last updated the model 2026-03-02, so their outcomes came after its training), not
  self-referential or personal, in geopolitics, economics, technology, crypto, elections, science
  or society. SHA-256 `f0fbca2aa4c2506a779cfabed41a745c313c2d6e6cbde7113a9393a43dc1c3e3`. Manifold
  allows non-commercial research use and not AI training, so the questions are only scored, never
  trained on. No Kalshi or Metaculus data.

## Method

- Base: `Qwen/Qwen3.5-9B` (Apache-2.0). Treatment: the same model with a LoRA (rank 16) trained on
  the papers as plain text: 1,024-token windows, learning rate 1e-4 with cosine decay, batch 2 with
  4-step accumulation, papers best score first. Training stops after 60 minutes (cost control); the
  number of steps is set by the measured speed, not tuned. One run, no second try after the score.
- GPU (amended 2026-11-29 13:05, before any score: the A100 was busy): A100 in bfloat16, else a G4 in
  bfloat16, else an L4 with the model in 4-bit (both models the same way; Foresea serves a 4-bit
  model). A short check run with 10 questions comes first and only proves the script works.
- Forecasts, both models, greedy, one question at a time: "Reply with only your probability that the
  answer is Yes, as a whole number from 0 to 100." No market price and no news. The stated probability
  is clipped to 1-99%; an unreadable answer counts as 50%. Secondary: the Yes/No logit.

## Pass mark

**Pass:** the trained model's Brier is at least 0.005 lower than the base model's on all 429
questions (stated probability) and the 95% interval of the difference (bootstrap over question
groups: 6-word stem with numbers removed) lies wholly below zero. Anything else is NO PASS.
Reported but not decisive: the fund-relevant subset (economics, crypto, geopolitics, elections,
321 questions), the Yes/No logit, parse failures, held-out paper loss, the market price near
settlement.

## What happens next

A pass would lead to a bigger test with a control (the same training on unrelated papers) on
questions with evidence, before anything touches Foresea. NO PASS means we stop. Nothing in the
fund, the site or the model changes from this test either way. Cost cap: 15 Colab units.
