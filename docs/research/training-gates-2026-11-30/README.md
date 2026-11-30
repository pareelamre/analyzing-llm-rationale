# Is any model training worth doing for the fund? (gates, pre-registered 2026-11-30)

Owner, 2026-11-30: "Plan only training things that will actually make a difference, and don't just train
the model for the sake of training it." Training on 5M tokens of papers changed nothing (NO PASS, #835), and
the fund's event bets are scored against a market price that is hard to beat. So nothing is trained until two
checks say it could matter. This page was committed before any result of either check existed.

**Data.** Settled Polymarket Yes/No markets from its public API, closed 2026-06-01 to 2026-11-25, volume at least $50,000,
life at least 21 days, and at least 3 days old 14 days before close; up to 3,000 (seed 20261130), each with the YES
price nearest 14 days before close (kept if 2-98 cents). Closes are after Qwen3.5-9B's release (2026-03-02).
Split by close date: first 60% to fit, last 40% to test. Intervals: 95% bootstrap over events (a market's
event, not the market, is the unit). No model is involved in gate 1.

## Gate 1: is the price itself biased? (free, no GPU)

For nine price buckets, buy YES or NO at price + 1 cent. A bucket and side is "a lead" only if, on the fit
months, at least 30 events and the interval of the mean return is entirely above zero; it is "confirmed" if,
on the test months, the mean return is positive and the interval's lower end is above -2%.
**Decision:** a confirmed lead goes to its own fund test (with fees and real spreads); this is the only
"training" that could pay (a price calibration on 3,000 markets). No lead means the price is fair enough at this
horizon and no calibration model is worth building.

## Gate 2: does our model add anything to the price? (about 3-4 Colab units; cap 6)

Only if the owner says go. Qwen3.5-9B, untrained, states a probability for up to 2,500 of the same markets
("as of" date 14 days before close, question only, no price shown). On the fit months fit a logistic blend
of log-odds(price) and log-odds(model); on the test months compare the blend's Brier with the price alone.
**Pass:** the blend's Brier is lower by at least 0.001 and the interval is entirely below zero.
**Decision:** NO PASS ends LLM training for event bets: a model that knows nothing the price does not cannot
be improved by training on text. PASS leads to gate 3.

## Gate 3: train on outcomes, not papers (only after gate 2 passes; cap 25 units)

A LoRA trained on the fit-month questions to predict the outcome, the test months held out, compared with gate 2's
blend by the same rule. Papers are not used: they taught nothing that changed a forecast.

## Not planned

More paper training; a bigger model for its own sake; training on licensed reports, Metaculus or Kalshi data.

## Gate 1 result (2026-11-30): no lead

3,000 settled markets in 1,256 events, price about 14 days before close (1,408 of the shuffled list were dropped: too young,
no price near that time, or outside 2-98 cents). Fitted on closes to 2026-07-02, tested on the rest.

- **No bucket qualifies.** On the fit months no price range has a 95% interval entirely above zero for buying YES or NO at
  the price plus a cent, after clustering by event. The nearest were NO at 35-50 cents (+9.0%, -0.0% to +18%) and NO at 2-5
  cents (+1.5%, -0.0% to +3%); neither clears, and on the test months they earned +3% and -0.5%.
- **The price is well calibrated on average:** the mean price is 28.2 cents and 28.1% resolved yes; a logistic recalibration
  of the price fits slope 0.98 and does not improve the test Brier (0.1371 against 0.1372). Longshots at 2-5 cents
  resolved yes 2.0% of the time against 3.5% paid, but at a cent of cost that is not a trade.

**Decision:** there is no price-bias rule worth a fund test, and no calibration model worth building. Gate 2 needs
the model to know something the price does not; nothing found here suggests it would, so it is not run unless the owner asks.

## Gate 2, exact method (added 2026-11-30, before any model output)

- **Questions:** 2,500 of gate 1's 3,000 markets, drawn at random (seed 20261201), each asked as of 14 days before its close:
  "The question below was asked on {date}. Question: {title}. Reply with only your probability that the answer is Yes, as a
  whole number from 0 to 100." No price, no news. Greedy, one at a time, clipped to 1-99% (unreadable: 50%).
- **Model:** Qwen/Qwen3.5-9B in bfloat16, untrained (Apache-2.0).
- **Split:** by close date, the first 60% of the 2,500 fits, the last 40% tests. On the fit part, a logistic blend
  p = sigmoid(a + b logit(price) + c logit(model)), fitted by maximum likelihood; the price alone gets the same treatment
  without the model term.
- **Pass:** on the test part, the blend's Brier is at least 0.001 lower than that of the fitted price-only model, and the
  95% bootstrap interval (by event, 4,000 draws) of the difference is entirely below zero. Anything else is NO PASS.
- **Reported, not decisive:** the model's own Brier, its correlation with the price, the fitted weights, fund-relevant
  markets. One run; nothing is tuned after the answers are seen. Cap: 6 units.

## Past-questions test (pre-registered 2026-11-30, before any result)

Owner, 2026-11-30: take the resolved questions of Kalshi and Polymarket and use them. **Kalshi is left out:** its Developer
Agreement allows storing API data only for one's own trading on Kalshi and no sharing. Polymarket's settled questions are
used as reference classes, not for training: for a question, how often did similar questions resolve yes?

- **Data:** gate 1's 3,000 questions (as of 14 days before close) and the pool of all 5,082 settled Polymarket markets.
- **Feature:** TF-IDF (word 1-2 grams) similarity between titles; the 20 most similar markets that closed **before** the
  question's as-of date, from a different event, with similarity at least 0.2, weighted by similarity. The base rate is their
  weighted yes share, shrunk to the yes share of all markets closed before that date by 5 pseudo-markets.
- **Test:** as in gate 2: fit on the first 60% by close date a logistic blend of logit(price) and logit(base rate); on the last
  40% compare its Brier with the fitted price-only model. Pass: at least 0.001 better and the 95% interval (bootstrap by event)
  entirely below zero. Nothing is tuned; one run.
- **If it passes,** the lookup joins the event forecasts; if not, past questions are not used.

## Gate 2 result (2026-11-30): NO PASS

2,500 markets in 1,167 events, all answers readable, fitted on closes to 2026-07-03, tested on the last 1,000 (611 events).
L4, 17 minutes, 0.65 units (116.01 to 115.36); the machine is stopped.

| On the 1,000 test markets | Brier |
|---|---|
| price alone, fitted | 0.14035 |
| price and model, fitted | 0.14093 |
| the model alone | 0.26530 |
| always the overall yes rate | 0.23672 |

- The blend is **0.00058 worse** than the price, 95% interval -0.00113 to +0.00238. The bar was 0.001 better.
- On its own the model is worse than always answering the overall rate; its correlation with the price is 0.315, and the
  fitted blend gives it a weight of 0.10 against 0.94 for the price.
- The result covers the bare model with no news. What it adds in production, where it reads evidence first, is judged on
  settled fund questions by the weekly learning step, not here.

**Decision:** gate 3 (training on outcomes) is not run.

## Past-questions result (2026-11-30): NO PASS

3,000 questions, 1,684 with at least one similar earlier market (median 2 similar). On the last 1,200: price 0.13725, with the
past rate 0.13688, difference -0.00037, 95% interval -0.00125 to +0.00047. The bar was 0.001 better with the interval below zero.
The past rate alone (0.2395) is no better than the overall rate (0.2367). Questions with ten or more similar past ones (614)
differed by -0.00090, which was not the test and is not used.

**Decision:** past questions are not added to the forecasts or the knowledge base. Only titles and outcomes were tried; a
lookup by event type with the price path is a different test and would need its own rules.
