# Foresea Fund

One paper portfolio, run by a team of models the owner controls, with a
deterministic orchestrator making the decisions. This file is the owner's brief
(2026-11-08) and the design that follows from it; change it only with the owner.

## The brief

- **One portfolio.** All models work together on a single account. The Agentic
  dashboard may include any model, not just one.
- **Owned models.** As much as possible runs on open weights or Foresea's own
  code, on the owner's Mac or free CI runners: Qwen3.5-9B on the Mac, FinBERT,
  classifiers trained on Foresea's own graded forecasts, weather models, and the
  index and pairs models already on the site. No paid model APIs.
- **All instruments are open.** Prediction markets (Kalshi, Polymarket), Kalshi
  perpetuals and futures, NSE/BSE indices and MCX commodities.
- **Start small and liquid.** Indices and commodity pairs start with the 10 of
  each that trade the most volume.
- **Offset risk across venues.** The same event on Kalshi and Polymarket; an MCX
  position against a Kalshi perp or a prediction-market price contract on the
  same underlying.
- **A strong orchestrator.** Models advise; plain code decides, sizes, hedges and
  records.
- **Solid attribution.** Every trade records which models drove it and by how
  much; profit and loss is split back by model, asset class and hedge.
- **Grounded reasons.** Each position's "why" is built from the models' numbers
  and cited sources. The LLM only puts them into words, and a note that states
  a figure not in its inputs is rejected for a plain fact sheet.

## Design

```
analysts ──► signals ──► orchestrator ──► paper ledger ──► Fund page
 (models)    (one shape)   combine          one USD account   holdings, trades,
                           size             positions in      notes, attribution
                           hedge            every venue
                           attribute
```

- **Signal**: instrument, direction, horizon, edge (probability gap or expected
  return), uncertainty, evidence (source, figure) and the analyst that made it.
- **Combine**: analysts on the same instrument are weighted by measured skill;
  equal weights until each has a graded record.
- **Size**: fractional Kelly with hard limits: 10% of the account per position,
  40% per asset class, 20% kept in cash.
- **Hedge**: net exposure per underlying (gold, crude, US equities, Indian
  equities, each event) across venues, and offset it with the cheapest liquid
  leg: a Kalshi perp, a prediction-market price contract, or the same event on
  another venue. Perp funding (every 8 hours) counts as a cost.
- **Execute**: paper fills at the quoted bid/ask; INR instruments are held in
  USD at the day's USD/INR.
- **Attribute**: each fill stores the signal weights that produced it; daily
  P&L is split by analyst, asset class and hedge from those weights.

## Sources

| Instruments | Prices | Notes |
|---|---|---|
| Kalshi, Polymarket events | existing venue clients | |
| Kalshi perps and futures | `GET /trade-api/v2/margin/markets` (public) | a missing ask comes back as 9223372036854775807 |
| NSE/BSE indices, MCX | Upstox open candles (`index_forecast`, `commodity_pairs`) | |
| NSE index options | Upstox order book with `UPSTOX_ANALYTICS_TOKEN`, else open last trades (`fund_options`) | last trades are widened 2% each side and need 100 lots traded |
| USD/INR, gold, platinum | fawazahmed0 currency API | |
| Brent, WTI, Henry Hub | FRED | a few days behind |

## Universe (measured 2026-11-08, `fund_universe.build_universe`)

Ranked by average daily notional over two weeks; re-ranked each month.

- **Indices (10):** Nifty 50 (~$1.3B/day), Nifty Bank, US Tech 100 (Kalshi perp),
  Nifty Midcap Select, US 500 (Kalshi perp), Sensex, Nifty Financial Services,
  Nifty Next 50, Bankex, BSE Focused IT. Sector indices have no futures, so
  they stay on the Indices page only.
- **Commodity pairs (10):** Gold/Silver, Crude/Natural gas, Copper/Gold,
  Copper/Zinc, Copper/Aluminium (all MCX); Crude MCX/Kalshi WTI, Gold MCX/Kalshi
  perp, Zinc/Lead (MCX), Silver MCX/Kalshi perp, Gold/Silver (Kalshi perps).
- MCX legs use the smallest liquid lot (Gold Petal, Silver Micro, Crude Mini,
  Natural Gas Mini, Zinc Mini, Aluminium Mini) so a $10,000 fund holds real lots.

## Options (added 2026-11-10, owner's request)

The fund trades all four instrument types on indices and commodities: futures
(NSE, BSE, MCX), Kalshi perps, and now options. Futures and perps were already
in the universe; they trade when the pairs model fires and as hedges. Nothing
yet gives a direction for an index future, because the index model has no skill
on direction.

The index model does forecast ranges well (2016-2026 walk-forward: its 50%, 80%
and 90% ranges held 49-51%, 78-80% and 88-90% of closes), and a range is exactly
what an option prices. So the **options analyst** (`fund_options`) values NSE
index options (Nifty 50, Nifty Bank, Nifty Financial Services, Nifty Midcap
Select, Nifty Next 50) with the model's own distribution:

- **Distribution:** the model's quantiles for 1, 5 and 21 sessions (and its 1%
  and 99% ones), interpolated to the time left by the square root of time, never
  given fatter tails than its own, then moved so its mean is the market's forward
  from put-call parity. No drift is traded.
- **Structures, defined risk only:** a straddle (MOVE) when the model expects a
  wider range than the options price in; an iron condor (RANGE), put credit
  spread (BULL) or call credit spread (BEAR) when it expects a narrower one.
  Short strikes sit near the model's quartiles and wings near its 10% and 90%
  levels. Each structure is one position that costs at most what it can lose;
  the fund never writes an uncovered option.
- **Entry:** the nearest expiry 2 to 25 sessions away; the best structure per
  index if the model values it at least 5% above its cost after 2% for charges;
  every leg liquid. An index whose model straddle is more than 50% from the
  market's is skipped as a likely model or data error.
- **Size:** at most 2% of the fund at risk per structure at the starting trust,
  10% across all options, one structure per index and expiry.
- **Exit:** at expiry, at the index's close; earlier when the model values a
  structure 5% or more below its bid after costs, the same bar as entries.
- **Commodity options** (MCX gold, silver, crude, natural gas, copper, zinc) wait
  for a commodity range model with its own backtest: the MCX price history the
  fund has is six months long, too short to forecast a range from.

The first live check, against the 2026-11-09 close: Nifty options priced about
12% above the model's range (the usual premium for selling options); the best
structure, an iron condor, was 2.6% above its cost after charges, under the 5%
bar, so nothing traded.

### Nifty option premium backtest (pre-registered 2026-11-10, before any result)

**Question.** Nifty options usually cost more than the moves that follow. On
2026-11-09 they were about 12% above the index model's range. Has selling
defined-risk structures made money after costs since India VIX began?

**Data.** Nifty 50 and India VIX daily closes from Upstox's open candles,
2009-03 to the last close. Option prices from that era cannot be had for free,
so each option is priced with Black-76 at that day's India VIX (VIX measures
30-day implied volatility from Nifty's own options). The price is taken flat
across strikes and the forward equals the index.

- Strikes sit on a 50-point grid.
- Each leg costs its price plus a half-spread of the larger of 0.5 points and 1%
  of its price, and sells for its price less the same.
- Charges are the options analyst's 2% of the money at risk.

The index model has no direction skill, so neither side gets a drift.

**Decisions.** Every 21 sessions from the first session with enough history,
with one structure held to the close 21 sessions later. Holds never overlap.
The index model (`index_forecast.fit_horizon`, 21 sessions) is refit on the
data up to each decision, and its quantiles (1% to 99%) feed
`fund_options.Distribution`. Strikes come from `fund_options.candidate_structures`,
as they do live.

- **Test A, the live rule:** the options analyst's own rule. Take the best
  structure if the model values it at least 5% above its cost after the 2%
  charges, and skip it when the model's straddle is more than 50% from the
  market's.
- **Test B, the systematic sale:** sell the iron condor every time, whatever the
  model says.

**Metrics.** For each test:

- the mean net return per rupee at risk, with a 95% interval from 2,000 bootstrap
  draws over decisions;
- the share of winning trades and the worst trade;
- the largest fall in cumulative return;
- the annual return to the fund if 2% or 10% of it is at risk per decision.

Put-side and call-side spreads are reported separately, because the flat-VIX
price undercharges puts and overcharges calls.

**Verdicts.**

- **Test A:** GO keeps the options analyst trading. NO-GO moves it to shadow mode.
- **Test B:** GO is the case for adding a systematic premium sleeve, which the
  owner decides.

Either needs at least 60 trades and a 95% interval entirely above zero.

#### Result (2026-11-10): NO-GO for both tests

Covers 2010-05 to 2026-10, with one decision every 21 sessions.

| | Trades | Mean net return per rupee at risk (95% CI) | Wins | Fund, 10% at risk per decision |
|---|---|---|---|---|
| A: live rule | 145 | +4.0% (-5.7% to +13.6%) | 62% | +2.7% a year, worst fall -48% |
| B: condor every time | 194 | +3.4% (-4.7% to +11.2%) | 61% | +2.1% a year, worst fall -56% |

Neither interval clears zero, so the options analyst moves to shadow mode. It
records what it would trade, and the cycle reads its verdict from
`reports/fund_nifty_premium_eval.json`.

The two halves of the condor tell different stories. This is description only,
and not a verdict:

- **Put credit spreads:** +6.7% per rupee at risk (95% CI +1.0% to +11.7%),
  82% wins, positive in 14 of 17 years. At 10% of the fund at risk per decision,
  +7.4% a year with a worst fall of -23%.
- **Call credit spreads:** -7.7% (-14.5% to -1.7%).

Flat-VIX pricing undercharges puts and overcharges calls, so the true put result
is probably better and the call result worse. Selling puts also collects
Nifty's long rise. A put-only sleeve needs its own test on data it has not seen.

#### Out-of-sample check: put credit spreads on the Nasdaq-100 (pre-registered 2026-11-10, before any result)

**Why.** Selling Nifty put spreads made money in the backtest above (+6.7% per
rupee at risk, 95% CI +1.0% to +11.7%). That came from a breakdown of a test that
failed, and it was seen before it was chosen. So it must hold somewhere it has
not been seen before the fund trades it.

**Data.** FRED's Nasdaq-100 index (`NASDAQ100`) and its volatility index
(`VXNCLS`, from 2001-02), daily closes to the last close. They are independent of
Nifty and India VIX.

**Rule.** The Nifty backtest's put side, unchanged except for scale.

- Every 21 sessions, refit the index model (`index_forecast.fit_horizon`, 21
  sessions) on the Nasdaq-100 with VXN in India VIX's place, on data up to that
  day.
- Take the put credit spread from `fund_options.candidate_structures`: short
  near the model's 25% level, long near its 10% level.
- Price it with Black-76 at that day's VXN, flat across strikes, with the
  forward equal to the index.
- Strikes sit on a grid of 0.2% of the index, rounded to 1, 2.5 or 5 times a
  power of ten. That matches Nifty's 50 points at 25,000.
- Each leg pays a half-spread of the larger of 0.002% of the index and 1% of its
  price.
- Charges are 2% of the money at risk.
- Hold to the close 21 sessions later.

**Verdict.** GO if the put spread's mean net return per dollar at risk has a 95%
interval (2,000 bootstrap draws over decisions) entirely above zero, over at
least 60 trades.

- **GO** is the case for a put-spread-only Nifty sleeve in the options analyst,
  which the owner decides.
- **NO-GO** leaves the Nifty put result unconfirmed, and nothing trades.

The condor and the call spread are reported alongside, for description only.

##### Result (2026-11-10): GO

Covers 2003-03 to 2026-10.

| | Trades | Mean net return per $ at risk (95% CI) | Wins | Years positive | Fund, 10% at risk per decision |
|---|---|---|---|---|---|
| Put credit spread | 283 | +10.3% (+5.8% to +14.6%) | 84% | 20 of 24 | +12.0% a year, worst fall -24% |
| Condor (description) | 283 | +7.5% (+1.0% to +13.8%) | 59% | | |
| Call credit spread (description) | 283 | -9.6% (-15.8% to -3.4%) | 69% | | |

The losing years were 2004 (-17%), 2011, 2015 and 2022 (all within -4%). 2008
(+3%) and 2020 (+12%) made money, because spreads sold when volatility was high
collected rich premiums. As on Nifty, the call side lost, so the edge is in
selling downside insurance.

Flat-volatility pricing leaves out the skew that makes real index puts dearer.
A put spread is worth more under that skew, so real sales would collect more
than this test credits. The bias runs against the result.

The put side is now confirmed on a market it was not chosen on. That is the
case for a put-spread-only Nifty sleeve in the options analyst. The owner
decides; until then the analyst stays in shadow mode. The report is
`reports/fund_ndx_put_eval.json`.

##### Put premium sleeve (owner approved 2026-11-10)

The owner approved a paper sleeve that sells Nifty put credit spreads, the rule
the two backtests support. It runs as its own analyst, `put_premium`, beside the
options analyst, which stays in shadow mode.

- **When:** in the fund's trading windows, whenever the fund holds no put-premium
  spread.
- **What:** one Nifty put credit spread on the listed expiry closest to 21
  sessions away, from 15 to 30 sessions out. Strikes come from
  `fund_options.candidate_structures`, as tested: short near the index model's
  25% level, long near its 10% level, on the model's distribution moved onto the
  market forward.
- **Gate:** none on the model's edge, as tested. The trade is skipped only when a
  leg is too thin to trade. Priced from last trades, each leg must have traded
  at least 20 lots in its latest session. The options analyst asks for 100, but
  the sleeve's spread is under one lot, and on 2026-11-10 the four-week wing
  traded 78.
- **Size:** 2% of the fund at risk at the starting trust, inside the 10% options
  cap.
- **Exit:** at expiry, at the index's close. There are no early exits, because
  the tested rule held to the end.
- **Prices:** the options analyst's own (live book with an Upstox token,
  otherwise last trades with 2% taken off each leg). That is harsher than the
  backtests' 1%.
- **Off switch:** the sleeve trades only while `reports/fund_ndx_put_eval.json`
  says GO.
- **Bank Nifty (2026-11-16):** the sleeve also holds one Bank Nifty spread at a
  time, by the same rule, while `reports/fund_banknifty_put_eval.json` says GO
  as well (see below).

#### Bank Nifty put spreads (pre-registered 2026-11-16, before any result)

**Why.** The sleeve sells only Nifty put spreads. Bank Nifty is NSE's other large
index-options market. If the same rule works there, the sleeve can hold a second
spread and build its record twice as fast. Bank Nifty moves with Nifty, so a
crash would hit both spreads at once. The test measures how closely they move
together, and the size rule below allows for it.

**Data.** Upstox daily closes of Nifty Bank, Nifty 50 and India VIX from 2008,
the Nifty backtest's source, through the 2026-11-13 close. There is no public
volatility index for Bank Nifty.

**Rule.** The Nifty backtest's put side, unchanged except for the index and its
volatility.

- Every 21 sessions, refit the index model (`index_forecast.fit_horizon`, 21
  sessions) on Bank Nifty with India VIX, on data up to that day.
- Take the put credit spread from `fund_options.candidate_structures`: short
  near the model's 25% level, long near its 10% level.
- Price it with Black-76, flat across strikes, with the forward equal to the
  index. The volatility is India VIX times the ratio of Bank Nifty's to Nifty's
  realized volatility over the 60 sessions to that day (standard deviation of
  daily log returns, on days both have). Bank Nifty moves more than Nifty, so
  its options cost more; the ratio assumes both carry the same premium over
  realized movement.
- Strikes sit on a grid of 0.2% of the index, rounded to 1, 2.5 or 5 times a
  power of ten (100 points at today's level, as NSE lists them).
- Each leg pays a half-spread of the larger of 0.002% of the index and 1% of its
  price. Charges are 2% of the money at risk.
- Hold to the close 21 sessions later.

**Verdict.** GO if the put spread's mean net return per rupee at risk has a 95%
interval (2,000 bootstrap draws over decisions) entirely above zero, over at
least 60 trades.

**Description only.**

- The same spreads priced at India VIX itself, unscaled. That undercharges Bank
  Nifty's options, so it is a harsher case.
- Nifty's put spread on the same decision days (as in the Nifty backtest), the
  correlation of the two return series (ρ), and the fund's path when both are
  sold.

**If GO:**

- The sleeve also sells one Bank Nifty put spread at a time, by the Nifty rule:
  the listed expiry nearest 21 sessions out, from 15 to 30, each leg with at
  least 20 lots traded, held to expiry.
- **Size.** Two spreads that move together are close to one bigger bet. For two
  bets with the same edge and risk, the Kelly bet on each is the single bet's
  divided by (1 + ρ). So each spread gets the scorecard's quarter-Kelly at the
  low end divided by (1 + ρ), within the same 0.5x to 2.5x of the 2% starting
  size. All option limits stay, including 10% of the fund across options.
- **Evidence.** Bank Nifty's trades join the Nasdaq-100's in the put premium
  score at half weight, because they share the months and much of the movement
  of the Nifty backtest the rule was chosen on.

**If NO-GO:** the sleeve stays Nifty-only, and the test joins the scorecard's
list of ideas tested and not funded.

##### Result (2026-11-16): GO

Covers 2010-04 to 2026-09, one decision every 21 sessions.

| | Trades | Mean net return per rupee at risk (95% CI) | Wins | Years positive | Fund, 10% at risk per decision |
|---|---|---|---|---|---|
| Bank Nifty put spread | 194 | +6.7% (+1.5% to +11.6%) | 84% | 14 of 17 | +7.5% a year, worst fall -22% |
| At India VIX, unscaled (description) | 193 | -2.3% (-7.1% to +2.4%) | 82% | 8 of 17 | -3.4% a year, worst fall -56% |
| Nifty, same days (description) | 194 | +6.3% (+0.4% to +11.6%) | 81% | 13 of 17 | +6.8% a year, worst fall -22% |

- The losing years were 2011 (-9%), 2013 (-8%) and 2016 (-3%).
- Bank Nifty moved 1.34 times as much as Nifty over the median 60 sessions
  (0.94 to 2.02).
- **The result depends on that price.** At India VIX itself, Bank Nifty's
  options are too cheap, and the sale loses money. The live sleeve trades
  Bank Nifty's real prices, so its own record will show which is closer. The
  flat price also leaves out the skew that makes real puts dearer, which runs
  against the result, as it did on the Nasdaq-100.
- **The two spreads move together:** a correlation of 0.71 over 194 decisions.
  Both lost in the same month 22 times; Bank Nifty lost 32 times and Nifty 36.
  Selling both at 5% of the fund each made +7.3% a year, with a worst fall of
  -20% and a worst single month of -10%.

The verdict is GO. The sleeve now sells one spread on each index. The scorecard
pools the Bank Nifty trades (counted as 97) with the Nasdaq-100's (141.5):
+8.8% per rupee at risk, range +4.0% to +13.7%. A quarter-Kelly bet at +4.0% is
7.1% of the fund at risk, and divided by 1.71 it gives 4.1% per spread. Both
spreads together come to 8.3%, inside the 10% options cap. The Nifty spread
already held keeps its 2% until it expires. The report is
`reports/fund_banknifty_put_eval.json`.

## Pairs: start with what we have (owner, 2026-11-15)

The owner asked for reads from the data already in hand, calibrated as more comes
in, instead of waiting for longer histories.

- **Reads start at 20 sessions.** Until a pair has 60 sessions, its score uses
  every session it has, and its hedge uses up to 250. Both firm up as prices
  come in. Before this, the four base-metal pairs waited for 80 sessions.
- **Expected return per signal.** Each pair's expected return blends two
  sources, each closed MCX signal counting as one signal:
  - the 2011-26 US futures backtest, counted as 20 signals (zero for pairs with
    no US contract);
  - every closed MCX signal: replayed before live tracking, or live.

  The pair's own record takes over as it grows. The figure is
  `commodity_pairs.expected_return`, published on each card.
- **The fund trades a stretched pair only when that figure is above zero, and
  sizes by it.** Before this, it needed the US backtest alone to be positive, so
  pairs with no US contract could never trade.
- **A signal needs the plain price ratio to agree (2026-11-17).** The hedged
  score must pass ±2 and the plain price ratio's own score must pass ±1.5 the
  same way. On 48-98 sessions the hedge ratio fitted to the copper pairs shrank
  to 0.05-0.29, so their scores were 87-94% correlated with copper's alone, and
  three open "pair" signals were one bet on copper. On 1997-2026 FRED oil
  prices the check kept 84-92% of signals and raised the average per signal on
  both pairs (Brent/WTI +1.52% to +1.64%, WTI/gas +2.82% to +3.47%). The metal
  pairs have too little history to test it. Exits are unchanged.
- **Legs stay equal money.** Sizing them by the hedge ratio did no better on
  the 1997-2026 oil pairs (Brent/WTI the same; WTI/gas +2.1% against +2.8% per
  trade), and a hedge ratio near zero would make a copper pair a copper bet.

## Models

Open-weight models come first; the owner's own fine-tunes follow.

- **Text:** FinBERT, CrudeBERT (FinBERT fine-tuned on crude-oil headlines with
  supply/demand events, arXiv 2305.06140), and the Mac's Qwen3.5-9B.
- **Time series:** pretrained forecasters such as Chronos, TimesFM and Moirai,
  next to the index model and pairs model already on the site.
- **Weather:** NWS and open-weight global models (GraphCast, Aurora, GenCast)
  for weather markets.
- **Fine-tuning:** BERT variants for the fund's own underlyings (no gold or
  Indian-index version of CrudeBERT exists), trained on Kaggle or Colab once the
  Wunderfund competition is over. Ask the owner before using Kaggle hours.

## Commodity correlation scan (pre-registered 2026-11-10, before any result)

**Question.** Do commodity prices, or the commodity pairs' spreads, say anything
about what Indian index futures or the pairs themselves do next, enough to trade
after costs? The pairs tracker's own backtest says its mean-reversion rule
mostly broke even, so this looks for any lead the fund could act on.

**Data.** Daily, free, 2010-01 to the last close:

- FRED: Brent, WTI and Henry Hub spot, the broad dollar index, the US 10-year
  yield, VIX, the Nasdaq-100 and the rupee.
- Upstox's open candles: Nifty 50 and Nifty Bank (open and close) and India VIX.

**Predictors.** Twelve, fixed here, each known before the next NSE session
opens (the latest US date before it, and the previous NSE session):

1-3. The one-day log returns of Brent, WTI and Henry Hub.
4-5. The Brent-WTI and WTI-gas spread z-scores, by the tracker's rule (250-day
     hedge ratio, 60-day z).
6. Brent's 5-day return.
7. The Nasdaq-100's one-day return.
8. VIX's one-day change.
9. The dollar index's one-day return.
10. The US 10-year yield's one-day change.
11. The rupee's one-day change.
12. India VIX's one-day change.

**Targets.**

- Nifty 50 and Nifty Bank from open to close on the next NSE session. That much
  is tradable: buy or sell the future at the open, close it at the close.
- For the two energy spreads, each spread's change over the next 5 sessions,
  tested against its own z-score.

That makes 26 tests.

**Method.**

- **Discovery, 2010 to 2018:** a test is a candidate when its correlation has
  |t| of at least 3.0.
- **Holdout, 2019 to the end:** a candidate is confirmed when its correlation
  has the same sign and t of at least 2.0.
- **Trading:** each confirmed test becomes a rule over the holdout. Trade the
  target in the direction the discovery correlation points, on every session
  where the predictor is at least one discovery standard deviation from its
  discovery mean. Costs are 0.05% per round trip for index futures and 0.2% for
  a spread (two legs).

**Verdict.** GO for a rule whose mean holdout net return per trade has a 95%
interval (2,000 bootstrap draws) entirely above zero. A GO is the case for a new
analyst, which the owner decides. Anything else is NO-GO. Nothing here changes
once a result is seen.

### Result (2026-11-10): commodities NO-GO; one GO from US VIX, and it is fragile

Discovery ran from 2010 to 2018 and the holdout from 2019 to 2026-11-09. Of the
26 tests, 4 were discovery candidates and 1 was confirmed.

- **Commodities and the pairs did not help.** Brent's and WTI's one-day returns
  looked like they led Bank Nifty from open to close in discovery (t -3.4 and
  -3.2), but nothing was left in the holdout (t -0.8 and 0.0). No commodity or
  spread predictor held up for either index.
- **The pairs against their own next 5 sessions** were not discovery candidates,
  so they were not traded. The Brent-WTI spread did mean-revert strongly in the
  holdout (t -9.2, inflated by overlapping 5-day windows), but in discovery it
  showed nothing (t +0.2). That is a change of regime, not a rule.
- **Confirmed: a change in US VIX predicts Bank Nifty from open to close the next
  session** (discovery t 3.0, holdout t 5.2). The rule made 393 holdout trades
  averaging +0.17% each after 0.05% costs (95% CI +0.02% to +0.33%), with 56%
  wins. That is GO.

The GO is fragile. These checks were run after the result, for description:

- 2020 alone averaged +0.54% a trade. Without 2020 the mean is +0.07% (95% CI
  -0.05% to +0.19%).
- It was positive in 6 of the 8 holdout years.
- All of the effect is on one side. Buying Bank Nifty at the open after a large
  rise in VIX earned +0.01%. Selling it at the open after a large fall in VIX
  earned +0.34% (+0.12% to +0.57%): when US fear eases sharply, India opens high
  and Bank Nifty gives some of that back by the close.

Whether to give this its own analyst is the owner's call. A shadow record of the
sell side, graded forward, would show whether the effect survives outside 2020.
The report is `reports/fund_correlation_scan.json`.

### US VIX fade: forward shadow test (pre-registered 2026-11-10, before any forward session)

**Rule, fixed from the scan.** The discovery mean of US VIX's one-day change is
+0.006 points, with a standard deviation of 1.651.

- **Short:** before each NSE session, take the latest US VIX one-day change dated
  before it. At -1.645 points or below, the record shorts Bank Nifty at the open
  and closes at the close.
- **Long:** at +1.657 or above, it records a long, so the scan's two-sided rule
  keeps a record too.
- Each trade pays 0.05%.

**Data.** FRED's VIXCLS and Upstox's open Bank Nifty daily candles, for sessions
from 2026-11-10 onward.

FRED posts each VIX close about a day late. The record is therefore written once
the data is in, a day or two after each session. It uses only values dated
before the session, so it is still a test on days the scan never saw. Live
trading would need a source that has VIX's close the same night. Cboe's site
and Stooq both refuse automated clients, and the fund does not get around that.

**Verdict.** Due once 50 short trades are recorded. GO if the short side's mean
net return has a 95% interval (2,000 bootstrap draws) entirely above zero.
Otherwise NO-GO. A GO is the case for a live analyst, which the owner decides.

## NVIDIA Kumo Forecast test (pre-registered 2026-11-11, before any result)

**Why.** The owner asked whether NVIDIA's open time-series model, Kumo Forecast
(`nvidia/Kumo-Forecast`, Apache 2.0, a MOMENT-1-large encoder with a trained
forecasting head), can help the fund. It forecasts numbers, not event questions,
so the two places it could matter are the index model behind the options sleeve
and the commodity pairs. NVIDIA publishes no head-to-head results, so it is
tested here before anything uses it.

**Data.**
- Indices: daily closes of the Nasdaq-100 (FRED `NASDAQ100`, from 1986) and
  Nifty 50 (Upstox open candles, from 2008), the same cached files as the options
  backtests.
- Pair: Brent and WTI daily spot prices (FRED `DCOILBRENTEU`, `DCOILWTICO`),
  days that have both, from 1987. Brent/WTI is the fund's pair with the longest
  history; the MCX pairs have about 400 sessions, too few for Kumo's 512-session
  context.

**Rule.** Zero-shot, as released: no fine-tuning, the default plain (direct)
mode, a 512-session context and the package's own preprocessing.
- Indices: every 21 sessions, from the first day with 512 earlier sessions,
  Kumo reads the last 512 log closes and forecasts 21 sessions ahead. Its
  forecast of the 21-session log return is its 21st value minus the last log
  close. The baseline is no change (a random walk), the hardest common benchmark
  for index prices.
- Pair: the series is log Brent minus log WTI. Every 20 sessions (the pair
  rule's longest hold), Kumo forecasts it 20 sessions ahead in the same way.
  There are two baselines:
  - no change;
  - mean reversion, the pair rule's bet: an ordinary least-squares fit, on the
    trailing 250 sessions, of the 20-session change on the gap to the 60-session
    mean, applied at the decision day.
- Decisions do not overlap, and each uses only data up to its day.

**Verdict.** The score is the mean of |Kumo's error| minus |baseline's error|,
with a 95% interval from 2,000 bootstrap draws over decisions (seed 20261110).
- Test A, indices: GO if the interval over both indices' decisions together is
  entirely below zero, and each index's mean is below zero.
- Test B, pair: GO if the interval is entirely below zero against both
  baselines.
- GO makes Kumo a candidate shadow input: the centre of the options sleeve's
  distribution (A) or a pair signal (B). The owner decides whether it goes
  further.
- NO-GO means the fund does not use it.

**Description only (never flips a verdict):**
- direction hit rates;
- a drift baseline;
- Kumo's DARR mode (retrieval over each day's own history, package defaults).

### Result (2026-11-11): NO-GO on both tests

The data covers:
- Nasdaq-100 decisions from 1988-01 to 2026-09;
- Nifty decisions from 2010-02 to 2026-10;
- Brent/WTI decisions from 1989-06 to 2026-09.

The model is checkpoint `run8_best_model_cr.pt` (the package default) on Apple
MPS. Data loading ran in-process (`num_workers=0`). That changes speed, not
numbers: the default workers re-imported torch on every retrieval call. Report:
`reports/fund_kumo_eval.json`. Script: `scripts/fund_kumo_eval.py`.

Mean absolute error of the change forecast (21 sessions for the indices, 20 for
the pair; log units):

| Test | Decisions | Kumo | No change | Kumo minus baseline (95% CI) | Verdict |
|---|---|---|---|---|---|
| A: both indices | 662 | 6.33% | 4.66% | +1.67 pts (+1.37 to +1.96) | **NO-GO** |
| Nasdaq-100 | 465 | 6.95% | 5.07% | +1.88 pts (+1.50 to +2.26) | |
| Nifty 50 | 197 | 4.86% | 3.70% | +1.16 pts (+0.79 to +1.52) | |
| B: Brent/WTI vs no change | 395 | 3.09% | 3.31% | -0.21 pts (-0.46 to +0.04) | **NO-GO** |
| B: Brent/WTI vs mean reversion | 395 | 3.09% | 3.26% | -0.17 pts (-0.38 to +0.04) | |

- **Indices.** Kumo is clearly worse than assuming no change. Its error is 36%
  larger, and it calls the direction right 44% of the time. The drift baseline
  calls it right 58% of the time.
- **Brent/WTI.** Kumo is slightly better than both baselines, but neither
  interval clears zero, so it is NO-GO by the rule.
- **The fund does not use Kumo.**

Description only (never flips a verdict):
- **Brent/WTI direction.** Kumo called it right 63% of the time, and beat no
  change in four of five decades (not the 2010s).
- **Baselines.** The mean-reversion baseline did not beat no change either
  (-0.05 pts, CI -0.28 to +0.17).
- **DARR mode is broken for these series.** It retrieves continuations of
  earlier price levels, so on a trending index it forecasts a fall back to old
  levels (-84% for the Nasdaq-100 in August 2026). Its index error is 95%,
  against 4.7% for no change. It failed on 12 early decisions that had too
  little history to retrieve from.
- **The smoke test passed.** Kumo works where it was trained: on NVIDIA's own
  sample series (ETTh, hourly), 21 day-long windows had an error of 0.175,
  against 0.405 for no change. So the result is not a wiring fault. A general
  time-series model does not forecast market prices.

## Shadow mode

A new analyst does not trade on arrival. It records its probability for each
market every day (`analyst_predictions` in the fund store), the trade it would
have made, and is graded as markets resolve; it earns trust, and with it a
share of the fund's decisions, only from that record.

- **blend_model** (2026-11-09, `scripts/train_fund_blend.py`): a logistic
  regression on logit(market), logit(model) and their gap, trained on 80,988
  graded snapshots from 698 markets, each market weighted once. Time-split test
  on 116 later markets: Brier 0.1179 against the market's 0.1190 (difference
  -0.0011, 95% CI -0.0060 to +0.0042, so not yet distinguishable from the
  market). Raw model forecasts were worse than the market (+0.0076, CI excludes
  0); boosted trees overfit and were dropped. The weights lean on the market
  about nine times more than on the model.
- **rationale_check** (2026-11-09, `scripts/fund_rationale_check.py`,
  `.github/workflows/fund-rationale-check.yml`): Open-Jev 2B (Apache-2.0 LoRA
  and decision head on Qwen3.5-2B, run on GitHub's CPUs) reads each on-device
  forecast's rationale and says whether it concludes the event is likely; a
  number pointing the other way is flagged. It is a guard against the
  2026-11-08 inversions, not a forecaster. It blocked nothing until it went live
  on 2026-11-16 ("Rationale checker goes live", below).

### Shadow cleanup (owner, 2026-11-15)

The owner approved trading only on what has earned it. From 2026-11-15:

- **Prediction markets trade on the blend, not the raw model.** The raw
  on-device model trails the market (+0.0076 Brier, 95% CI excludes 0); the
  blend ties it. So `blend_model` is now the prediction-market analyst, and its
  odds also decide exits (`fund_cycle.prediction_market_signals`). Because the
  blend leans hard on the market, it rarely finds an edge, which means new
  prediction-market risk mostly pauses until the model earns a record. Held
  positions keep their original attribution and settle as before.
- **Retired** (`fund_cycle.RETIRED`, listed on the board with the reasons):
  - `weather_model`: lost money in every weather test.
  - `decided_ranges`: 0 of 1,141 decided ranges could be bought, so its
    100-fill verdict could never come.
  - `options_model`: straddles and condors failed their backtest (the put side
    trades as `put_premium`).
  - `vix_fade`: about 12 signals a year put its 50-trade verdict years away,
    and no same-night VIX price exists to trade it.
  - `event_model`: replaced by the blend, as above.
- **Kept:** `rationale_check`, the one remaining shadow analyst. It is a guard,
  not a trader.

### Rationale checker: CLM-8B against Open-Jev 2B (pre-registered 2026-11-16, before any result)

**Why.** The owner asked whether CLM-8B is a better checker than the Open-Jev 2B
that `rationale_check` runs. CLM-8B is from Stanford and NVIDIA (Apache-2.0,
September 2026). It is a trained pair of projection heads on a frozen Qwen3-8B
encoder, and it scores yes/no questions without writing text. This tests the
checker's one job: reading whether a rationale concludes the event is likely. It
is not a forecasting test.

**The two checkers, each as the job would run it on GitHub's CPU.**

- **Open-Jev 2B:** exactly as `fund_rationale_check.open_jev_checker` runs it
  (the pinned revision).
- **CLM-8B:**
  - CLM code at commit `d5f9ef0` (github.com/Contrastive-LM/CLM).
  - Head `CLM_v0.1-8B.pt` at Hugging Face revision `e939398`.
  - Encoder: Qwen3-8B Q8_0 (`Qwen/Qwen3-8B-GGUF` revision `7c41481`), served
    by llama.cpp `b12426` with last-token pooling.
  - The makers' encoder is Qwen3-8B in 16-bit on a GPU, which does not fit a
    16 GB runner. 8-bit is what Foresea would run, so 8-bit is what is tested.
- **The same input for both:** the state `{forecast_question, rationale}`
  (rationale cut at 3,000 characters, as in the job) and the job's yes/no
  question.

**Cases.**

1. **Known:** the 7 forecasts of 2026-11-08 in
   `tests/fixtures/rationale_check_cases.json`, of which 4 are inversions.
2. **Live:** every on-device forecast (`qwen3.5-9b-selfhosted`) with a
   rationale, made from 2026-11-09 00:00 UTC (after the confidence fix, #746)
   to 2026-11-16 00:00 UTC, whose number is clear (0.30 or less, or 0.70 or
   more).
   - The label is the side the number takes. After the fix, a clear number is
     taken to agree with its rationale. Where that is wrong, the error hits
     both checkers the same way.
   - A rationale repeated for the same market counts once.

**Measures.**

- **Main:** the Brier score of each checker's probability that the rationale
  concludes Yes, against the label, over the live cases. The difference is
  CLM-8B minus the 2B, with a 95% bootstrap interval that resamples markets
  (10,000 draws, seed 0).
- **Known cases:** inversions caught (of 4) and false flags (of 3), using the
  job's rule (a side is argued at 70%).
- **Live false flags:** clear live cases flagged "contradicts".
- **Speed:** median seconds per check on GitHub's runner, not counting loading.

**Verdict.**

- **SWITCH to CLM-8B** only if all of these hold:
  - the interval's high end is below 0 (CLM-8B is better);
  - on the known cases it catches at least as many inversions as the 2B, with
    no more false flags;
  - its live false flags are no more than the 2B's;
  - its median check takes 60 seconds or less.
- **KEEP the 2B** otherwise.
- **Too few to tell (KEEP):** fewer than 40 live cases, or fewer than 15
  markets.
- **Description only:** how often the two checkers agree, and each one's share
  of "unclear" answers.
- The checker stays in shadow either way; nothing is blocked.

#### Amendment (2026-11-16, before any checker's score was read)

The first run's case list held 52 clear on-device cases, but from only 10
markets (7 of them Yes). That is below the 15-market bar, because the on-device
model forecasts the same few markets every night. No checker's score had been
read when this was written, and that run was cancelled.

- **Added, live set B:** rationales from the other models in the store (the
  council and the hosted models). Same window, same clear-number rule. One case
  per model and market: the latest clear forecast in the window. The checker's
  skill, reading which side a rationale argues, is the same whoever wrote it.
- **Set A** is the on-device cases as first registered.
- **Running time:** set B is shuffled (seed 0) and placed after the known cases
  and set A. The cases are split across 12 runners for CLM-8B and 4 for the 2B.
  Each runner stops starting new cases after 150 minutes. A case not scored by
  both checkers is left out.
- **Verdict:** the same rules, applied to sets A and B together, with cases and
  markets counted across both. Each set's Brier difference is also reported,
  description only.

#### Result (2026-11-16): KEEP the 2B

Run 43820324331 on GitHub's CPU. Report: `reports/fund_rationale_checker_eval.json`.

- **Set B came back empty.** Only the on-device model stores a rationale with
  its forecast, so the live cases are set A alone: 52 cases from 10 markets (7
  argue Yes).
- **As registered, the verdict is "too few to tell", so the 2B stays.** But
  CLM-8B would not switch even with enough markets. It missed all 4 known
  inversions, and those 7 known cases do not change with more data.

| | Open-Jev 2B | CLM-8B |
| --- | --- | --- |
| Known cases right (of 7) | 7 | 1 |
| Inversions caught (of 4) | 4 | 0 |
| Live Brier (52 cases) | 0.005 | 0.294 |
| Live false flags | 0 | 7 |
| Live "unclear" answers | 2% | 73% |
| Median seconds per check | 12.4 | 15.5 |

- **Brier difference:** CLM-8B minus the 2B is +0.289 (95% CI +0.160 to
  +0.424), so CLM-8B is worse. A flat 50% on every case would score 0.25.
- **Why it fails:** CLM-8B reads "yes" but barely reads "no". On rationales
  that argue Yes it gives 0.91 to 0.95. On rationales that argue No it gives
  0.32 to 0.87, mostly about 0.5. The setup check showed the same: 0.91 for "rain
  is very likely" and 0.47 for "rain is very unlikely". Most of the on-device
  model's rationales argue No.
- **Caveat:** it was tested at 8-bit through llama.cpp, not at the makers'
  16-bit on vLLM. 8-bit is what Foresea could run.

### Rationale checker goes live (owner, 2026-11-16)

The owner approved making Open-Jev 2B a live guard on the on-device model's
forecasts. Until now it only flagged; from here it removes.

- **The rule.** When the checker says a forecast contradicts its own rationale
  (the rationale argues one side at 70% or more and the number points the other
  way), the fund drops that forecast before the blend sees it
  (`fund_cycle.guard_board`). With no model number, the blend has nothing to
  price that market with, so the fund opens no new position there. It also does
  not exit a held one on that forecast, because the exit rule only acts on a
  fresh forecast.
- **Same market, same forecast.** A check counts only for the forecast it read
  (same market, same forecast time). A newer forecast is never dropped for an
  older one's rationale.
- **Not yet checked means used as it is.** The checker runs after each
  mark-to-market tick. The fund trades at 01:00, 02:00, 13:00 and 14:00 IST,
  hours after the 22:00 IST nightly forecast, so forecasts are normally checked
  first. A forecast the checker has not reached is used unchanged, and the page
  counts these.
- **Why now.** On the known cases it caught all 4 inversions of 2026-11-08 with
  no false flags. On 52 live clear cases from 10 markets it made no false flags
  and was unclear on 2% (Brier 0.005, PR #796). The cost of a false flag is
  small: it skips one market's blend, and the blend leans on the market about
  nine times more than on the model.
- **What is recorded.** Every check is recorded as before (`analyst_predictions`,
  analyst `rationale_check`, now mode `live`). Every dropped forecast is also
  recorded with the market price at the time (analyst `rationale_dropped`), so
  each drop can be graded when its market resolves.
- **When it goes back to shadow.** Once 10 dropped forecasts have resolved, if
  the blend built from them would have beaten the market's Brier on those
  markets, the drops removed real edge and the checker returns to flagging only.

## Live Polymarket decided-ranges test (pre-registered 2026-11-10, before any live record)

**Why.** Price history could not show whether a range the airport readings had
already decided could still be bought: most of its prices predated the deciding
reading (Polymarket weather evaluation, below). This test records in real time
what Polymarket's order book actually offered.

**When.** At every fund run (the board publish job, about every 30 minutes) from
2026-11-10. It records and does not trade.

**Markets.** Open Polymarket "Highest temperature in ..." events that settle on
the METAR rule and end within 3 days.

**Readings.** aviationweather.gov METARs for each station over the last 30 hours,
read as the market's own rules read them:

- routine reports only (a SPECI does not count);
- the temperature from the T-group in tenths when it is present, otherwise the
  whole degrees in the report's body.

The running high is the largest reading since local midnight at the station,
rounded as the market rounds.

**Decided.** As in that evaluation's Test 2. A range is decided No once the
rounded high reaches its top whole degree plus one. An "or higher" range is
decided Yes once the high reaches its bottom plus one.

**Fill.**

- Walk the asks of the decided side's token from the best price up.
- Take only levels at or below 99 cents where a dollar pays more than the price
  plus Polymarket's weather taker fee (0.05 x price x (1 - price)).
- Spend up to $100 per range.
- Each range fills once, at the first run that finds it decided with something
  to buy. Decided ranges with nothing to buy are counted.

**Grading.** At settlement (Gamma's outcome prices): net return per dollar =
(payout - cost - fee) / (cost + fee).

**Verdict.** Due once 100 fills have settled over at least 7 settlement days.

- **GO:** the mean net return per dollar has a 95% interval, from 2,000 bootstrap
  draws over settlement days, entirely above zero. The fund then buys decided
  ranges at the asks within its limits.
- **NO-GO:** anything else. The rule is dropped.

Dollars that could be filled per day are reported alongside.

## News sentiment evaluation (pre-registered 2026-11-09, before any result)

Question: does headline sentiment predict the next day's move well enough to
trade? Fixed before the data is seen:

- **Models:** ProsusAI/finbert (CC-BY-NC-SA-4.0, evaluated for research only)
  and mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis
  (Apache-2.0, the one the fund could deploy). CrudeBERT has no license and
  is not used.
- **Headlines:** GDELT DOC 2.0 (free with attribution), English, the last
  three months, four groups: Indian equities, US equities, gold, crude oil.
- **Signal:** for each trading day t and instrument, the mean of
  P(positive) - P(negative) over headlines seen in the 24 hours before that
  instrument's close; no signal with fewer than 5 headlines. Nothing after
  the close is used.
- **Target:** the next close-to-close return. Instruments: Nifty 50 and Nifty
  Bank (Indian equities, close 10:00 UTC), S&P 500 (US, 20:00 UTC), MCX gold
  (18:00 UTC), WTI (18:30 UTC).
- **Split:** the first half of the dates calibrates only the threshold tau
  (the median |signal|); the sign is fixed (positive sentiment means long).
  Everything below is measured on the second half.
- **Metrics:** pooled Spearman correlation of signal and next-day return;
  a rule that goes long above +tau, short below -tau, holds one day, and pays
  0.05% per round trip on index futures and 0.10% on gold and oil; its mean
  net return per trade against always-long on the same days. Confidence
  intervals bootstrap over dates (keeping same-day instruments together), at
  97.5% because two models are tested.
- **GO**, for a model, only if all four hold: at least 150 test
  instrument-days with a signal; the correlation's interval above 0; the
  rule's net mean interval above 0; the rule beats always-long. Otherwise
  **NO-GO**: the model stays a shadow analyst, recording daily, and the test
  is re-run each month on the growing forward record.

### Amendment 1 (2026-11-09, before any data from the new source was read)

GDELT's rate limit let a 150-minute collection gather about 9 days of
headlines (909 in all), far short of the sample the rule needs, so the
headline source changes. **The signal, window, 5-headline minimum, split,
threshold, costs, metrics, 97.5% intervals and the four GO conditions are
unchanged.**

- **Headlines:** the `idleengine/financial-news-multisource` corpus, used
  under its non-commercial research terms (accepted by the owner), subsets
  `sp500_daily_headlines`, `cnbc_headlines`, `finsen_us_2007_2023`,
  `yahoo_finance_felixdrinkall`, `bloomberg_reuters` and
  `us_financial_news_2018_jeet` (FNSPID, 11 GB, and Reddit are left out).
  Only each item's first line (its headline) is scored.
- **Groups:** a headline joins a group when it matches that group's terms
  (US equities: S&P, Wall Street, Dow, Nasdaq, U.S. stocks; crude: crude,
  oil price(s), Brent, OPEC, WTI; Indian equities: Nifty, Sensex, Indian
  shares/stocks); every `sp500_daily_headlines` item is US equities.
- **Timing:** minute-level timestamps are used as given; a day-level item
  (stamped midnight UTC) is treated as seen at the end of its UTC day, so it
  can never inform that day's close.
- **Instruments and period:** S&P 500 (FRED, November 2016 on), WTI (FRED),
  Nifty 50 and Nifty Bank (Upstox, 2008 on), each over the dates where its
  headlines and prices overlap. **Gold is dropped from this test:** FRED no
  longer serves the LBMA fix and the alternative tried sits behind a bot
  check, which we do not get around; gold is judged on the forward record
  with MCX prices instead.

### Result (2026-11-09): NO-GO for both models

Run as pre-registered (`reports/fund_finbert_eval.json`). About 186k headlines
were built; 43k fell inside an instrument's window and were scored. The test
half had 1,513 instrument-days (S&P 500 1,109, WTI 396, Nifty 4 each), well
above the 150 required.

| | FinBERT | DistilRoBERTa |
|---|---|---|
| Rank correlation with next-day return | 0.005 (CI −0.056 to 0.068) | −0.008 (CI −0.070 to 0.054) |
| Rule's mean net return per trade | −0.05% (CI −0.32% to 0.22%) | −0.07% (CI −0.28% to 0.16%) |
| Beats always-long | yes | no |

Headline sentiment did not predict the next day's move, so neither model
trades in the fund. Re-running on the same corpus would change nothing; a new
test needs new data, such as sentiment recorded forward in shadow mode.

## Weather evaluation (pre-registered 2026-11-10, before any result)

**Question.** Does a calibrated forecast from eight weather models price Kalshi's
daily high-temperature markets better than the market does, by enough to pay
Kalshi's fees? If it does, the weather analyst trades; if not, it records its
predictions in shadow mode until a second test.

**Markets.** Every settled daily `KXHIGH*` series that settles on The Weather
Company (24 US cities, from New York and Los Angeles to Trenton). Kalshi moved
these contracts to The Weather Company on 2026-09-02, so the test uses events
from 2026-09-03 to the last settled day. The outcome is each market's result;
the observed high is its event's `expiration_value`.

**Prices.** Kalshi's hourly event candlesticks. At each decision time, the last
hourly candle that closed at or before it (no more than 3 hours earlier),
using its yes bid and yes ask closes.

**Forecasts.** Open-Meteo's Previous Runs API: hourly 2 m temperature at the
station's NWS coordinates from GFS, ECMWF IFS, ECMWF AIFS, ICON, GEM, JMA, UKMO
and Meteo-France, in degrees Fahrenheit. Each model's high is its largest hourly
value over the local calendar day.

**Decision points** (the fund's two cycles), with forecasts no newer than a
real cycle would have had:

- **A:** 08:00 UTC on day D, that day's markets, `previous_day1` forecasts.
- **B:** 20:00 UTC on day D-1, the next day's markets, `previous_day2` forecasts.

**Model (fixed here, not tuned on the results).**

- Centre: the mean of the eight models' highs plus the city's bias. The bias is
  the mean of (observed minus model mean) over the city's last 30 settled days
  known at the decision (days up to D-1 for A, D-2 for B). It is zero with fewer
  than 7 such days.
- Spread: sigma squared = c + d x s squared, where s is the spread between the
  models. c and d come from least squares of squared de-biased errors on s
  squared, over every city's last 45 known days. Sigma is at least 1 degree F.
- The high is Normal(centre, sigma). A bracket's chance uses whole degrees: "61
  to 62" is 60.5 up to 62.5, "less than 61" is below 60.5, "greater than 68" is
  68.5 and above.
- Decisions count from the first day with at least 21 days of prior
  observations across cities for the spread fit.

**Trading rule.** The fund's event rule unchanged, except that the fee is
Kalshi's own (0.07 x price x (1 - price) per contract) instead of the flat 2%:

- buy Yes at the ask, or No at 1 minus the bid;
- only when the model's chance beats the price by at least 5 points, and by at
  least 5% per dollar after the fee;
- only at prices from 3 to 97 cents;
- only when the forecast is within 30 points of the mid.

Each trade risks one dollar and is held to settlement.

**Metrics.**

1. Brier skill against the market's mid, on every bracket with both quotes:
   1 - Brier(model) / Brier(market).
2. The rule's mean net return per dollar.

Confidence intervals: 95%, from 2,000 bootstrap draws that resample settlement
dates, so all of a day's brackets move together. Results are reported by
decision point and by city, but the verdict is on everything pooled.

**Verdict.**

- **GO:** the rule's mean net return per dollar has a 95% interval entirely
  above zero. The weather analyst then trades at the starting trust (0.25),
  under the fund's limits.
- **SHADOW:** anything else. The analyst records its predictions every cycle,
  and the test is re-run unchanged once 60 more days have settled.

No setting above may be changed after the results are seen. A variant can only
be tested as a dated amendment written before it is run.

### Result (2026-11-10): SHADOW

Run on every settled day from 2026-09-24 to 2026-11-08: 24 cities, 13,104
brackets priced, 10,894 with both quotes. The first run lost Oklahoma City to a
Kalshi rate limit (HTTP 429). Requests now retry, and the run was repeated on
the full 24 cities, with nothing else changed.

| | Trades | Mean return per dollar, after Kalshi's fee (95% CI) | Brier skill against the market (95% CI) |
|---|---|---|---|
| Pooled | 4,960 | -25.2% (-32.5% to -17.5%) | -22.1% (-25.7% to -18.7%) |
| A: 08:00 UTC, that day's markets | 2,324 | -23.8% (-32.4% to -14.8%) | -24.1% |
| B: 20:00 UTC, the next day's markets | 2,636 | -26.4% (-34.0% to -18.2%) | -20.3% |

The model's own chances were roughly right: brackets it gave 15-30% happened
20% of the time, and those it gave 30-50% happened 40% of the time. The market
was sharper. Its favourite bracket for a day was priced at a median of 53 cents
(half the days between 45 and 61). The model's favourite got a median of 40%,
because it works from runs a day or more old. When the two disagreed, the market
was usually right. Only New
York City came out ahead (+3.3% on 183 trades), well within chance.

So the weather analyst records in shadow mode. Live, it uses the newest model
runs, which the test could not use without looking ahead, so its shadow record
will show whether fresher forecasts close the gap. The test is re-run unchanged
once 60 more days have settled. The report is `reports/fund_weather_eval.json`.

## Decided-ranges evaluation (pre-registered 2026-11-10, before any result)

**Question.** A day's high can only rise. Once the airport thermometer has
passed a range, that range has lost, and an "or above" range below the reading
has won. Does buying the side that has already won, at the fund's afternoon
cycle, make money after Kalshi's fee? The risk is that settlement uses The
Weather Company's reading, not the airport's.

**Markets and prices.** The same 24 cities and days as the weather evaluation
(settled 2026-09-03 to 2026-11-09). Kalshi's hourly event candlesticks: the last
candle that closed at or before the decision, no more than 3 hours earlier, and
its yes bid and yes ask closes.

**Readings.** Every routine and special METAR at the settlement station, from the
Iowa Environmental Mesonet archive (`tmpf`, degrees F). The running high is the
largest reading since local midnight, up to the decision.

**Decision.** 20:00 UTC on day D, the fund's 01:30 IST cycle, on that day's
markets. Every hour from 18:00 to 23:00 UTC is also reported, for description
only.

**Decided ranges.** A range pays Yes on a settled high in [low, high) on half
degrees, as in the weather evaluation. To cover the gap between airport readings
and the settlement value, a range counts as decided only with a 1 degree F
margin:

- **Decided No:** the running high is at least the range's top plus 1 degree.
  This covers "or below" ranges and in-between ranges.
- **Decided Yes:** for an "or above" range, the running high is at least its
  bottom plus 1 degree.

**Trade.** Buy the decided side: No at 1 minus the yes bid, Yes at the yes ask.
Only at a price of 99 cents or less, and only when a dollar pays more than the
price plus Kalshi's fee (0.07 x price x (1 - price)). Each trade risks one dollar
and is held to settlement.

**Metrics.**

- Trades, wins and losses.
- The mean net return per dollar, with a 95% interval from 2,000 bootstrap
  draws over settlement dates.
- The worst day.
- How often the settlement contradicted a decided call.

**Verdict.**

- **GO:** at least 100 trades, and the mean net return's 95% interval is
  entirely above zero.
- **NO-GO:** anything else. This rule is mechanical, so a NO-GO drops it rather
  than shadowing it.

Kalshi's history carries no order sizes, so a GO says nothing about how much
can be bought. Live fills would be limited to the size the order book shows at
the price.

### Result (2026-11-10): NO-GO

By 20:00 UTC on the 46 settled days, the airport readings had decided 1,818
ranges across the 24 cities:

- 1,808 were already priced at a full dollar for the side that had won, which
  leaves nothing to gain.
- 8 had no quote.
- 2 were cheaper. One won, buying a decided Yes at 91 cents. The other lost: on
  2026-10-24 Denver's airport read 60 degrees F, The Weather Company settled at
  57, and the market had priced exactly that.

The settlement contradicted the airport call once in 1,818 times. The market is
faster than a twice-a-day cycle on outcomes that are already known, and a
2-trade sample fails the 100-trade minimum anyway. The rule is dropped. The
report is `reports/fund_weather_lock_eval.json`.

## Polymarket weather evaluation (pre-registered 2026-11-10, before any Polymarket price was read)

**Why.** Kalshi's weather markets priced forecasts and already-decided ranges
better than the fund could (both results above). Polymarket's daily
highest-temperature markets cover about 57 cities. Most are outside the US, and
most have far less money behind them. They also settle on the airport's own
routine METAR readings. This tests the same two rules there.

**Markets.** Every settled Polymarket "Highest temperature in ..." event whose
rules settle on the hourly temperature remark of routine METAR observations, in
whole degrees after the stated rounding (nearest degree, halves up; Fahrenheit
markets convert from Celsius first). From all such events ending
2026-04-01 to 2026-11-08, a random sample of 2,000 events is drawn with seed
20261110 before any price is read. Ranges: "N°C", "N°C or below", "N°C or
higher", "N-N°F", "N°F or below" and "N°F or higher", read as half-degree bounds
in the market's unit. The outcome is each market's settled price, 1 or 0.

**Prices.** Polymarket's hourly price history (CLOB `prices-history`): the last
point at or before the decision, no more than 3 hours earlier. The history
gives one price, not a bid and ask, so a buy costs that price plus 1 cent, and a
No costs 1 minus the price plus 1 cent. The fee is Polymarket's weather taker
fee, 0.05 x price x (1 - price) per share. Half-spreads of 0.5 and 2 cents are
also reported, for description only.

**Stations and readings.** The ICAO code in each event's rules, with its
coordinates from OurAirports, and every routine METAR from the Iowa Environmental
Mesonet archive. The settlement value is rebuilt from those readings with the
market's own rounding.

**Decisions.** At the fund's two cycles, 08:00 and 20:00 UTC, while the event is
open.

**Test 1: forecast model.**

- The weather evaluation's model unchanged (bias over 30 days, spread fit over
  45, at least 21 days of history, Normal), in the market's unit. The minimum
  sigma is 0.5 degrees C or 1 degree F.
- The bias and spread come from the rebuilt settlement values, known through the
  day before the decision.
- Only decisions before 09:00 local time on the day, within 36 hours of it.
- Forecasts use Open-Meteo's `previous_dayK` runs, with K the smallest number of
  days that keeps every run at least 6 hours older than the decision, across the
  whole local day.
- Rule: the fund's event rule with the 1-cent half-spread and Polymarket's fee.
- GO if the mean net return per dollar has a 95% interval (bootstrap over
  settlement dates) entirely above zero. Otherwise SHADOW.

**Test 2: decided ranges.**

- At either cycle while the local day is under way: the running high is the
  largest routine reading since local midnight, rounded as the market rounds.
- Decided No when that rounded high is at least the range's top plus one whole
  degree. Decided Yes for an "or higher" range when it is at least the range's
  bottom plus one whole degree.
- Buy the decided side at the price plus 1 cent, if that is 99 cents or less and
  a dollar pays more than the price plus the fee.
- GO with at least 100 trades and a 95% interval of the mean net return entirely
  above zero. Otherwise NO-GO.

Nothing above may change once a Polymarket price has been read.

### Result (2026-11-10): Test 1 SHADOW; Test 2 GO on paper but invalid

Only 816 settled events used the METAR rule, all from the last 17 days (earlier
events settled on another source), so the whole set was used instead of 2,000.
48 stations. The settlement rebuilt from the archive's readings matched the
winning range for 779 of the 816 events.

- **Test 1 (forecast model): SHADOW.** 26,380 ranges were priced, giving 6,331
  trades. The mean net return per dollar was -14.0% (95% CI -21.6% to -4.6%), and
  Brier skill against the market -17.1%. As on Kalshi, the market beat the
  models.
- **Test 2 (decided ranges): GO under the written rule.** There were 165 trades
  and none lost. The mean net return was +55.6% (95% CI +43.7% to +65.9%), at a
  mean price of 76 cents.

**Test 2's verdict is not acted on, because the test was flawed.** A check made
after the run found that 130 of the 165 trades used a price point set before the
airport reading that decided the range. Price history is hourly and may be up to
3 hours old at a decision, so those prices were no longer on offer once the
outcome was known. The other 35 trades used later points, but the history holds
one quoted price, not the ask. On a thin book that number can stay unchanged
long after the book has moved.

Price history cannot settle the question. A live test can: at each cycle, take
the decided ranges from the latest METARs, the best ask and its size from
Polymarket's public order book, and record what could really have been bought,
graded at settlement. That test needs its own dated pre-registration before it
runs. The report is `reports/fund_polymarket_weather_eval.json`.

## Kalshi hourly temperature test (pre-registered 2026-11-12, before any hourly market's price was read)

**Why.** The owner shared a trader's account of profiting on Kalshi's hourly
temperature markets from July to September 2026. The trader used a fast US
model (HRRR) and the latest readings. Our daily-high tests lost because the
market had fresher information than our models, and fresh information matters
most in an hour-ahead market. On 2026-09-10 Kalshi replaced its airport-based
hourly series with ones that settle on its own Kalshi Weather Index. Each now
trades about 150,000 to 300,000 contracts a day. Before this was written, only
volumes, rules and settlement values had been looked at, no prices.

**Markets.** Every settled event of `KXTEMPNYCHS` (New York), `KXTEMPLAXHS`
(Coastal Los Angeles), `KXTEMPCHIHS` (Chicago Metro) and `KXTEMPMIAH` (Miami)
whose rules settle on Synoptic Data, that is, on the Kalshi Weather Index. The
settlement hours run from 2026-09-10 15:00 UTC to 2026-11-11 23:00 UTC.

- Each event is one hour H, with about ten "above X.99°" markets. It opens at
  H minus 1 hour and closes at H.
- The index is Kalshi's minute-by-minute average of one-minute ASOS readings
  from each city's airports:
  - New York: KLGA, KEWR, KTEB, KCDW, KHPN, KFRG, KSMQ, KISP
  - Los Angeles: KHHR, KLAX, KSMO, KLGB, KSNA
  - Chicago: KMDW, KORD, KPWK, KDPA, KARR
  - Miami: KMIA, KOPF, KFLL, KFXE, KPMP
- Kalshi publishes each minute's value 5 minutes later.
- The settled value is the event's `expiration_value`. The outcome is each
  market's result.

**Decision.** At 50 minutes before H, which is 10 minutes after the market
opens.

**Inputs, as known at the decision.**

- **Latest reading (L):** the same city's settled value for hour H-1. Kalshi
  publishes it 55 minutes before H.
- **HRRR:** NOAA's HRRR archive on AWS (`noaa-hrrr-bdp-pds`, hourly runs).
  The test reads the 2 m temperature field (`TMP:2 m above ground` in the
  `wrfsfcf` files) at the grid point nearest each member station, and takes
  the mean over the city's stations. It uses the newest run initialised at
  least 2 hours before the decision, which is the run 3 hours before H. A
  missing file means no forecast for that hour.
- **Change (Δ):** that run's forecast for H minus its forecast for H-1 (lead 3
  hours minus lead 2 hours).

**Model (fixed here, not tuned on the results).**

- Centre: f = L + Δ.
- Errors: settled value minus f, for the same city's earlier hours. Only hours
  from the last 21 days at the same local hour (plus or minus 2 hours) count,
  and only those settled by the decision (H-1 and earlier). With fewer than 40
  such errors, the model makes no forecast.
- The chance that "above k" pays Yes is (the number of errors e with f + e
  greater than k, plus 0.5) divided by (the number of errors plus 1).

**Prices.** Kalshi's event candlesticks at one-minute periods, from the market's
open to the decision. The test uses the last candle that closed at or before the
decision, and its yes bid and yes ask closes. These are the order book's best
bid and ask, not a last trade price, so the Polymarket test's stale-price
problem does not arise.

**Trading rule.** The weather evaluation's rule, unchanged:

- buy Yes at the ask, or No at 1 minus the bid;
- only when the model's chance beats the price by at least 5 points, and by at
  least 5% per dollar after Kalshi's fee (0.07 x price x (1 - price));
- only at prices from 3 to 97 cents;
- only when the model is within 30 points of the mid.

Each trade risks one dollar and is held to settlement.

**Metrics.**

1. Brier skill against the market's mid, on every market with both quotes.
2. The rule's mean net return per dollar.

Both get 95% intervals from 2,000 bootstrap draws that resample UTC dates (seed
20261112). These are reported for description only, not judged:

- results by city and by local time of day (0-6, 6-12, 12-18 and 18-24);
- the same model without HRRR (f = L);
- the trader's rule: trade whenever the model beats the price by 10 points,
  with no other filter.

**Verdict.**

- **GO:** at least 100 trades, and the mean net return's 95% interval is
  entirely above zero. An hourly paper recorder is then built, with live order
  books and the live index. It must pass its own pre-registered test before the
  fund trades these markets.
- **NO-GO:** anything else. Hourly markets are dropped for now.

**Known limits.**

- The candles carry no order sizes, so a GO says nothing about how much could
  be bought.
- HRRR files usually arrive about an hour after their run starts, so a live
  system could often use a run one hour newer. The 2-hour margin keeps the test
  honest but slightly understates HRRR.
- L is 5 minutes older than the freshest index minute public at the decision.

No setting above may change once an hourly market's price has been read. A
variant can only be tested as a dated amendment written before it is run.

### Result (2026-11-12): NO-GO

The run covered settlement hours from 2026-09-18 to 2026-11-11. The first 8 days
only built up the error history. That gave 5,030 forecast hours across the four
cities and 50,449 markets priced, 16,690 of them with both quotes at the
decision. HRRR came from 2,956 NOAA files.

| | Trades | Mean return per dollar, after Kalshi's fee (95% CI) | Brier skill against the market (95% CI) |
|---|---|---|---|
| Pooled | 6,065 | -44.5% (-49.9% to -38.9%) | -52.9% (-58.4% to -47.6%) |
| New York | 1,171 | -35.0% (-45.4% to -23.5%) | -39.1% |
| Coastal Los Angeles | 1,525 | -39.7% (-52.7% to -24.2%) | -55.9% |
| Chicago Metro | 1,432 | -50.5% (-58.6% to -41.4%) | -47.0% |
| Miami | 1,937 | -49.7% (-59.7% to -39.1%) | -66.0% |

What the run shows (description only):

- **The model's own chances were roughly right.** Markets it gave 15-30% came
  true 22% of the time; markets it gave 50-70% came true 60% of the time.
- **HRRR helps.** In New York the model's centre was off by 0.53 degrees F on
  average, against 1.29 for assuming no change. Without HRRR, Brier skill was
  -82% and the return -58%.
- **The market is much sharper.** On New York markets with both quotes, the
  model's Brier score was 0.113 against the market's 0.082. A typical loss: the
  market priced a rung at 95-98 cents, the model said 85-90%, and the market was
  right. Traders see every index minute 5 minutes after it happens and can
  follow the trend within the hour. A model that applies three weeks' typical
  errors to the last hour's reading cannot keep up.
- **No time of day made money:** night -39%, morning -54%, afternoon -48%,
  evening -36%.
- **The trader's rule also lost.** Buying whenever the model beat the price by
  10 points lost 34% (95% CI -41.5% to -25.0%) over 6,520 trades.

The trader's July-September profit fits the account given: it came from one
market maker's loose opening quotes on the old airport series. That inefficiency
ended in late September. A model edge that still works would have shown up
here. Hourly markets are dropped for now. The report is
`reports/fund_hourly_temp_eval.json`.

### Amendment (2026-11-12): opening prices (pre-registered before any opening price was read)

**Why.** The trader's profit came from a market maker's loose prices at each
market's opening, not from a forecasting edge. The test above traded 10 minutes
after the open, by which time any loose prices would be gone. This amendment
asks whether the opening prices themselves are loose. The same download holds
one-minute candles from each market's open: 5,836 of 5,875 hours have a candle
for the first minute. Only their timestamps were looked at before this was
written.

**Opening price.** For each market, the candle covering the first minute after
the market opens (it ends 60 seconds after the open). The test uses that
candle's opening yes bid and yes ask, which is the first book of the minute.
A market without that candle, or without both values, has no opening price.
The book at the end of that minute (the candle's closes) is reported for
description only.

**Test 1: ladder mismatches (no model).** "Above k" can only be worth less as k
rises. If the opening ask for a lower rung is below the opening bid for a
higher rung, buying Yes on the lower rung and No on the higher rung costs less
than $1 and pays at least $1 whatever the reading.

- Each such pair counts when its payout beats its cost plus Kalshi's fee on both
  legs.
- For each hour, only the pair with the largest guaranteed profit counts.
- The verdict counts hours with such a pair, and checks the settled payouts.
- **GO:** at least 100 hours, out of all the hours priced at the open.
- **NO-GO:** fewer.

**Test 2: the model at the open.** The same model, with only what is known when
the market opens (1 hour before H):

- **Latest reading:** the settled value for hour H-2. Kalshi publishes H-1's
  value 5 minutes after the open.
- **HRRR:** the same run as the test above (3 hours before H). The change is
  now its forecast for H minus its forecast for H-2 (lead 3 minus lead 1).
- **Errors:** from hours settled by the open (H-2 and earlier). Otherwise
  unchanged: the last 21 days, the same local hour plus or minus 2, at least 40
  errors, and the same chance formula.
- Rule, fee, $1 per trade, metrics and bootstrap as in the test above, at the
  opening prices.
- **GO:** at least 100 trades, and the mean net return's 95% interval is
  entirely above zero.
- **NO-GO:** anything else.

**What follows.** If either test passes, the next step is a live paper listener,
under its own pre-registration. It would read Kalshi's book a few seconds after
each hour's opening and count only prices still on offer. Minute candles show
which prices were on offer, but not whether a slower bot would have got them,
so a backtest pass alone does not justify trading. If both fail, the
opening-prices idea is dropped with the rest of the hourly markets.

**Known limits.**

- Opening values for different rungs may come from different seconds of the
  first minute. A Test 1 mismatch may never have been on offer at the same
  moment.
- The model is staler at the open than the market maker is. The market maker
  sees index minutes up to 5 minutes before the open; the model's reading is
  from 1 hour before the open.

The report is `reports/fund_hourly_open_eval.json`. No setting above may change
once an opening price has been read.

#### Result (2026-11-12): NO-GO on both tests

Across the four cities, 5,816 hours had an opening price.

- **Test 1 (ladder mismatches): NO-GO.** Only 14 hours had one, against the 100
  required: 3 in New York, 2 in Los Angeles, 4 in Chicago and 5 in Miami. Each
  did pay at least $1. The mean locked-in profit was 11 cents a pair, and the
  mean return +33% (95% CI +15% to +56%). But at fewer than one hour in 400,
  the whole two months held about $1.60 of locked-in profit per contract.
- **Test 2 (the model at the open): NO-GO.** 1,576 trades lost 58.9% per dollar
  (95% CI -71.8% to -44.6%). They were mostly cheap buys: a mean price of 11
  cents, and 6% won.

What the opening book looks like (description only):

- **No market had both a bid and an ask at the first instant**, out of 49,972
  priced. The book opens one side at a time. The most common first values were
  a 1-cent bid with no ask, or a 99-cent ask with no bid. So "loose opening
  prices" here are mostly placeholder orders on one side, not a market maker's
  two-sided mistakes.
- **By the end of the first minute, 25% of markets had both sides.** The same
  model there lost 59.8% per dollar (2,961 trades), with Brier skill -53%
  against the mid, the same as 10 minutes later.

The market maker's opening weakness described in the trader's account is not
there any more. The opening-prices idea is dropped with the rest of the hourly
markets, and no live listener will be built.

## Weather market-making test (pre-registered 2026-11-19, before any price was read)

**Why.** Every forecasting test above lost to the market: the people trading weather
markets know more than the fund's models. The owner asked whether making markets, earning
the bid-ask spread instead of predicting, could work. A market maker earns the spread only
when the traders who take its quotes are not better informed than its price. This test
measures that on Kalshi's history. Before this was written, only the trade feed's field
names and the series' fee type had been looked at, no prices.

**Markets.** Every settled daily `KXHIGH*` event of the 24 cities in the weather
evaluation, settlement days 2026-09-24 to 2026-11-18. Each event has about six range
markets.

**Data.**

- **Order book:** Kalshi's event candlesticks at one-minute periods over each market's
  trading life. A minute's yes bid and yes ask closes are the best bid and ask at the end
  of that minute.
- **Trades:** Kalshi's public trade feed for each market: time, yes price, size and the
  taker's side. A taker on "no" sold Yes into the bids; a taker on "yes" bought Yes from
  the asks. Block trades are left out.

**Paper quotes.** At the end of each minute whose book has both a bid and an ask, at least
3 cents apart:

- a bid one cent above the best bid and an ask one cent below the best ask, 10 contracts
  each;
- the quotes rest for the next minute only, then are replaced;
- no quote on a side that would take the market's net position past 50 contracts either
  way.

**Fills.** A trade in the next minute fills the paper bid when its taker sold Yes at or
below the paper bid, and the paper ask when its taker bought Yes at or above the paper ask.
The fill is at the paper price, for the trade's size up to what is left of the 10
contracts. A cent better than every displayed order, the paper quote would have been first
in line.

**Fees.** These series' fee type is "quadratic", which Kalshi charges takers only, so a
maker pays nothing. A maker fee of 0.0175 x price x (1 - price) per contract is also
reported, for description only. Kalshi's liquidity rewards are left out.

**Profit.** Every fill is held to settlement: a bought contract makes the result (1 or 0)
minus its price, a sold one its price minus the result.

**Metrics.**

1. The mean net profit per filled contract.
2. Total profit, contracts filled, and the markets and days quoted.

95% intervals come from 2,000 bootstrap draws over settlement days (seed 20261119). For
description only: results by city and by local time (before the settlement day, then
0-12, 12-18 and 18-24 on it); the half-spread earned at each fill, against the mid then;
and how far the mid moved against each fill 5 and 60 minutes later (adverse selection).

**Verdict.**

- **GO:** at least 1,000 contracts filled, and the mean net profit per contract has a 95%
  interval entirely above zero. A live paper market maker on real order books is then
  built, with its own pre-registered test, before any money is used.
- **NO-GO:** anything else. Market making in weather markets is dropped.

**Known limits.**

- A minute-end book misses quotes that came and went within the minute.
- The paper quote is assumed not to change what anyone else did. A real quote a cent
  better might draw more takers, or be stepped in front of.
- History shows trades, not the queue, so fills count only where the paper quote was
  strictly better than every displayed order.

The report is `reports/fund_weather_mm_eval.json`. No setting above may change once a price
has been read.

### Result (2026-11-19): NO-GO

All 24 cities, 7,908 markets over 55 settlement days; 7,587 markets had a book wide
enough to quote.

| | Contracts filled | Profit per contract (95% CI) | Total |
|---|---|---|---|
| Pooled | 1,305,473 | -1.06 cents (-1.19 to -0.94) | -$13,884 |
| With a 0.0175 x p x (1 - p) maker fee | | -1.36 cents (-1.49 to -1.24) | |

What the run shows (description only):

- **The spread was there, but informed traders took it back.** Each fill started 1.6 cents
  better than the mid. An hour later the mid had moved about 2.3 cents against it, and
  settlement left -1.06 cents. The traders who took the paper quotes knew where the price
  was going.
- **23 of 24 cities lost.** Newark was the worst (-4.6 cents a contract). Only San Diego
  made money (+2.3 cents on 15,633 contracts), within what one city in 24 can do by chance.
- **No time of day worked.** Before the settlement day -2.6 cents, 0-12 local -0.6, 12-18
  -1.1. The 18-24 bucket made +0.7 cents on 32,873 contracts, too few to act on.
- **Buying Yes lost more than selling it** (-1.5 against -0.6 cents a contract).
- Kalshi's liquidity rewards are left out. To break even they would have to pay about a
  cent for every contract filled.

So market making in weather markets is dropped, as the verdict rule says, and no live
paper market maker is built. With the forecasting tests above, this leaves no weather
strategy for the fund.


## Trend-following test (pre-registered 2026-11-15, before any result)

**Why.** The owner wants one system that looks across all markets for the largest
upside. The put-spread sleeve is the fund's one proven edge. It loses money when
the index falls hard, so a second engine that earns in falls is what would let it
grow. Time-series momentum (trend following) has decades of published evidence
across asset classes and tends to profit in long sell-offs. This tests it on
markets the fund can trade.

**Markets and data.** Daily closes.

- **Nifty 50 and Nifty Bank:** Upstox, from 2008.
- **Nasdaq-100:** FRED `NASDAQ100`, from 1986.
- **WTI crude and Henry Hub natural gas futures:** EIA's daily NYMEX
  contract-1 and contract-2 prices (`RCLC1`/`RCLC2` from 1983, `RNGC1`/`RNGC2`
  from 1994).

**Returns.**

- **Indices: excess returns over cash.**
  - Nifty: the daily price change minus 5% a year. That is a fixed estimate of
    Indian cash rates minus dividends. FRED has no current Indian short rate.
  - Nasdaq-100: minus the 3-month T-bill rate (`DTB3`) less 0.8% a year in
    dividends.
- **Futures: the return of the contract held.** The test holds contract 1 and
  switches to contract 2 five sessions before contract 1 expires. That is the
  usual index roll, and it steps past the April 2020 negative WTI price. Expiry
  follows NYMEX rules, counted in sessions with an EIA price:
  - WTI: the third session before the 25th of the month before delivery, or
    before the last session before the 25th when the 25th is not a session.
  - Gas: the third session before the first of the delivery month.

**The rule (fixed here, not tuned on the results).**

- **Signal:** the average of the signs of the past 63-, 126- and 252-session
  excess returns. It takes -1, -1/3, +1/3 or +1.
- **Size:** a 10% annual volatility target, from the last 60 sessions. The
  position is the signal times 10% divided by that volatility, capped at 3x.
- **Timing:** set after the close of each week's last session and held through
  the next week. A position earns from the session after it is set.
- **Costs:** per unit of position traded, 0.05% for index futures and 0.10% for
  commodity futures. The same is charged per unit held at each monthly roll
  (index futures roll monthly too).
- **Portfolio:** the equal-weight average of the markets that have a position
  that day.

**Test A: a source of returns.**

- Window: from the first week all five markets have a position (2009, after
  Nifty's warm-up) to the last full week.
- The portfolio's mean annual return after costs gets a 95% interval from 2,000
  bootstrap draws of calendar years (seed 20261115).
- **GO:** the interval is entirely above zero.

**Test B: a hedge for the put sleeve.** It asks whether trend made money in the
stretches when Nifty puts lost.

- Cut the window into back-to-back 21-session blocks, the put sleeve's holding
  period.
- Take the blocks in which the Nifty 50 fell 5% or more.
- Find the portfolio's mean return in those blocks, with a 95% interval from
  2,000 bootstrap draws of the blocks.
- **GO:** at least 15 such blocks, and the interval is entirely above zero.

**Verdict.**

- **GO:** Test A passes. Trend becomes a fund analyst under the usual limits,
  starting at the starting trust.
- **GO as a hedge:** Test B passes and Test A's mean is not negative. Trend then
  trades only as the put sleeve's offset, sized against it.
- **NO-GO:** anything else.

**Reported for description only:**

- each market alone;
- the three long-history markets from 1995 (Nasdaq-100, WTI, gas);
- Sharpe ratio, worst drawdown, and the worst and best years;
- the same test with Nasdaq-100 falls in place of Nifty's.

No setting above may change after a result is seen. A variant can only be
tested as a dated amendment written before it is run.

**Data note (2026-11-15, written after the download and before any result).**

- EIA's futures prices stop on 2024-04-05: EIA no longer publishes NYMEX
  settlements. WTI and gas therefore count only until their data ends. After
  that, the portfolio averages the three index markets, which keeps to "the
  markets that have a position that day".
- The computed expiries match NYMEX's last trading days where checked, for
  example 20 February 2015 for March 2015 crude and 28 January 2015 for
  February 2015 gas.

### Result (2026-11-15): NO-GO on both tests

The window ran from 16 January 2009 to 13 November 2026 (all five markets until
April 2024, the three index markets after).

- **Test A (a source of returns): NO-GO.** +0.3% a year (95% CI -1.9% to
  +2.7%), Sharpe 0.06. The worst fall was -22%, and 2026 was the worst year at
  -10%. Trend lost money on both Indian indices: Nifty 50 -0.3% a year, Nifty
  Bank -1.9%.
- **Test B (a hedge for the put sleeve): NO-GO.** There were 24 blocks of 21
  sessions in which the Nifty 50 fell 5% or more. Trend averaged -0.44% in them
  (95% CI -1.24% to +0.37%) and made money in only a third. Nifty's falls are
  mostly too quick for a 3-to-12-month signal to turn short in time. The Covid
  crash, the one long slide, was among the few gains (+3.1%). Using Nasdaq-100
  falls instead gives the same picture: -0.31% in 24 blocks.

For description only:

- The long-history markets did better. Nasdaq-100, WTI and gas together, from
  1995 to 2026, made +2.5% a year (95% CI +1.1% to +3.9%), Sharpe 0.43, with a
  worst fall of -12%.
- Nasdaq-100 alone, from 1987, made +3.0% a year (95% CI +0.6% to +5.7%).

That matches the published evidence: a small, slow premium in liquid US and
commodity futures. But the fund cannot trade it as tested. Its US access is
Kalshi perps, and MCX has months of history, not decades. In Indian indices,
trend neither earned nor hedged.

So trend following is not added. The put sleeve stays at its current size, with
nothing found yet to offset its crash risk. The report is
`reports/fund_trend_eval.json`.

## Scorecard and allocator (owner, 2026-11-16)

**Why.** Until now every analyst started at the same size (`DEFAULT_TRUST`),
whatever its evidence, so money went wherever signals were available. From
2026-11-16 money follows proven edge (build order step 5). These rules were
written before the scorecard was first run on the fund's ledger.

**One score.** Every strategy is scored the same way: return per dollar at risk
per position, after costs.
- Prediction-market contracts and option spreads: per dollar paid, which is the
  most they can lose.
- Pairs: per dollar of both legs' notional.

**Evidence.** Two sources, pooled.
1. An out-of-sample test reported in this unit (trades, mean, standard
   deviation). A test run on a different market from the one the fund trades
   counts as half its trades. In-sample backtests, and tests scored in another
   unit such as Brier, are not counted; the scorecard shows them as context.
2. The fund's own closed positions, each counted once (both legs of a pair are
   one position), including fees. A position belongs to the analyst with the
   largest attribution weight.

The pooled mean and variance weight each source by its counted trades. The
range is the mean plus or minus 1.96 standard errors.

**Status and size.** Sizes are multiples of each strategy's starting size: 2% of
the fund at risk per option spread, 5% per pair leg, and a sixteenth of the
Kelly bet per prediction market.
- **Proven:** at least 20 counted positions, and the low end of the range above
  zero. Size: a quarter of the Kelly bet at the low end (the low end divided by
  the variance, as a share of the fund at risk per position), divided by the
  starting size and kept between 0.5x and 2.5x. For prediction markets the
  starting position is taken as 2% of the fund.
- **On trial:** everything else still running. Half the starting size, so it
  builds a record with less money. A position counts the same at any size.
- **Failed:** at least 20 counted positions, and the high end of the range below
  zero. No money, and the scorecard flags it for retirement.
- **Retired** analysts get nothing. Held positions settle as before.

The scorecard is recomputed every fund cycle and sizes new positions only. All
other limits stay: 10% per position, 40% per asset class (10% for options), 15%
net per underlying and 20% in cash. Code: `fund_scorecard.py`.

**Every idea is listed.** The scorecard also lists every idea tested since
2026-11-09 that got no money, with its result, so the board keeps one record of
what was tried.

### First run (2026-11-16)

The fund had one closed position, carried over from the agent, so every score
comes from tests.

- **Put premium: proven.** The Nasdaq-100 test (283 trades, counted as 141.5)
  gives +10.3% per dollar at risk (range +3.9% to +16.7%). A quarter-Kelly bet at
  +3.9% is 6.4% of the fund at risk, above the limit, so the sleeve trades at
  2.5x: 5% at risk per spread, up from 2%. In that test, 10% at risk had a worst
  fall of -24%, so 5% sits at about half. The spread it holds keeps its size.
- **Commodity pairs: on trial,** 2.5% of the fund per leg (from 5%). There is no
  out-of-sample test, and no closed positions.
- **Blend analyst: on trial,** a 32nd of the Kelly bet per market (from a 16th).
  Its test was scored in Brier (a tie), and it has no closed positions.

**Bank Nifty added (2026-11-16).** Its put-spread test passed (see Bank Nifty put
spreads above), so put premium pools both tests: +8.8% per rupee at risk (range
+4.0% to +13.7%). Its two spreads move together (correlation 0.71), so each gets
the quarter-Kelly bet divided by 1.71: 4.1% of the fund at risk per spread, and
8.3% for both.

## Risk limits (owner, 2026-11-21)

**Why.** A Kalshi No on "any AI lab solves a Millennium Prize Problem before Dec 1" was
bought at 94 cents for 6% of the fund on 2026-11-08. On 2026-11-20 a Riemann hypothesis
proof was claimed, the market went from 2 to about 70 cents Yes in hours, and the position
lost about $400. Nothing in the fund said how much any one bet could lose, or warned when one
was losing. The owner asked that no position blindside the fund (`fund_risk.py`).

**Worst case.** Every position and order has one:

- a prediction-market contract: its whole value (it pays 0 if it loses);
- an option structure: its stake, which is sized as the most the structure can lose;
- a futures leg: its notional times a severe 20-session move (15% for commodities, 12% for
  indices). MCX copper fell 12% in the five sessions to 2026-11-20.

**Limits on new positions.**

- One position may lose at most 3% of the fund.
- Everything held together may lose at most 40%. Above that, no new risk is added until
  positions settle or shrink.
- A pair's two legs are sized together, so a limit never leaves one leg bigger.

**Alerts on held positions** (the board's Risk section): losing 2% of the fund, or half its
stake, or falling 1% of the fund since the last update. Positions opened before these limits
that could lose more than 3% are listed separately. **Nothing is sold automatically by these limits:**
selling a prediction market at its bid on a scare locks in the loss, and the Millennium
market can still settle No. Trimming an over-limit position is the owner's call. (Since 2026-11-29 a side
that loses half its price on two checks is sold: Graceful exits, below.)

**On 2026-11-21:** everything held could lose 46.5% of the fund, so new risk is paused. The
largest single worst case is the Venezuela No (Delcy Rodríguez) at 11.2%; three Iran-related
bets together are about 12%.

## Accounting checks (2026-11-25)

On 2026-11-25 the owner's Nifty Bank trim sold in rupees but was booked at one rupee per dollar:
the fund's value jumped from $9,473 to $23,899 on a false $14,393 profit (the real one was $8.84).
The cycle looked up a held position's currency on the board's position rows, which did not carry it.
Three changes stop it happening again and repair the record:

- **Positions carry their currency** (and multiplier) on every board row, so a sale finds its rate.
- **The ledger refuses a non-dollar fill without its rate** (a rate of 1.0 for rupees is refused).
- **Books check:** trading at the cycle's own marks barely moves the fund's value, so if a cycle's
  trades move it by more than 2% (`FUND_ACCOUNTING_TOLERANCE`), all of them are undone and listed
  as passed with the reason.
- **Corrections:** `configs/fund_corrections.json` re-books a named trade at its real rate once
  (`fund_ledger.reprice_trade`): its profit, the cash, the realized total and every fund value
  recorded since move by the difference, and the trade's note says so. Applied corrections are in
  the board's `corrections`.

## Risk limits bind held positions (2026-11-25)

The 3% per-position limit (Risk limits, 2026-11-21) only sized new positions. On 2026-11-25 the
fund's positions could lose 43% of it together, over the 40% total, so a relative-value pair
(zinc / lead, z +2.8) found no room. Six positions were over 3%, five of them bought before the
limit (the largest, a Polymarket NO from the old agent board, could lose 11%); the fund's one
large realized loss so far (-$585 on an inherited Kalshi NO, 6% of the fund) was such a bet.

Now every cycle sells down any held position whose worst case is over 3% of the fund, with the
same 10% slack as owner trims (`fund_orchestrator.plan(risk_trims=True)`, `FUND_RISK_TRIMS=1`).
Pair legs are left alone. The risk and cash a cycle's sales free count for its entries, so a
trim and the trade it makes room for can happen in the same cycle. Trims wait for their venue's
hours like every other order.

## Put-spread limit (owner, 2026-11-29)

The owner chose to raise the per-position limit from 3% to 4.1% of the fund for index put spreads only
(`fund_risk.MAX_LOSS_BY_ANALYST`). Everything else keeps 3%. Put premium is the only strategy that
passed two out-of-sample tests (Nasdaq-100 and Bank Nifty, +8.8% per dollar at risk pooled), and its own score
sizes each spread at 4.1%. Two spreads come to 8.2%, inside the 10% options cap, and they move together
(correlation 0.71), so a crash could cost most of it. The owner's 2026-11-22 instruction to trim the Bank Nifty
spread to 3% is withdrawn (`configs/fund_owner_actions.json`). It applies from the next spread sold: the sleeve still
holds one spread per index to expiry, so a spread held today is not topped up.
## Turn of the month (pre-registered 2026-12-06, before any result)

**Why.** The owner asked for more strategies to grow the fund. Stock indices have earned much of their return in the
few days around the turn of each month (Lakonishok and Smidt 1988; McConnell and Xu 2008 found it in 30 of 35
countries). The fund can trade Nifty and Bank Nifty futures and Kalshi's US Tech 100 perpetual, and was never tested on it.

**Rule.** Long the index from the close of the second-to-last session of each month to the close of the third session of
the next (four daily returns). The net return of a trade is the index's return, less the risk-free return over the
calendar days held (India: 6.5% a year; US: FRED's three-month bill, DTB3), less costs: 0.06% a round trip on NSE
futures, 0.10% on the Kalshi perpetual.

**Data.** Daily closes: Nifty 50 and Nifty Bank from Upstox's open candles (2008 on), the Nasdaq-100 from FRED
(NASDAQ100, 1986 on), through 2026-12-04 (`scripts/fund_tom_eval.py`).

**Verdict, per index.** GO if, over at least 150 trades, the 95% interval of the mean net return (4,000 bootstrap draws over
trades) is entirely above zero, both over the whole history and since 2013 (after the studies above). GO is the case for a
trial analyst, sized by the scorecard like the others; NO-GO is recorded and nothing changes. Described, not judged: the mean
of all other four-session windows, and the fund at 20% of its value per trade.

## Weekly Nifty put spreads (pre-registered 2026-12-06, before any result)

**Why.** The put spreads are the fund's only proven edge, and they trade once a month per index. Nifty also lists weekly
options (Bank Nifty's weeklies ended in November 2024). If weekly spreads earn the same premium, the sleeve could trade four
times as often.

**Rule.** The Nifty put-spread test unchanged except the horizon: every 5 sessions the index model is refit at the 5-session
horizon, `fund_options` picks the put credit spread from its distribution, priced with Black-76 at India VIX, half-spreads and
the 2% charges, and held to the close 5 sessions later. Holds never overlap (`scripts/fund_weekly_put_eval.py`).

**Verdict.** GO if, over at least 300 trades, the 95% interval of the mean net return per rupee at risk is entirely above zero,
both from 2010 and from 2019 (when weekly options became the market's busiest). India VIX is a 30-day volatility, so a GO is
not enough to trade: on the next session, the market's own price of the spread the rule would pick must be at least 80% of the
model's (`fund_options` on Upstox's live chain). Otherwise the backtest is taken to overstate the premium, and nothing changes.

### Result (2026-12-06): backtest GO

| | Trades | Mean net return per rupee at risk (95%) | Wins | Fund at 2% at risk a week | at 5% |
|---|---|---|---|---|---|
| 2010-2026 | 823 | +4.0% (+1.1% to +6.6%) | 81% | +3.9% a year, worst fall -12% | +9.3%, -29% |
| Since 2019 | 390 | +5.3% (+1.6% to +9.1%) | 82% | +5.4%, -8% | +13.3%, -20% |

Both intervals clear zero, so the backtest passes. It priced weekly options at India VIX, a 30-day volatility, so the rule
fixed beforehand still needs the market's own price (`scripts/fund_weekly_put_live_check.py`, on the session of
7 December). A preview on 4 December's last trades, which is not the verdict: the 15 December spread (25,350 / 24,950) paid
a credit of 59.2 at the market against 65.2 at the model, 91% (the bar is 80%). If the check passes, the weekly spread is a
new idea on trial at the starting size, 2% of the fund at risk; it sells the same downside as the monthly spreads, so a crash
would hit all of them (the owner's call, asked 2026-12-06).

### Live check (7 December): PASS; the weekly sleeve trades on trial at 2% (owner, 2026-12-07)

Run on the session of 7 December, after the close, on its last trades (`reports/fund_weekly_put_live_check.json`):
the rule picks the 15 December spread, 25,600 / 25,200, 6 sessions out. The market paid a credit of 65.6 against
75.5 at Black-76 on India VIX (14.96): 87%, above the 80% bar. The owner had answered "Yes, add them" if it passed.

- A new analyst, `weekly_put`, sells one Nifty weekly put credit spread at a time on the listed expiry nearest 5
  sessions out (3 to 8), held to expiry (`fund_options.WEEKLY_*`, `put_spread_signal(weekly=True)`). It trades only
  while the backtest says GO and the price check says PASS (`fund_cycle.weekly_sleeve_mode`; a preview does not count).
- It is on trial: its backtest reuses the Nifty data the monthly rule was designed on, so the scorecard counts none of it
  and its own record decides. While on trial it risks 2% of the fund per spread, the owner's size
  (`fund_scorecard.OWNER_TRIAL_SIZE`), not half the starting size; once its record has 20 positions it is proven
  (sized by its record) or failed (no money), as for every strategy.
- If the fund already holds a spread on the same Nifty expiry (a monthly spread near its end), the weekly one waits a
  week: the fund keeps one structure per index and expiry.
- The options cap rises from 12% to 14% of the fund (`orch.OPTION_CLASS_CAP`), so the two monthly spreads at 5% and the
  weekly at 2% fit with room for a held one's gains.
- Risk: all three spreads lose when Indian stocks fall sharply. In the backtest the weekly spreads alone at 2% had a
  worst fall of -12% (since 2019, -8%).

## Turn of the month: result (2026-12-06): NO-GO on all three

| | Trades | Mean net return a trade (95%) | Since 2013 (95%) | Other 4-session windows |
|---|---|---|---|---|
| Nifty 50 | 227 | +0.37% (+0.04% to +0.70%) | +0.23% (-0.06% to +0.53%) | -0.13% |
| Nifty Bank | 227 | +0.43% (-0.09% to +0.97%) | +0.20% (-0.25% to +0.65%) | +0.05% |
| Nasdaq-100 | 491 | +0.41% (+0.13% to +0.68%) | +0.20% (-0.16% to +0.56%) | +0.10% |

The effect was there in the older years and has roughly halved since the studies were published; since 2013 no interval clears
zero, so no index passes. Even at full strength it would add under 1% a year at 20% of the fund per trade. Nothing changes.

## Put spreads at 5% (owner, 2026-12-06)

The owner said the fund was "moving sideways" and asked to add to the profits. It was: 81% of it was cash, because the
index put spreads are the only strategy with a proven edge and they risked 4.1% of the fund each. The owner chose
"Raise to 5% each". In the two-index backtest (Nifty and Bank Nifty sold on the same days, 2010-2026), 2% each made
+3.1% a year with a worst fall of -8%, and 5% each +7.3% a year with a worst fall of -19.6%; in 22 of 194 months both lost.

- Each new spread risks 5% of the fund (`fund_scorecard.OWNER_SIZE`, `fund_risk.MAX_LOSS_BY_ANALYST`); the scorecard still
  shows the record's own 4.1%. A spread held now is not topped up: Nifty's next spread (after 8 December) and Bank Nifty's
  (after 29 December) are the first at 5%.
- The options cap counts the spreads' current value, so it rises from 10% to 12%; what the spreads may lose stays 5% each.

## Idle cash earns the T-bill rate (owner, 2026-11-29)

About $6,300 of the fund's $9,433 is cash, against a 20% floor of about $1,900. Limits are not what hold it back:
the index put sleeve (the only proven strategy) holds two spreads, and the other analysts have few signals. The
owner asked to keep cash "only if necessary" and otherwise put it to work, so idle cash above a $500 buffer is
treated as held in three-month US Treasury bills: interest accrues daily at FRED's DTB3 less 0.1 points
(`fund_cash.py`), on paper. It is credited to cash, recorded in `fund_interest`, shown apart on the board
(`cash_yield`), and never counted as trading profit or in any analyst's attribution. Money leaves for trades as before.

## A third index for put spreads (pre-registered 2026-11-29, before any price was read)

**Why.** The owner asked for more index-option bets. The sleeve sells Nifty and Bank Nifty spreads only. Other
indices with listed options and long history: Nifty Financial Services (FINNIFTY) and Nifty Next 50
(NIFTYNXT50), both from 2006 on Upstox. Nifty Midcap Select starts in 2022, too short to test; it is left out.

**Rule.** The Bank Nifty test unchanged (above) on each candidate: same decision rule, the index model on the
candidate with India VIX, strikes, Black-76 at India VIX times the candidate/Nifty 60-session volatility ratio,
half-spreads, 2% charges, held 21 sessions. Daily closes through 2026-11-27
(`scripts/fund_third_index_put_eval.py`).

**Verdict, per candidate.** GO if, over at least 60 trades, the 97.5% interval of the mean net return per rupee
at risk is entirely above zero. (97.5%, not 95%: two candidates are tested.)

**To join the sleeve a GO candidate must also:** move with each held spread at a correlation of at most 0.85 (a
more alike one adds little but risk), and have both legs of the spread the sleeve would pick now trade at least
20 lots in their latest session. If several qualify, the less correlated one joins. The 10% options cap stays: two
spreads at 4.1% leave 1.8% for a third, and raising the cap is the owner's call.

**If NO-GO, too alike or too thin:** the sleeve stays with two indices, and the test joins the scorecard's list of ideas
tested and not funded.

### Result (2026-11-29): no third index joins

| Candidate | Trades | Mean net return per rupee at risk (97.5% interval) | Return test | Correlation with Bank Nifty / Nifty | Options trade? |
|---|---|---|---|---|---|
| Nifty Next 50 | 193 (2010-2026) | +7.5% (+1.2% to +13.1%) | GO | 0.73 / 0.75 (at most 0.85: pass) | **No**: 2 of the 14 strikes nearest the index traded on 27 Nov; no quote near the money |
| Nifty Fin Service | 194 (2010-2026) | +7.1% (+0.9% to +12.8%) | GO | **0.94** / 0.83 (fail) | Legs too thin as well |

Both pass the return test, and the rule needs more. FinNifty is nearly the same bet as Bank Nifty, which the fund
holds. Nifty Next 50 is different enough, but its options barely trade, so a spread on it could not be
bought or sold at a fair price. The rule fixed beforehand keeps the sleeve at two indices. The options can be checked
again in the future: the return test stands, and liquidity is the part that can change. (A first version of the
script matched the held spreads by exact day and found no overlap; the correlations above price the Nifty and
Bank Nifty spreads on each candidate's own decision days. The verdicts did not change.)
## Volatility-premium timing for the put spreads (pre-registered 2026-11-30, before any result)

**Why.** The owner wants the papers' knowledge to improve the Nifty option and commodity trading. Papers on the
variance risk premium say selling options pays when implied volatility sits above realized. The sleeve sells every
time, so the question is whether a simple filter would help it.

**Rule.** At each decision day of the put-spread tests, the spread is "on premium" when that day's implied volatility
(India VIX, times the candidate/Nifty realized ratio for Bank Nifty; VXN for the Nasdaq-100) is above the index's own
realized volatility over the 20 sessions to that day. No threshold is fitted.

**Data.** The same trades as the published tests: Nasdaq-100 (VXN, 2001-2026), Nifty and Bank Nifty, through 2026-11-27
(`scripts/fund_put_vrp_timing_eval.py`).

**Verdict.** GO only if, on each of the three, the mean return of the on-premium trades is at least 2 points per rupee
above the mean of all trades, the pooled 95% interval of that difference (4,000 bootstrap draws over trades) is
entirely above zero, and at least half of the trades stay. Otherwise NO-GO: the sleeve keeps selling every time.

### Result (2026-11-30): NO-GO

| | Trades (kept) | Mean, every trade | Mean, on premium | Difference | Mean, off premium |
|---|---|---|---|---|---|
| Nasdaq-100 | 283 (220) | +10.3% | +12.9% | **+2.6 points** | +1.3% |
| Nifty | 194 (171) | +7.1% | +8.9% | +1.8 points | -6.2% |
| Bank Nifty | 195 (162) | +6.8% | +7.7% | +0.9 points | +2.4% |

Pooled difference 95% interval +0.3 to +3.4 points: the effect is positive in every index, but the rule asked for at
least 2 points on each and only the Nasdaq-100 reached it. The skipped trades also earned little rather than losing
(except Nifty's), so filtering would mostly give up trades: the sum earned is a bit lower, not higher. The sleeve keeps
selling every time. (Nifty's -6.2% on 23 off-premium trades is too few to act on.)

## Sizing put spreads by VIX (pre-registered 2026-11-30, before any result)

**Why.** A paper on put-selling on index options stresses position sizing by volatility. The sleeve sells the same
size every time; a volatility index above normal may mean richer premium, or only more risk.

**Rule.** On each decision day of the published put-spread tests, the size is 1.25 times when the volatility index
(India VIX; VXN for the Nasdaq-100) is above its median over the 252 sessions before that day, and 0.75 times
otherwise. No other setting is tried. The comparison is the return per rupee at risk: the weighted average against
selling the same size every time, so it measures whether money goes where it pays.

**Data.** Nasdaq-100, Nifty and Bank Nifty trades, as in the timing test (`scripts/fund_put_vix_sizing_eval.py`).

**Verdict.** GO only if the weighted return is at least 1 point per rupee higher on each of the three, and the pooled
95% interval of the difference (4,000 bootstrap draws over trades) is entirely above zero. Otherwise NO-GO: the sleeve
keeps its size.

### Result (2026-11-30): NO-GO

| | Trades | Mean, VIX above its median | Mean, below | Weighted minus same size (95%) |
|---|---|---|---|---|
| Nasdaq-100 | 283 | +11.7% | +9.3% | +0.3 points (-0.9 to +1.5) |
| Nifty | 194 | +9.9% | +4.6% | +0.7 points (-0.6 to +2.0) |
| Bank Nifty | 195 | +10.8% | +3.4% | +0.9 points (-0.3 to +2.2) |

Pooled +0.6 points (-0.1 to +1.3): not entirely above zero, and no index reaches the 1 point the rule asked for. The
trades in high-volatility months did better in all three, but a 25% lean either way is too small to turn that into
money, and a bigger lean would be a setting chosen after seeing this. The sleeve keeps its size.

## Leverage on the put spreads (owner, 2026-12-08): stays at 5% each

The owner offered to use leverage on the index options "if we are doing well". The fund's live record is two spreads
(Nifty 8 December, Bank Nifty 29 December); the evidence is the backtests. Two-index backtest (Nifty and Bank Nifty
sold on the same days, 195 decisions, 2010-2026), simple monthly path:

| Risk per spread | Per year | Largest fall | Worst month |
|---|---|---|---|
| 4.1% (the record's own size) | +6.2% | -16.1% | -8.4% |
| 5% (now) | +7.4% | -19.6% | -10.2% |
| 7.5% | +10.7% | -28.9% | -15.3% |
| 10% | +13.5% | -38.0% | -20.4% |
| 15% | +17.7% | -54.6% | -30.6% |

The Indian data start in 2010, so no 2008-type crash is in it. The owner chose "Keep 5% each". Nothing changes.
Superseded on 2026-12-25: the owner chose 10% each (next section).

## Put spreads at 10% (owner, 2026-12-25)

The owner said the fund was making no profit and asked for more risk, to grow faster than holding Nifty. On that day the
fund was worth $9,421, 5.8% under its $10,000 start: positions taken over from the old agent had lost about $570, the four
running strategies together about $28, and 71% of the fund was cash. Shown the table below, the owner chose "10% each".

The published backtest trades replayed as one path (monthly Nifty and Bank Nifty spreads plus the weekly Nifty one at 2%,
March 2010 to December 2026, stakes set from the fund's value at entry). The weekly edge is cut by 3 points a trade,
because the market paid 87% of the modelled credit in the one live check (7 December). Interest on cash is left out.

| Risk per monthly spread | Per year | Largest fall | Per year if the monthly edge is also 3 points lower | Largest fall then |
|---|---|---|---|---|
| 5% (before) | +7.5% | -30% | +3.8% | -35% |
| 7.5% | +10.3% | -38% | +4.7% | -44% |
| **10%** | **+12.8%** | **-46%** | **+5.1%** | **-53%** |
| 15% | +16.0% | -62% | +4.4% | -69% |

Nifty itself, without dividends: +10.0% a year, largest fall -38%. So 10% beats Nifty only if the backtest's edge holds,
and the spreads lose when Nifty falls sharply: they are not a hedge for it. Falls are measured at expiries, so the ones
between them can be deeper, and the data hold no 2008-type crash. The live record is one closed monthly spread and two
closed weekly ones.

- Each new monthly spread risks 10% of the fund (`fund_scorecard.OWNER_SIZE`, `fund_risk.MAX_LOSS_BY_ANALYST`). The
  scorecard still shows the record's own 4.1%, and its 2.5x limit (`MAX_SCALE`) now bounds only sizes from a record or a trial.
- The options cap, which counts current value, rises from 14% to 26% (`orch.OPTION_CLASS_CAP`): two spreads at 10%, the
  weekly one at 2%, and room for gains.
- Unchanged: the weekly spread at 2%, 3% for every other position, 40% for everything held, the 20% cash floor.
- If the record stops being proven, the owner's size ends with it: on trial each spread goes back to 1%.
- A spread held now is not topped up. Bank Nifty's next spread (after 29 December) is the first at 10%, Nifty's follows
  after 25 January 2027.
- As before, a spread worth over 1.1 times its limit is trimmed back to it. A full win on the 25 January Nifty spread
  is worth 12.4% more than its stake, so a winner can be trimmed slightly before it expires; the backtest does not do this.
- The fund has no hedge leg for Indian indices (`fund_cycle` hedges on Kalshi's commodity perpetuals only), so the 15%
  per-underlying hedge rule does not act on these spreads.

## Size follows proof, and losses are cut (owner, 2026-12-31)

**Size.** The owner: "unproven strategies can be at 1%, and proven strategies can be at 10%." This replaces "Put spreads at
10%" (2026-12-25) and the weekly spreads' 2%.

- On trial, a new position may lose at most 1% of the fund (`fund_risk.TRIAL_LOSS`): 1% per put spread, and a cap of 1% on a
  prediction-market bet. A pair stays at 2.5% per leg, 0.75% of the fund on a severe move of both legs.
- Proven, a put spread risks 10% (`fund_scorecard.OWNER_SIZE`).
- Spreads sold before this run on to expiry at their size: the limit on held spreads stays 10%.

**The put spreads are no longer proven.** Their backtests have no real option prices; they price every spread with Black-76 at
India VIX and no futures premium. On the fund's 8 spreads the market paid 56-73% of that credit, 65% on average
(`reports/fund_put_credit_check.json`), under the 80% bar the weekly spreads were given on 2026-12-06. So the scorecard stops
counting the backtests while the average is under 80%, and the spreads' own record decides. With a 5% futures premium and
the prices paid, the monthly backtests average about -1% per rupee at risk and the weekly one about -3%. The table under "Put
spreads at 10%" rests on the same prices and overstated the return. Eight spreads are few; the check is to be redone as more are sold.

**Losses are cut.** The owner: "make sure that if we get a call wrong, we don't end up losing all of our money."

- **The fund's own stop** (`fund_risk.fund_stop`, 15%): when two values in a row are 15% or more under the fund's highest value,
  every spread and futures leg with a price is sold as its venue opens, and nothing new is opened until the owner restarts it
  (a `restarts` entry in `configs/fund_owner_actions.json`). The owner's holds do not apply. The highest value also needs two in a
  row, so one bad price neither raises the bar nor trips the stop.
- **A futures pair** is closed once it has lost 1% of the fund, contract rolls and fees included, and is not opened again for 30
  days. A pair the owner keeps open stays open and is listed instead.
- **Prediction bets** keep their exit at half the entry price.
- **Put spreads get no stop of their own.** Tested first (Nifty and Bank Nifty monthly, Nifty weekly, 2010-2026, daily closes,
  5% futures premium, 2% half-spreads): sell when the spread is worth half its cost or less. The bar, set before the run, was the
  one for graceful exits: losing trades at least 15 points better, average return at most 1 point lower.

| | Average return, held / with the stop | Losing trades, held / with the stop |
|---|---|---|
| Nifty monthly | +3.4% / +1.4% | -73% / -62% |
| Bank Nifty monthly | +3.7% / +2.7% | -72% / -59% |
| Nifty weekly | +1.9% / +0.8% | -73% / -65% |

None passes, also at 79% of the credit. The most a spread can lose is fixed when it is sold, so its size is its protection.

A stop cannot act between checks or while a market is closed, so a sudden fall can still cost more than 15%; what is held at
once may lose at most 40% of the fund, and on trial sizes it is far less.

## Taking profit early on the put spreads (pre-registered 2026-12-08, before any result)

**Why.** The owner wants the most profit from the index options without more leverage. The sleeve holds each spread
to expiry. Option sellers often buy a spread back once most of its credit is earned and sell a fresh one: the last
weeks of a spread earn little and carry most of its crash risk. The fund never tested it.

**Rule.** The published put-spread tests, unchanged in what they sell and how they price it: Nifty (India VIX), Bank
Nifty (India VIX times the Bank Nifty/Nifty 60-session volatility ratio) and the Nasdaq-100 (VXN), one spread at a
time per index, 21 sessions to expiry. Each later session, the held spread is priced to close at that close: Black-76
at that day's volatility over the sessions left, the tests' half-spreads, and the fund's 2% charges per rupee at risk
paid again (closing trades both legs again). When closing would keep at least half of the most the spread can earn
(after those costs), it is closed, and a new spread is sold at the same close by the unchanged rule. Otherwise it is
held to expiry as now, and the next spread is sold at the expiry close. A spread whose credit cannot beat its charges
is always held to expiry, so the rule never closes early at a loss (added with the code, before any run). Only one
level (half) is tried. The baseline
is the same simulation with no early close, which is the published tests' rule.

**Measure.** Money made per year per rupee at risk: the sum of the trades' net returns in each calendar year (each
trade risks the same share of the fund). Both rules run over the same sessions.

**Verdict.** GO only if all three hold:
1. On each of the three indices, the mean yearly sum is at least 1 point higher than holding to expiry.
2. The pooled 95% interval (4,000 bootstrap draws over index-years) of the yearly difference is entirely above zero.
3. On each index, at 5% of the fund at risk per spread, the largest fall of the fund's path (trades in date order) is
   no more than 2 points deeper than holding to expiry.

GO: the monthly Nifty and Bank Nifty spreads close at half their most and the sleeve sells the next one in the same
trading window (the weekly spreads are not part of this test and keep holding to expiry). NO-GO: recorded, nothing
changes. Data: daily closes through 2026-12-04 (`scripts/fund_put_takeprofit_eval.py`).

### Result (2026-12-08): NO-GO

| | Trades (closed early) | Sessions held | Mean per trade | Wins | Per year, held to expiry | Per year, taking profit | Largest fall at 5%, held / taking profit |
|---|---|---|---|---|---|---|---|
| Nifty | 194 / 362 (306) | 21 / 11.2 | +6.7% / +3.7% | 82% / 89% | +76.7 points | +78.4 points | -11.4% / -14.6% |
| Bank Nifty | 195 / 365 (311) | 21 / 11.2 | +6.8% / +1.9% | 84% / 87% | +77.8 points | **+40.3 points** | -11.5% / **-19.0%** |
| Nasdaq-100 | 283 / 532 (459) | 21 / 11.2 | +10.3% / +5.9% | 85% / 90% | +121.5 points | +130.7 points | -12.1% / **-19.2%** |

(Per year: the sum of the trades' net returns per rupee at risk in each calendar year, averaged over the years.)
Pooled yearly difference, 95% interval: -32.2 to +18.6 points. All three conditions fail: Nifty gains only +1.7 points
a year and Bank Nifty loses 37.5, the interval spans zero, and every index's largest fall is 3 to 7.5 points deeper.

Closing at half the most doubles the trades and raises the win rate, but each trade earns about half as much, the
second set of charges eats much of the gain, and a crash still hits whichever spread is open: a fresh spread sold
after an early close carries its full risk again. The held-to-expiry results match the published tests (194, 195 and
283 trades; +6.7%, +6.8% and +10.3% per trade), so the simulation is the same rule. The sleeve keeps holding each
spread to expiry.

## Earn your keep (owner, 2026-11-30)

**Why.** The owner: "I just want to earn money from prediction markets. I don't care if we have an edge or not, as long as
the trades we make are genuinely making us money." A bet has no guarantee of paying, but the fund can let results decide
who may keep betting and stop what keeps losing.

**Rule.** The blend analyst (the only one opening prediction-market bets) may lose at most 0.5% of the fund, closed and
open profit together. At that loss it opens nothing new; it starts again when the loss is back under 0.2%. Held bets go on
under their own rules (graceful exits). On 2026-11-30 its bets had lost $33 (0.35% of the fund), so it is not paused; Bill
Belichick (a YES at 8 cents) alone was -$54.

**No longshots.** A side under 5 cents is never bought (`PRICE_BAND`): on 3,000 settled Polymarket markets
(`docs/research/training-gates-2026-11-30`), YES bought at 2-5 cents plus a cent of cost lost 58% of the money (95%
-82% to -29%). The earlier floor was 3 cents. What this cannot do is make a losing bet pay: without an edge the
average result is a small loss after costs, and the rule only limits how much of it is paid for.

## Learning every week (owner, 2026-11-30)

**Why.** The owner: "I just want Foresea to get smarter with time." The scorecard, paper reading and reviews learn already,
but the fund's blended odds (`configs/fund_blend.json`) were fitted once, on 2026-11-07, and losses fed no rule.

**Every Monday** (`.github/workflows/weekly-learning.yml`, `scripts/fund_learn.py`), on a copy of the track-record store:

1. Hold out the newest half (at least 60) of the markets that settled **after the blend in use was fitted**, and refit on
   every other settled market. With fewer than 60 such markets nothing is judged and nothing changes. (Until 2026-11-30 the
   newest 20% of all markets was held out; the first dry run showed that about 128 of those 142 had been in the fit in use.)
2. On those held-out markets compare the new fit with the one in use by market-level Brier (each market once, however often it
   was snapshotted). **Keep it only if it is at least 0.0005 better and better in at least 90% of 2,000 bootstrap draws.**
   Then refit on everything settled and save it to `configs/fund_blend.json`; otherwise the file is untouched.
3. Write `reports/learning/<date>.json` and `latest.md`: whether the blend changed, where the model is worse than the price
   by topic on markets settled in 60 days, and the week's losses of more than $5 with who made them.

**What it may not do.** It changes only the blend's numbers, and only through that test. A lesson in the report becomes a
pre-registered test before it becomes a rule. A dry run (workflow_dispatch, `dry_run: true`) reports without saving.

## Questions that settle soon (owner, 2026-11-30)

**Why.** Learning needs answers, and almost none arrived: 14 markets settled between the blend's fit (2026-11-07) and
2026-11-30. Three causes, all in the nightly pass (`track_record_live.discover_forecast_targets`):

- All 48 places went to questions already tracked, and new ones were added after them and cut off.
- About 13 of the 48 were the same Kalshi market under two or three stored names. Each market now takes one place.
- The 7-14 day search took the venues' busiest lists and filtered by date afterwards: 1 question from Polymarket and 0 from
  Kalshi out of 100 asked. The finder now sends the dates to the venue.

**What.** Each night up to 40 new questions closing in 1.5 to 14 days (`learning_questions.py`), half from each venue, are
forecast **once**, after the board's. They are priced 5-95 cents with a spread of at most 6 cents and some trading; one per
event; at most 10% sports and 15% crypto; bets inside one game (exact score, totals) and machine-made grids are left out.

**They are for learning only.** Their snapshot keys end in `_learn`, so they are not on the Edge board, give the fund no signal,
are not in the public record or the forecast ledger, and are not re-forecast or price-tracked. They are looked up once
their close has passed. The weekly learning step reads them with every other settled market. At 40 a night the 60 unseen markets
it needs should be there in about two weeks. Whether the fund should trade such questions is a separate test.

## Closed markets and settlements (2026-12-01)

The owner asked why the fund was losing money: the page said -9.2%. Two faults made it look worse than it was.

- **A closed market was valued at zero.** Kalshi's Spider-Man trailer market closed at 04:59 UTC with no result yet. A closed
  market's book is empty (bid 0, ask 1), and the fund read that as a price: its 307 NO contracts fell from $301 to $0 while Yes had
  last traded at 2 cents. Now a market that has stopped trading is valued at its last trade, is marked "closed, waiting for its
  result", and none of its orders is placed. An open market with nobody bidding is still worth what it would sell for.
- **Polymarket bets were never booked when they settled** (`settle_events` read Kalshi only, and a plain Polymarket lookup leaves
  closed markets out). Three had resolved: two won (+$56, +$24) and one lost (-$30). They were held at cost. They are booked
  now from the venue's own resolution, a tie at half.
- **A price from another market is refused:** when a venue answers with a sibling market of the same event, the position has no
  price (held at cost and flagged on the board).
- **The record is corrected once** (`configs/fund_corrections.json`, kind "mark"): the values recorded while the mark was
  wrong are moved by $301; no trade or cash changes.

With both put right the fund stood at about $9,429 (-5.7%). The bets inherited on 8 November account for -$634 of that; everything
the fund chose itself is +$63.

## Owner closes (2026-12-01)

The owner asked to close the four bets still inherited from the old agent (THC drinks YES, Hormuz NO, Delcy NO, Mojtaba NO): no model
of the fund's chose them, and all $1,051 of them could be lost. An entry in `closes` (`configs/fund_owner_actions.json`)
sells a held prediction-market side in full on the next cycle, whatever the trading window, at the average of the bids it
sells into (not the best bid alone); a thin book sells the rest later. Only a position opened before the request is
sold, and the market is not bought again for 30 days. The inherited Spider-Man bet cannot be sold (closed, waiting for its result).

## Bug audit (owner, 2026-12-01)

"Pls look into any bugs." The books reconcile to the cent (cash, collateral and profit against every trade). What was wrong:

- **The opposite pair.** At 04:01 UTC the fund sold copper and bought aluminium while holding the owner's long copper / short aluminium
  pair: only the same side was checked, and the owner's hold only stops exits. A pair held the other way round is now refused
  (`orch.blocked_pairs`), and the two legs opened by mistake are closed (about -$0.60).
- **Old prices.** Prediction markets were bought at the Edge board's prices, which are those of the moment of the forecast, up to a day old. The
  same old price made the edge look real: Belichick YES was booked at 8 cents with the ask at 29, Bitcoin $45,000 YES at 15 with the market at 21,
  Puma Shen YES at 41 with 45, Andersson NO at 73 with 78; the Iran blockade NO at 81 with 70. Every cycle now reads live quotes first
  (`live_board`): the blend, the edge and the fill all use the price now, a market without a live two-sided price is left out, and so is a book wider than 10 cents.
  Past fills are left as booked. The public Edge board no longer shows the forecast's book once the price has left it.
- **A leg alone.** Copper is in four pairs; a leg already held was skipped and its partner opened by itself. Now both legs open or neither.
- **Fees.** Only Kalshi buys paid a fee. Both venues now charge both ways, Polymarket at the market's own rate.
- **Ties.** A Polymarket market resolved 50-50 was scored as Yes on the track record; it is not scored now.
- **Fills at depth** (owner, 2026-12-01: "Yes, do it"): paper orders filled in full at the best price, however little was there. Every prediction-market
  buy, exit and trim now walks the venue's order book (`fill_at_depth`): it pays the average of the levels it reaches, takes only what is there at
  a price that still meets the entry or exit bar (`buy_limit`, `sell_limit`), and is not placed with no book or under $5 to buy. A partly sold
  exit sells the rest later. Trims and graceful exits have no price limit. Futures and option spreads still fill at the last trade (no book without a broker token).
- **Known, not changed:** about 20 tracked Kalshi questions no longer exist on the venue
  and are looked up every five minutes.

## No trivia (owner, 2026-12-01)

"Avoid trades on trivia questions." The fund opens no new bet on sports, entertainment or a novelty: a trailer, a wedding,
a coach's job, a league, an award, what someone will say or post, an AI milestone or prize (`fund_orchestrator.is_trivia`: the
topic tag, the question's wording, the market's id and rules). Politics, wars, central banks, the economy, laws, energy and crypto stay. It is
a filter on words, so it can miss one or hold back a real question; a skipped market shows its reason on the board. Held bets keep their own exits,
and forecasts for the Edge board and for learning are not affected. The Millennium Prize, Belichick and Spider-Man bets would all have been refused.

## Graceful exits from losing positions (pre-registered 2026-11-29, before any price was read)

**Why.** The owner asked that "there will be cases in the future where the positions we take might go
against them, we should also be able to gracefully exit from them" and to use the fund's risk methods.
Today a losing prediction-market position is only flagged: nothing sells it until a fresh forecast values
it below its bid, or it settles at zero (a NO bought at 94 cents lost all of its 5.9% of the fund
on 2026-11-24). The 3% limit (held positions too, since 2026-11-25) caps the size, not the way out.

**Question.** Would selling a losing position in stages, instead of holding it to settlement, cut the worst
losses enough to be worth the spread and the chance the market comes back?

**Data.** Settled Polymarket Yes/No markets from its public API: closed 2026-06-01 to 2026-11-25, volume at
least $50,000, life at least 21 days; a random 600 (seed 20261129). Daily price history of the YES token.
No model input: this tests the exit, not the choice of market.

**Simulation.** Entry 14 days before close, both sides of every market with a YES price in 5-95 cents
(side cost = price plus half a cent). One check a day, as the fund trades prediction markets once a day.
Sell at the side's price less one cent. Rules against holding to settlement (R0):

- R1: sell everything when the side is at or below half its entry price.
- R2: sell half at or below 65% of entry, the rest at or below 40%.
- each with a confirmation of one day (a) or two days in a row (b) below the level.

**Measured** on dollars staked: mean return, the average of the worst 5% of outcomes (CVaR), and the share of
total losses over 60% of the stake; for all, favorites (side at least 80 cents), and longshots (under 30).
Bootstrap over events (10,000 draws, seed 20261129).

**Decision, fixed now.** Adopt the rule with the best worst-5% improvement among those where, on all entries,
(1) the worst-5% average improves by at least 15 points of the stake and (2) the mean return falls by at
most 1.0 point. If several qualify, prefer R2 (staged). If none does, positions keep being held, with an
alert only. The rule then applies to held prediction-market positions only, in the venue's trading hours,
never to a position the owner holds (`holds`), and not to option spreads or pairs, which have their own exits.

### Result 1 (2026-11-29): NO-GO, daily checks

600 markets, 660 entries in 273 events. No rule improved the worst-5% average at all (it is -100% with
or without an exit), so none qualifies. Mean change against holding: R1a +1.3 points (95% -3.2 to +4.7),
R1b -0.5, R2a -2.8, R2b -1.8. A losing market usually jumps past the level between two daily checks, so a
daily exit fires too late. The worst-5% measure was also a poor one here: half of all entries lose
everything, so the worst 5% are all -100%. **As fixed beforehand: nothing is adopted from this test.**

### Amendment: hourly checks (pre-registered 2026-11-29, before any hourly price was read)

A second, separate test on a different random 600 of the same market list (seed 20261130, markets not in
the first sample), hourly price history. Same entries. One rule, R1h: sell everything when the side is at or
below half its entry price for two checks in a row, at the side's price less one cent.
**Measured:** the average loss on bets that lose if held (-100%), and the mean return.
**Decision, fixed now:** GO only if, on all entries, the average loss on those bets falls by at least
15 points and the mean return falls by at most 1.0 point (point estimates), and the 95% interval of the
mean change includes no loss over 4 points. Otherwise there is no price-based exit for prediction markets
and the way to limit a loss is size (3% of the fund per position) and, later, a cap on linked bets.

### Result 2 (2026-11-29): GO, hourly checks

600 other markets (none from the first sample), 658 entries, hourly prices. Selling everything once the
side is at or below half its entry for two checks in a row, at the side's price less one cent:

| All entries | Hold to the end | With the exit |
|---|---|---|
| Mean return per dollar | -7.3% | -6.0% (change +1.3 points, 95% -2.0 to +4.2) |
| Average loss on bets that lose if held | -100% | -84.1% |

Losers sold early: 56%; winners sold early: 7%. The pre-set mark (loss on losers down at least 15 points,
mean down at most 1 point, no loss over 4 points in the interval) is met. For favorites (80 cents or
more) the losers' average goes to -78.4% and the mean changes -0.7 points (-3.1 to +1.4), so on the bets like
the ones the fund inherited the rule trades a little return for a smaller disaster.

**The fund checks every two hours, not hourly.** On the same prices afterwards (not pre-registered): two-hour
checks with the same two-in-a-row confirmation give -85.7% on losers (14.3 points, just under the mark) and +1.3
points on the mean; four-hour checks -87.1%. So the live rule is a slightly weaker version of the one that
passed; it is adopted because the owner asked for a way out, the mean is not worse, and it costs little when
it is wrong.

**Live rule** (`fund_orchestrator.graceful_exits`, `FUND_GRACEFUL_EXITS=1`): on every cycle, whatever the trading
window, a held Kalshi or Polymarket side at or below half its entry price on two checks at least 60 minutes
apart is sold in full at its price; sides worth 2 cents or less, options, pairs and any market the owner holds
(an entry with `instrument_id` in the `holds` list) are left alone; a side that recovers starts again; the market is not
bought again for 30 days (`exited` on the board). The books check covers the sale. `exit_watch` on the board
lists sides waiting for their second check. It cannot act on a jump that settles between checks (the
Millennium bet's first drop), so size stays the main protection.

## Futures contracts and rolls (2026-11-28)

The fund's list of contracts (`static/fund_universe.json`) was built on 2026-11-09 with each
commodity's nearest contract and kept for 30 days. By late November the crude and natural gas
contracts in it had expired (19 and 24 November), and the zinc and lead minis, due on 30 November,
traded so thinly that no bar printed in the first half hour of 26 and 27 November, so zinc / lead
waited at the open ("no MCX price from this session yet"). Every MCX contract in the list, the
held copper / aluminium pair's included, expired on 30 November, and the fund had no way to roll.

- **Next contract:** a future with fewer than `fund_universe.ROLL_DAYS` (7) days left gives way to
  the next one when the list is built.
- **Rebuilt in time:** the list is rebuilt every 30 days and whenever one of its futures is inside
  those 7 days. It remembers the expiry of every contract it listed in the last 120 days.
- **Rolls:** at a trading cycle, a held future whose contract is no longer the list's is sold at
  its own contract's price from this session (its last close once it has expired) and bought on the
  new contract for the same rupee value, same side, pair, attribution and opening date. A pair's
  legs roll together or wait together. Until then a held future is priced on its own contract.

## Trading hours (owner, 2026-11-16)

The owner asked that the fund make proper use of each market's trading hours. A
review of the first week found that it traded closed markets at stale prices:

- **11 Nov, 01:31 IST:** the Nifty put spread opened with NSE closed, on last
  trades from 9 Nov (10 Nov was an NSE holiday). No real order could have filled
  until 09:15.
- **16 Nov, 13:31 IST:** MCX copper was bought at Friday's close (1,308.4) while
  it traded near 1,288. MCX legs were priced from the last daily candle, never a
  live price.

Every scheduled cycle did run: on each day from 9 to 16 Nov, both the 01:30 and
13:30 IST runs completed the fund step. The problem was what they traded, not
whether they ran.

**The rule (`fund_hours`, from 2026-11-16).** A venue is traded only while it is
open, and only on a price from the session under way:

| Venue | Open |
| --- | --- |
| Kalshi and Polymarket events | Always |
| Kalshi perps and futures | Kalshi's own schedule (`is_open`) |
| NSE and BSE derivatives | 09:15-15:30 IST, weekdays |
| MCX | 09:00-23:30 IST, weekdays; to 23:55 while the US is on standard time |

- **Holidays and special sessions** come from Upstox's open holiday route, which
  names the exchanges each day closes and gives the hours of any that stay
  open. For example, on 10 Nov NSE was closed and MCX traded 17:00-23:55.
- **Prices.** MCX and index contracts are priced at their latest 30-minute bar
  of the day, not the last daily close. A price older than today's session open
  does not count, so a feed that falls back to yesterday's close blocks the
  trade even if the holiday list is unreachable. An option spread is as old as
  its stalest leg.
- **Both legs of a pair go or stay together.** Exits and hedges wait for their
  venue too. Settlement is not affected.
- **Each blocked trade is listed** under "Passed on this cycle", with the venue's
  hours.

**What each run now does (owner, 2026-11-23: "place it at the start of the
trading window and one check at the end of the trading window").** The day has
three slots, each one trading cycle:

| Slot | IST | Usual run | What it does |
| --- | --- | --- | --- |
| Night | 01:00-02:59 | 01:30 | After the nightly forecast and the rationale check: prediction markets and any open Kalshi perps |
| Open | 09:00-10:59 | 09:30 | Everything, NSE options and MCX pairs at the first prices of the session |
| End-of-day check | 14:00-15:59 | 14:27-15:30 | Exits, owner trims and hedges only; new positions wait for the next open |

Until 2026-11-23 the exchange trades waited for 13:30 IST, four hours into the
session. The slots are at least four hours apart, so a three-hour gap between
trading cycles keeps each to one run (it was ten hours with two runs a day).
Pair signals still come from the last daily close, so a signal from one close
now fills at the next session's live price, not at that close.

## Long-run context on pairs (owner, 2026-11-17)

The owner asked for context, including the story behind each move, on the extremes seen in each
pair's relative value. `pair_history` adds a long view to the tracker for the six pairs with a
long price history:
- copper/aluminium, zinc/lead, copper/zinc and nickel/copper, from IMF monthly prices since 1992;
- Brent/WTI and WTI/natural gas, from FRED daily prices since 1997, averaged by month.

The gold, silver and platinum pairs have no free long history yet.

- **Position.** Each pair's ratio is placed against its last 10 years: a z-score and a
  percentile. Today's value is the last month carried forward by the pair's own daily move.
- **Analogues.** Over 1992-2026, months at least 1.5 standard deviations from the 10-year
  average moved back toward it within 3-12 months 60% of the time across the six pairs, against
  52-56% for all months. This held both before and after 2015. Over one month (the length of a
  pair trade) the edge is small: 54% against 52%.
- **Short-term trades with the long view.** On the oil pairs (1997-2026), short-term signals
  that also pointed back toward the 5-year average averaged:
  - Brent/WTI: +1.9% per trade, against +1.0% for the rest;
  - WTI/gas: +10.2%, against +1.0%.

  The few signals that pointed away from it lost.
- **Stories.** `data/pair_episodes.json` holds the cause and outcome of every long-run extreme
  (2 or more standard deviations), in Foresea's words from public sources. Each cause is tagged
  temporary (an outage, a storm, a squeeze, a crisis, a bottleneck) or lasting (a change in how a
  commodity is produced or used). Of the episodes that have played out, temporary causes were
  back to normal within two years in 18 of 21; lasting ones (copper/aluminium 2004-07, the shale
  gas era) in 0 of 2. The stories were written afterwards, so this is context, not a tested
  rule. A new extreme with no story shows as one, so it can be added.
- **Use.** Every fund pair trade carries a "long-run context" fact. It gives the percentile,
  whether the trade bets toward or away from the 10-year average, today's cause and how past
  causes of that kind ended.
- **The toward/away label sizes trades (2026-11-18).** `scripts/pair_tide_backtest.py` replays
  the live rule on FRED oil and gas and tags each trade with its 10-year position on the entry
  day (no look-ahead):
  - 2007-2026, 225 trades: away trades lost 1.3% a trade and won 54% (n=52); toward trades
    made 3.3% and won 80% (n=173). Gap 4.5 points a trade, 95% range 2.0 to 7.3.
  - Toward beat away in all 8 slices: two pairs, two halves, cut-offs 0 and 0.5.
  - The cut-off picked on 2007-2016 alone was 0 (label every trade), so `TIDE_Z` is 0. The 0.5
    first proposed showed no gain on 2017-2026 and was dropped.
  - On unseen 2017-2026, most away trades were still small winners; one (WTI/gas, March 2020,
    -41%) made the drawdown. So away trades are half size (`TIDE_AWAY_SIZE`), not skipped:
    worst drawdown 43% to 23%, Sharpe 1.09 to 1.12, total return 2% lower.
  - IMF monthly metals (a rougher proxy) agree in direction at cut-off 0 (away won 26%, toward
    38%) but the gap there is within chance.
  - Each trade's fund facts carry the label's record: the tested one, and the live MCX record,
    since the tracker stores the label on every new signal and scores it as signals close.
  - First case: copper/zinc on 2026-11-18 was cheap at z -3.0 over 60 sessions but at the 71st
    percentile of 10 years, falling from a 4.05 record in January, so the trade bets away. The
    fund already skipped it (expected return 0.0%).
- **On 2026-11-17:**
  - zinc/lead sat at the 99th percentile with a temporary cause (a zinc ore shortage);
  - copper/aluminium sat at the 98th, with mixed causes, and the open long-copper trade bets
    away from the average; copper/aluminium extremes have tended to keep going;
  - nickel/copper sat at the 1st, with a lasting cause (Indonesian supply).

## Knowledge base view on pairs (owner, 2026-11-17)

The owner asked for Foresea's knowledge base to reach the fund. Each commodity pair now carries
the newest report's view of where the pair's price ratio is heading:

- **What it reads:** the newest source in the base that forecasts both legs' prices for this year
  and next (baseline only: adverse, downside and futures scenarios are left out). Today that is the
  World Bank's October 2026 Commodity Markets Outlook.
- **What it says:** the forecast ratio for each year, the change, and which leg it favours. A
  change under 1% is no tilt. Ratios are compared within one source, so the view is a direction,
  not a level for the MCX ratio.
- **What it does:** each pair trade's evidence gains a "knowledge base view" line saying whether the
  view agrees with the trade; `fund_live.json` lists every pair's view under `knowledge`.
- **What it does not do:** change sizes. The view is new and unscored; like the rationale checker
  it is shown first and judged on resolved pair trades before it may move money.

## Geopolitical signals from aseri (owner, 2026-11-22)

Owner: add aseri's Hormuz and risk-index feeds as fund evidence. aseri
(https://exdsgift.github.io/aseri/) publishes daily, as static JSON with no key: ships through
Hormuz, Bab el-Mandeb, Suez and the Taiwan Strait (IMF PortWatch), the Caldara-Iacoviello
geopolitical risk index and Ukraine's air-raid alert hours. Each comes with a Timestral-209M
forecast range that is scored in public.

- `aseri_feed.py` is the "aseri" evidence channel. It is on for the forecast job, /predict and
  the signed-in agent. A question that names Iran, Hormuz, the Houthis, the Red Sea, Taiwan,
  Ukraine/Russia or war risk gets one item. The item gives the latest value, the 7-day average
  against normal, the last 30 days' range, aseri's 8-in-10 range at its horizons, and aseri's
  track record (live count, backtest coverage). Hint words are the relevance check, so the
  item skips the lexical floor.
- Credit: every item carries aseri's and each source's attribution. aseri's forecasts are
  CC BY-NC 4.0 and PortWatch needs the IMF's permission for commercial use. Foresea is
  non-commercial (owner, 2026-11-22: "just for our paper fund"), so both are fine. Revisit
  if Foresea ever charges or runs ads.
- Left out: aseri's Brent forecast (on its own backtest it is no better than the last price,
  and its 80% range held 71% of the time) and "World War III" page views.
- aseri's ranges have no live record yet: zero to two scored forecasts per series as of
  2026-11-22, against 30 needed. Its backtests were mostly as good as a 4-week average. The
  value is the measured data (Hormuz at about 2 ships a day against a normal of 22); treat
  the ranges as context.

## Relative value on pairs (owner, 2026-11-22)

Owner: "I just want the concept of relative value metrics to be applied to the commodity pairs we
are monitoring." Since this change the fund's pair trades are relative-value trades; the 60-session
score stays on the board as a monitor.

**The metric.** Each pair's price ratio against its own last 10 years of monthly prices: a z-score,
a percentile, and which leg is dear (commodity_pairs.relative_value, from pair_history's long view).
Gold, silver and platinum now have that history too, from the World Bank's monthly prices (the
Pink Sheet, CC BY 4.0, credited on the board); the base metals keep IMF prices and the oil and gas
legs FRED's.

**The rule (commodity_pairs.RV_*).** From 1.5 standard deviations out, sell the dear leg and buy the
cheap one, equal money, betting the ratio moves back toward its 10-year normal. Close back within
0.5, or after 24 months (504 sessions). A pair whose current story says the cause is lasting is
held back: no lasting extreme in the stories has come back to normal, and a backtest cannot judge
stories written afterwards. MCX crude / natural gas reads the WTI / Henry Hub ratio.

**The test (scripts/pair_rv_backtest.py).** World Bank monthly prices, 1975-2026, nine pairs. The
settings were picked on 1985-2004 alone (entry 1.5, 2 or 2.5; with or without waiting for the ratio
to turn; 6, 12 or 24 months), then scored on 2005-2026:

| | trades | won | average a trade |
|---|---|---|---|
| 1985-2004 (picked on) | 57 | 83% | +7.8% |
| 2005-2026 (unseen) | 72 | 64% | +5.8% (95% range +2.5% to +9.2%) |
| Tracker's own IMF/FRED prices, 1992-2026 | 54 | 67% | +6.0% |

Returns are per dollar on both legs after 0.1% a side; trades last about 14 months. Every one of the
18 settings made money on the unseen years. Waiting for the ratio to turn did not help on the early
years, so there is no timing filter. By pair, oil/gas, nickel/copper, Brent/WTI and copper/gold did
best; gold/platinum (no gain) and copper/aluminium (+1%, won 47%) were weakest. Each pair's expected
return blends the unseen average (as 20 trades) with its own backtest and live trades.

**Changes to the book.** Held pair trades now close back near the normal, after the limit, or when
they bet against relative value. The copper / aluminium trade opened 2026-11-16 under the 60-session
rule held copper, the dear leg, so it closes at the next MCX session. On 2026-11-20 prices the rule
trades zinc / lead (zinc dearer than in 98% of the last 10 years: sell zinc, buy lead) and holds
back nickel / copper (Indonesia's nickel surplus looks lasting).

**Caveats.** Monthly averages are rougher than daily prices; the ranges and averages lean on oil
and gas, whose ratio swings most; a story's "lasting" label is a judgement, recorded with sources.

**WTI / gas from 0.85 (owner, 2026-11-25).** The owner asked to start trading the WTI / natural gas
pair. Its ratio stood +0.87 from its 10-year normal (WTI dear), inside the 1.5 line. On its own
unseen years (Pink Sheet, 2005-2026) the pair held up from every nearer line tried: from 1.5, 13
trades, won 85%, +20.5% a trade; from 1.0, 15, 87%, +14.3%; from 0.85, 17, 88%, +12.0% (95% CI
+2.8% to +21.3%); worst trade -39% (2009). Across all nine pairs a nearer line halves the edge
(+2.6% a trade from 1.0 against +5.8% from 1.5), so only WTI / gas moves:
`commodity_pairs.RV_ENTRY_Z_BY_PAIR = {"wti-natgas": 0.85}`. The line was chosen after seeing these
results, so its live record is the real test.

**Owner holds (2026-11-23).** The owner can keep a held pair open against the rules: a `holds` entry
in `configs/fund_owner_actions.json` stops every pair exit for that pair (the skipped exit is listed
as passed, with its reason). The first is copper / aluminium: the owner chose to keep the long-copper,
short-aluminium trade from 2026-11-16 open, expecting the ratio to swing back. Remove the entry to
hand the pair back to the rules.

## Build order

1. **Ledger and orchestrator.** The current $10,000 on-device account becomes
   the fund. Analysts: the Mac model's forecasts (prediction markets), the index
   model and the pairs model. Instruments: the top 10 indices and top 10
   commodity pairs by volume, plus their Kalshi hedge legs. Grounded notes,
   attribution, and the Fund view on the Agentic tab. Twice a day, after the
   agent cycle.
2. FinBERT news sentiment: tested 2026-11-09, NO-GO (see Result above).
2a. Index options from the index model's ranges (see Options above), live
   2026-11-10. Commodity options follow a commodity range model.
3. Weather models for weather markets: tested 2026-11-10, SHADOW (see Weather
   evaluation above). Buying ranges the airport readings had already decided:
   NO-GO, because the market prices them at a full dollar (see Decided-ranges
   evaluation). Next: Polymarket's daily temperature markets (about 80 cities,
   settled on airport METAR readings), as a dated amendment.
4. A classifier trained on Foresea's graded forecasts: which gaps pay.
5. Skill-based weights: the scorecard and allocator, live 2026-11-16 (see
   Scorecard and allocator above).
