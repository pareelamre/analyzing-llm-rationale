# Do prediction-market prices lean the wrong way anywhere? (pre-registered 2026-11-30, before any price was read)

Owner, 2026-11-30: "we are collecting data only for our own trading ... Please collect all the data available" and "I just want to
earn money from prediction markets". Gate 1 (docs/research/training-gates-2026-11-30) looked at 3,000 Polymarket markets
and found prices fair on average; it could not see small leans by topic. This asks the same of every settled question.

**Data.** Every settled, traded question on Polymarket and Kalshi (titles, dates, outcomes, volume) from the venues' documented
public data feeds, kept privately and never published or shared; only totals appear here. Untraded questions and
Kalshi's multi-leg parlays are left out. At the time of writing the list is being collected and no price history has been read.

**Which questions.** Yes/No; settled yes or no; at least $1,000 (Polymarket) or 1,000 contracts (Kalshi) traded in all; open at
least 3 days; not a bet inside one game or a machine-made grid (the pattern in `learning_questions.GRID`). At most 3 per event,
chosen at random (seed 20261130). If more than 150,000 per venue remain, a random 150,000.

**When the price is read.** 1, 7 and 28 days after the question opened, if it was still open then: the last daily close at or
before that time, between 2 and 98 cents, with trading that day. The age is known when one would buy; days
before the close are not, since many questions close early *because* of the answer.

**What is bought.** Yes at price + 1 cent or No at (1 - price) + 1 cent, held to settlement, with Kalshi's fee of
0.07 x p x (1 - p) per contract. The return is per dollar paid.

**Cells.** Venue (2) x topic (Sports, Crypto, Politics and elections, Economics and finance, Weather, Entertainment and
mentions, Other) x age (3) x price (2-5, 5-10, 10-20, 20-35, 35-50, 50-65, 65-80, 80-90, 90-95, 95-98 cents) x side (2).

**Fit and test.** Fit: questions settled before 2026-06-01. Test: settled from 2026-06-01 on. Cells need at least 300 events in
the fit period. On the fit period a cell is chosen when its mean net return, clustered by event, is above zero at a 5%
false-discovery rate (Benjamini-Hochberg, one-sided) and at least +2%. Nothing is tuned after the test prices are read.

**Pass.** All chosen cells together, each dollar equal, earn a mean net return above zero on the test period with a 95% bootstrap
interval (4,000 draws, by event) entirely above zero, on at least 200 test events. The best single cell is reported, never
picked. With no chosen cell the answer is no lead.

**If it passes,** the rule goes to a second test on the fund's own rules (size limits, one per event, at most 30 positions) before
any paper trade. **If not,** no rule is made from price alone, and the archive stays as a lookup for later tests.

## Corrections before any price was read (2026-11-30)

The list is complete: 2,905,588 Polymarket and 5,343,051 Kalshi questions, settled and traded. No price history has been read.
Reading the rules above against it found four faults. What replaces them:

1. **"Open at least 3 days" and "$1,000 traded in all" are known only afterwards.** The second leans: a longshot that comes in
   draws more trading, so a volume floor flatters cheap bets. Both are dropped. A question counts at an age if it was still
   open then and, on Kalshi, at least 50 contracts traded in that day's candle and 100 by then. Polymarket's
   history has no volume, so nothing is asked there.
2. **Costs.** Kalshi's candles carry the bid and ask: Yes is bought at the closing ask, No at one minus the closing bid, plus the
   fee; a candle without both sides of the book, or wider than 10 cents, is skipped. Polymarket has no book history: price + 2
   cents (not 1), because thin markets cannot be told apart.
3. **Events are not independent on one day** (a grid of bitcoin strikes, an election night). Every interval and test clusters by
   venue, topic and settlement day, not by event. A cell needs 300 events and 60 settlement days in the fit period; the pass needs 200 events and 60
   days in the test period.
4. **Size.** At most 3 questions per event, then at most 15,000 per venue and topic, both at random (seed 20261130, without
   looking at outcomes), so that sports does not drown the rest.

Topics: Kalshi's own category (Elections and Politics together; Economics, Financials, Commodities and Companies together;
Entertainment and Mentions together). Polymarket: its sports flag, a weather pattern, then `market_data._market_category`.
"Opened" is the later of the created and start times on Polymarket, the open time on Kalshi.
5. **Survival.** "The last close before the age" would drop questions that closed between that close and the age. The price is
   instead the **first daily close at or after** 1, 7 or 28 days, within the next day, if the question was still open at it.

`score.py` is committed with this, before the download ends; nobody has looked at a price (only how many points came back).
