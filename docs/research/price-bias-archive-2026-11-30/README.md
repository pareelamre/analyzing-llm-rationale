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

## Result of the test as written (scored once, 2026-12-01 04:23 CET)

79,730 Polymarket and 95,527 Kalshi questions gave 169,336 and 35,292 bets. 76 cells were big enough to judge; their mean fit return was
-12.9%. Nine were chosen, **all of them "buy No" on Polymarket** (Sports, Other, Entertainment; 20 to 65 cents; 1 or 7 days after
listing). None on Kalshi, where the real bid and ask were used. On the test period the nine earned +19.9% per dollar, 95% [+17.8%,
+22.3%], 12,114 bets, 8,031 events. By the rule written down this is a **PASS**.

It is not believed yet. A lean of 20 cents in the dollar for months is far more likely to be a price nobody could trade at: the
history does not say whether a price was a trade or the middle of a book with nothing in it, and the 2 cents added for cost was a
guess. Two signs, looked at after the result: a third of these prices are within 1.5 cents of exactly 50, and the return falls with how much a question
ended up trading (+29% under $50 in all; +2% at $25,000 to $100,000; below zero above that). The second is known only afterwards,
so it proves nothing by itself. Hence one more check, written before any trade or order book was read.

## The check: could anyone have bought No there? (written before any trade or order book was read)

**A. Trades.** A random 3,000 (seed 20261201) of the questions behind the chosen test bets, one bet each (its earliest age). All trades
in the 24 hours after the price was read and before the question closed, from Polymarket's documented trades feed (taker side).
A taker buying No at c, or selling Yes at 1 - c, shows No could be had at c. The bet is the **first** such trade, at c plus the
venue's fee of 0.05 x c x (1 - c). No such trade, no bet. This flatters the lean (the trader it copies may know something),
so it can kill it but not prove it.

**B. Live books.** Every open question that is in a chosen cell now (by age and displayed price, topic as in `sample.py`): the real
cost of buying $50 of No from the book, fee included, against what the test assumed. A question with less than $50 on offer is
counted as not tradable.

**Verdict.** The lean is real enough to go on only if A's mean return is above zero with the 95% bootstrap interval (4,000 draws, by topic and
settlement day) entirely above zero, on at least 200 events and 60 settlement days, **and** in B the median real cost is at most 5
cents above the assumed one. Otherwise the PASS is a fault in the test and the answer is **no lead**. If both hold, the next step is
not a trade but a forward record: real asks written down each night, scored as they settle.

## Result of the check (2026-12-01, `check.py` run once): NO LEAD

**A fails.** In 3,000 questions, 2,453 (82%) had nobody buying No in the 24 hours after the price; 77% had no trade of any kind. In
the other 547 the return was +19.0% per dollar, 95% [-11.3%, +64.8%], so the interval does not clear zero (526 events, 170 days).
The average comes from three bets at a few cents that paid 23, 47 and 94 times; looked at after the
result, without the top five it is -12.4%. No cost 72.9 cents on average and won 68.4% of the time, a loss of 4.5 cents a share, against the 61.5 cents the
test assumed. No was worth about what real traders paid for it.

**B fails.** 138 open questions were in a chosen cell. The median gap between bid and ask was 78 cents. 126 had $50 of No on offer, at a median of 37
cents above the assumed cost; 13.5% were within 5 cents.

**What this means.** The PASS was a fault in the test: Polymarket's price history shows a number near 50 for questions nobody trades,
and a 2-cent cost cannot stand in for a book with a 78-cent gap. Kalshi, with real bids and asks and a volume floor, gave 0 chosen
cells. There is no lean in prices alone that could have been traded, so no rule is made and nothing goes to the fund, which already buys at the real
asking price. The archive stays as a private lookup.

**For later tests.** A Polymarket price without a book or a trade next to it is not a price one can trade at, nor a fair mark
to beat: a model that "beats" it on new, thin questions has beaten an empty book. Use bids and asks, or trades, or leave the question out. (Gates 1 and 2 read
the same history; gate 2's model did not beat even that price, so its NO PASS stands.)
