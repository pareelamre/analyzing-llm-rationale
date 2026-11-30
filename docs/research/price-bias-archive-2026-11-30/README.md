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
