"""The Foresea Fund's orchestrator: turns analysts' signals into paper trades (docs/fund.md).

Models advise; this code decides. Each cycle it:

1. collects signals in one shape from every analyst it has (a Signal: instrument, side, the
   edge the analyst expects per dollar after costs, how far that analyst is trusted, and the
   facts behind it);
2. exits positions whose reason is gone: a binary side only when a fresh forecast values it
   below its bid by the same margin an entry needs (so an unproven model cannot churn the book
   on a one-point disagreement), a pair back inside its exit band or past its holding limit, an
   option structure when the index model values it below its bid by that same margin;
3. sizes new positions small: a fraction of Kelly scaled by trust for event contracts, a fixed
   risk budget scaled by trust for pairs and for option structures (whose budget is the most
   they can lose), under hard limits (10% of the fund per position, 40% per asset class and 10%
   for options, 15% net per underlying, 20% kept in cash);
4. offsets any underlying beyond its limit with the cheapest liquid leg on another venue (a
   Kalshi perp for MCX metals and crude, say) rather than letting concentration build;
5. writes every order's attribution and its fact sheet, so the trade note can only say what
   the numbers say (fund_notes).

Analysts in this first version (and why some are absent):
- event_model: the on-device model's nightly forecasts on the Edge board.
- pairs_model: the commodity-pairs tracker's relative-value trades (since 2026-11-22): a price
  ratio far from its own 10-year normal, bet back toward it (commodity_pairs.RV_*). A pair
  held back, or with no expected gain, is skipped with that reason recorded.
- options_model (fund_options): the index model forecasts ranges, not direction, so it trades
  them where a range is the whole bet: defined-risk option structures on the NSE indices it
  covers. It opens no index futures until a directional analyst joins.

Since 2026-11-16 the scorecard (fund_scorecard) sizes every analyst by its proven edge: the
signals reach plan() with the trust it set.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Optional, Sequence

from analyzing_llm_rationale import fund_risk

POSITION_CAP = 0.10
CLASS_CAP = 0.40
UNDERLYING_CAP = 0.15
CASH_FLOOR = 0.20
KELLY_FRACTION = 0.25
PAIR_RISK = 0.05
#: Smallest edge per dollar worth paying the spread for.
MIN_EDGE = 0.05
#: The starting trust, behind every starting size. The scorecard (fund_scorecard) sets each
#: analyst's trust from its proven edge: half this on trial, up to 2.5x this when proven.
DEFAULT_TRUST = 0.25
#: Binary prices outside this band leave too little to win or too much to lose on a model error.
#: 2026-11-30: never a side under 5 cents. On 3,000 settled Polymarket markets, YES at 2-5 cents plus a cent of
#: cost lost 58% of the money (95% -82% to -29%); the earlier floor of 3 cents let the fund buy them.
PRICE_BAND = (0.05, 0.97)
#: A prediction-market analyst must earn its keep (owner, 2026-11-30: "as long as the trades we make are
#: genuinely making us money"): when its closed and open profit together fall to this loss, as a share of the
#: fund, it opens nothing new until it is back above the smaller loss. Held bets run on under their own rules.
KEEP_PAUSE = 0.005
KEEP_RESUME = 0.002
KEEP_ANALYSTS = ("blend_model",)
#: A forecast older than this no longer backs a trade.
MAX_FORECAST_AGE_H = 48.0
#: Kalshi charges a fee on event contracts; this conservative per-dollar cost is taken off the edge.
EVENT_COST = 0.02
#: Orders smaller than this are not worth the fees and noise.
MIN_ORDER_USD = 5.0
#: A forecast further than this from the market price is far more often a model error than an
#: edge (the on-device model's inverted 98% forecasts of 2026-11-08 were 92 and 95 points out),
#: so it is not traded until the analyst has a graded record that says otherwise.
MAX_DISAGREEMENT = 0.30
#: A book wider than this has no price in its middle (docs/research/price-bias-archive-2026-11-30).
MAX_SPREAD = 0.10
#: "Avoid trades on trivia questions" (owner, 2026-12-01): no new bet on sports, entertainment or a
#: novelty (a trailer, a wedding, a coach's job, what someone says, an AI milestone). Held bets keep their own exits.
TRIVIA_DOMAINS = frozenset({"sports", "entertainment"})
TRIVIA = re.compile(
    r"\b(trailers?|movies?|films?|box office|rotten tomatoes|oscars?|grammys?|emmys?|golden globes?|albums?|songs?|billboard|spotify|netflix"
    r"|streamed|celebrit\w+|marr(?:y|ied)|wedding|engaged to|get engaged|divorced?|pregnan\w+|baby|coach(?:es)?|quarterback|exact score"
    r"|\w+ vs\.? \w+|nfl|nba|mlb|nhl|ncaa|ufc|uefa|fifa|super bowl|world cup|formula 1|f1|grand prix|olympics?|heisman|ballon d'or"
    r"|person of the year|nobel|pulitzer|eurovision|miss universe|reality tv|bachelor(?:ette)?|taylor swift|mrbeast|kardashian\w*|gta vi"
    r"|youtube|tiktok|instagram|followers|subscribers|tweets?|posts? on (?:x|truth social)|mentions?|mentioned|say|says|wear|aliens?|ufos?|bigfoot"
    r"|millennium prize|artificial general intelligence|agi|(?:best|top|#1) (?:free )?(?:ai|app)\b|text arena|app store)\b", re.I)
#: The same in a market's id or rules, where a question does not say it ("Bill Belichick out before Dec 1").
TRIVIA_RULES = re.compile(r"\b(head coach|trailer|box office|rotten tomatoes|nfl|nba|mlb|nhl|ncaa|ufc|uefa|fifa)\b", re.I)
TRIVIA_ID = re.compile(r"^KX(NFL|NBA|WNBA|MLB|NHL|NCAA|UFC|UEFA|FIFA|MEDIARELEASE|OSCAR|GRAM|EMMY|ROTTEN|RT|SPOTIFY|BILLBOARD|NETFLIX|MENTION)"
                       r"|COACH|MENTION", re.I)
#: Markets closing sooner than this leave no time for a forecast to be checked or corrected.
MIN_LEAD_DAYS = 1.0
#: A forecast must also differ from the price by this many probability points, whatever its
#: edge per dollar: on a 6c contract a 2-point gap reads as a 30% edge, yet it is noise for a
#: model with no graded record. Exits need the same gap as entries.
MIN_GAP = 0.05
#: Graceful exits (docs/fund.md, 2026-11-29): a prediction-market side at or below this share of its
#: entry price on two checks at least this far apart is sold, whatever the trading window. Nothing is
#: sold for pennies.
EXIT_FRACTION = 0.5
EXIT_CONFIRM_MINUTES = 60
EXIT_MIN_PRICE = 0.02
#: Why a futures pair that has lost fund_risk.TRIAL_LOSS of the fund is closed (futures have no most-they-can-lose).
PAIR_CUT = "this pair has lost"
#: Option structures (fund_options): the most one may lose, as a share of the fund at trust
#: 0.25 (it scales with trust like the pairs budget), and the most all of them together may.
OPTION_RISK = 0.02
#: Counts the spreads' current value, not their risk: two at 10% risk, plus a held one's gains, need room past 20%.
#: What each may lose is its scorecard size: 1% on trial, 10% proven (owner, 2026-12-31).
OPTION_CLASS_CAP = 0.26
#: Brokerage, exchange charges and taxes on every leg, per rupee at risk.
OPTION_COST = 0.02
OPTION_SIDES = ("BULL", "BEAR", "MOVE", "RANGE")
#: Which way a side leans on its underlying (fund_ledger.DIRECTION); unlisted sides lean long.
DIRECTION = {"SHORT": -1.0, "BEAR": -1.0, "MOVE": 0.0, "RANGE": 0.0}


@dataclass
class Signal:
    analyst: str
    instrument: dict
    side: str
    price: float  # the entry the edge assumes (ask for a buy)
    edge: float  # expected profit per dollar committed, after costs
    trust: float
    facts: list[dict] = field(default_factory=list)
    pair_key: Optional[str] = None
    kelly: Optional[float] = None  # binary only: Kelly fraction of the fund
    reason: str = ""  # a rule that trades whatever the edge says why in its own words
    max_loss: Optional[float] = None  # the most it may lose, as a share of the fund, when under its analyst's limit


@dataclass
class Order:
    action: str  # buy or sell
    instrument: dict
    side: str
    quantity: float
    price: float
    purpose: str  # view, exit, hedge
    attribution: dict
    facts: list[dict]
    pair_key: Optional[str] = None
    reason: str = ""
    limit: Optional[float] = None  # the worst price it may fill at (prediction markets fill level by level)

    @property
    def notional(self) -> float:
        """In the instrument's own currency (rupees for NSE, BSE and MCX contracts)."""
        return self.quantity * self.price * float(self.instrument.get("multiplier") or 1.0)


def _fact(label: str, value: str, source: str) -> dict:
    return {"label": label, "value": value, "source": source}


def below_cost_fact(worth: float, cost: float) -> Optional[dict]:
    """What speaks against a spread the index model values below its cost (None when it does not)."""
    if worth >= cost:
        return None
    return _fact("against it", f"the fund's own index model values it {(1 - worth / cost) * 100:.1f}% less than it costs, "
                               "before charges; the case for it is a backtest that assumed better prices", "index model")


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _cents(x: float) -> str:
    return f"{x * 100:.1f}".rstrip("0").rstrip(".") + "¢"


def _age_hours(stamp: Any, now: datetime) -> Optional[float]:
    try:
        then = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return (now - then).total_seconds() / 3600.0


def event_instrument(row: Mapping[str, Any]) -> dict:
    platform = str(row.get("platform") or "kalshi").lower()
    ident = str(row.get("ident") or "")
    return {"id": f"{platform}:{ident}", "label": row.get("question") or ident, "venue": platform,
            "asset_class": "event", "underlying": f"{platform}:{ident}", "currency": "USD", "multiplier": 1.0,
            "key": ident}


def buy_limit(prob: float) -> float:
    """The most a side worth ``prob`` may cost: the entry bar (MIN_EDGE after costs, and MIN_GAP) solved for the price."""
    return min(prob - MIN_GAP, prob / (1.0 + MIN_EDGE + EVENT_COST), PRICE_BAND[1])


def sell_limit(worth: float) -> float:
    """The least a held side worth ``worth`` may be sold for: the exit bar solved for the bid."""
    return max(worth + MIN_GAP, worth / (1.0 - MIN_EDGE - EVENT_COST))


def is_trivia(row: Mapping[str, Any]) -> bool:
    """Whether a market is a trivia question, by its topic or its wording."""
    return (str(row.get("domain") or "").lower() in TRIVIA_DOMAINS
            or bool(TRIVIA.search(str(row.get("question") or "")))
            or bool(TRIVIA_RULES.search(str(row.get("resolution_criteria") or "")))
            or (str(row.get("platform") or "").lower() == "kalshi" and bool(TRIVIA_ID.search(str(row.get("ident") or "")))))


def event_signals(board: Iterable[Mapping[str, Any]], now: datetime, *, analyst: str = "event_model",
                  model_label: str = "the on-device model", trust: float = DEFAULT_TRUST,
                  max_disagreement: float = MAX_DISAGREEMENT) -> tuple[list[Signal], list[dict]]:
    """Signals for Edge board rows whose forecast beats the price after costs; and the rows
    skipped as implausible or too close to closing, with why."""
    out, skipped = [], []
    for row in board:
        p, bid, ask = row.get("model_probability"), row.get("market_bid"), row.get("market_ask")
        age = _age_hours(row.get("forecasted_at"), now)
        if p is None or bid is None or ask is None or age is None or age > MAX_FORECAST_AGE_H:
            continue
        p, bid, ask = float(p), float(bid), float(ask)
        label = str(row.get("question") or row.get("ident"))
        gap = abs(p - (bid + ask) / 2)
        if gap > max_disagreement:
            skipped.append({"instrument": event_instrument(row)["id"], "label": label,
                            "reason": f"forecast {_pct(p)} is {gap * 100:.0f} points from the market; "
                                      "treated as a likely model error until the model has a record"})
            continue
        if ask - bid > MAX_SPREAD + 1e-9:
            skipped.append({"instrument": event_instrument(row)["id"], "label": label,
                            "reason": f"bid and ask are {(ask - bid) * 100:.0f} cents apart: no price to trade on"})
            continue
        if is_trivia(row):
            skipped.append({"instrument": event_instrument(row)["id"], "label": label,
                            "reason": "trivia question (sports, entertainment or novelty): not traded"})
            continue
        lead = row.get("lead_days")
        if lead is not None and float(lead) < MIN_LEAD_DAYS:
            skipped.append({"instrument": event_instrument(row)["id"], "label": label,
                            "reason": "closes within a day"})
            continue
        for side, prob, price in (("YES", p, ask), ("NO", 1.0 - p, 1.0 - bid)):
            if not PRICE_BAND[0] <= price <= PRICE_BAND[1]:
                continue
            edge = (prob - price) / price - EVENT_COST
            if edge < MIN_EDGE or prob - price < MIN_GAP:
                continue
            source = f"{model_label} forecast {str(row.get('forecasted_at'))[:16].replace('T', ' ')} UTC"
            out.append(Signal(
                analyst=analyst, instrument=event_instrument(row), side=side, price=price, edge=edge, trust=trust,
                kelly=(prob - price) / (1.0 - price),
                facts=[_fact("question", str(row.get("question") or row.get("ident")), "venue"),
                       _fact(f"model probability of {side}", _pct(prob), source),
                       _fact(f"price to buy {side}", _cents(price), f"{row.get('platform')} order book"),
                       _fact("expected profit per dollar after costs", _pct(edge), "orchestrator")],
            ))
    return out, skipped


def blend_probability(model_p: float, market_p: float, params: Mapping[str, Any]) -> float:
    """The blend analyst's probability: logistic weights on logit(market), logit(model), gap."""
    def logit(x: float) -> float:
        x = min(max(float(x), 0.01), 0.99)
        return math.log(x / (1 - x))
    lm, lp = logit(market_p), logit(model_p)
    z = float(params["intercept"]) + sum(float(c) * v for c, v in zip(params["coef"], (lm, lp, lp - lm)))
    return 1.0 / (1.0 + math.exp(-z))


def blend_board(board: Iterable[Mapping[str, Any]], params: Mapping[str, Any]) -> list[dict]:
    """Edge board rows with the model's forecast replaced by the blend's (the raw one kept)."""
    out = []
    for row in board:
        p, m = row.get("model_probability"), row.get("market_probability")
        if m is None and row.get("market_bid") is not None and row.get("market_ask") is not None:
            m = (float(row["market_bid"]) + float(row["market_ask"])) / 2
        if p is None or m is None:
            continue
        out.append({**row, "raw_model_probability": p,
                    "model_probability": round(blend_probability(float(p), float(m), params), 4)})
    return out


#: Fund pairs read from a tracker pair under another name: MCX crude and natural gas futures are
#: priced off WTI and Henry Hub, so their ratio is the tracker's WTI / gas ratio.
PAIR_TRACKER = {"crude-natgas": "wti-natgas"}


def tracker_key(fund_key: str) -> str:
    return PAIR_TRACKER.get(fund_key, fund_key)


def pair_signals(tracker: Mapping[str, Any], universe_pairs: Sequence[Mapping[str, Any]], *,
                 analyst: str = "pairs_model", trust: float = DEFAULT_TRUST) -> tuple[list[Signal], list[dict]]:
    """Relative-value trades for the fund's pairs, and the pairs held back, with why.

    Since 2026-11-22 a pair trade is a relative-value trade (commodity_pairs.RV_*): the price
    ratio at least 1.5 standard deviations from its own 10-year normal, betting it moves back
    toward it. The 60-session stretch is shown on the site but no longer traded: on 2010-2026 US
    futures it lost or broke even after costs (commodity_pairs.BACKTEST). A tracker from before
    relative value falls back to that older rule (legacy_pair_signals).
    """
    if tracker.get("relative_value") is None:
        return legacy_pair_signals(tracker, universe_pairs, analyst=analyst, trust=trust)
    rows = {p.get("key"): p for p in tracker.get("pairs") or []}
    rv_info = tracker.get("relative_value") or {}
    rule, record = rv_info.get("rule") or {}, rv_info.get("backtest") or {}
    signals, skipped = [], []
    for pair in universe_pairs:
        row = rows.get(tracker_key(pair["key"])) or {}
        rv = row.get("relative_value")
        if not rv or rv.get("side") is None:
            continue
        if not rv.get("signal"):
            skipped.append({"pair": pair["key"], "z": rv["z"], "reason": f"relative value at z={rv['z']:.2f} held back: "
                            + str(rv.get("held_back") or "no signal")})
            continue
        edge = float((rv.get("expected") or {}).get("per_trade") or 0.0)
        if edge <= 0.0:
            skipped.append({"pair": pair["key"], "z": rv["z"],
                            "reason": f"relative value at z={rv['z']:.2f} but its expected return is {_pct(edge)} a trade"})
            continue
        # side +1: the ratio is cheap, so buy the first leg and sell the second (and the reverse).
        a_side, b_side = ("LONG", "SHORT") if rv["side"] > 0 else ("SHORT", "LONG")
        facts = _rv_facts(pair, row, rv, rule, record)
        for leg, side in (("a", a_side), ("b", b_side)):
            signals.append(Signal(analyst=analyst, instrument=dict(pair[leg]), side=side, price=0.0,
                                  edge=edge, trust=trust, facts=facts, pair_key=pair["key"],
                                  reason=f"{rv['rich']} dear against {rv['cheap']}: the price ratio is {abs(rv['z']):.1f} "
                                         f"standard deviations {'above' if rv['z'] > 0 else 'below'} its 10-year normal"))
    return signals, skipped


def _rv_facts(pair: Mapping[str, Any], row: Mapping[str, Any], rv: Mapping[str, Any],
              rule: Mapping[str, Any], record: Mapping[str, Any]) -> list[dict]:
    years = int(rv.get("window_months") or 120) // 12
    pct = _ordinal(max(1, min(99, round(float(rv.get("percentile") or 0.0) * 100))))
    exp = rv.get("expected") or {}
    shared = float(rule.get("entry_z") or 1.5)
    entry = float(rv.get("entry_z") or shared)  # a pair can have its own line (RV_ENTRY_Z_BY_PAIR)
    facts = [_fact("pair", pair.get("label") or pair["key"], "fund universe"),
             _fact("relative value", f"{rv['rich']} dear against {rv['cheap']}: price ratio {rv.get('ratio')} against a "
                   f"{years}-year normal of {rv.get('usual')} (z {float(rv['z']):+.2f}, {pct} percentile)",
                   f"pairs tracker long view, data through {row.get('date')}"),
             _fact("entry rule", f"|z| >= {entry:g} against the {years}-year normal, betting toward it; "
                   f"out back inside |z| < {rule.get('exit_z', 0.5)} or after {rule.get('max_months', 24)} months",
                   "pairs tracker (commodity_pairs.RV_*)"),
             _fact("expected return per trade after costs", _pct(float(exp.get("per_trade") or 0.0)),
                   f"unseen-years average counted as {exp.get('prior_trades')} trades, plus {exp.get('backtest_trades')} "
                   f"backtest and {exp.get('live_trades')} live trades of this pair")]
    unseen = record.get("unseen") or {}
    if unseen:
        facts.append(_fact("relative-value backtest", f"on {unseen['years']}, unseen when the settings were picked: "
                           f"{unseen['trades']} trades, won {float(unseen['won']) * 100:.0f}%, "
                           f"{float(unseen['avg_return']) * 100:+.1f}% a trade on average",
                           f"{record.get('sample')} (scripts/pair_rv_backtest.py)"))
    own = rv.get("backtest") or {}
    if own:
        facts.append(_fact("this pair's backtest", f"{own['trades']} trades, won {float(own['won']) * 100:.0f}%, "
                           f"{float(own['avg_return']) * 100:+.1f}% a trade"
                           + (f", entering from {shared:g}" if entry != shared else ""), "scripts/pair_rv_backtest.py"))
    long_run = row.get("long_run") or {}
    story = long_run.get("story")
    if story:
        facts.append(_fact("cause", f"({story['driver']}) {story['cause'].split('. ')[0].rstrip('.')}",
                           "data/pair_episodes.json"))
    if row.get("z") is not None:
        facts.append(_fact("60-session stretch", f"z {float(row['z']):+.2f} (shown, not traded)",
                           f"pairs tracker, data through {row.get('date')}"))
    return facts


def legacy_pair_signals(tracker: Mapping[str, Any], universe_pairs: Sequence[Mapping[str, Any]], *,
                        analyst: str = "pairs_model", trust: float = DEFAULT_TRUST) -> tuple[list[Signal], list[dict]]:
    """The 60-session rule the fund traded until 2026-11-22: signals for stretched fund pairs
    expected to make money, and the skipped ones, with why.

    The expected return per signal is the tracker's blend of the US backtest with the pair's own
    MCX signals (commodity_pairs.expected_return), so it recalibrates as signals close. A tracker
    without that blend falls back to the US backtest alone.
    """
    rows = {p.get("key"): p for p in tracker.get("pairs") or []}
    backtest = (tracker.get("backtest") or {}).get("pairs") or {}
    window = (tracker.get("backtest") or {}).get("window", "")
    rule = tracker.get("rule") or {}
    signals, skipped = [], []
    for pair in universe_pairs:
        row, record = rows.get(pair["key"]), backtest.get(pair["key"])
        if row is None or row.get("z") is None:
            continue
        if not row.get("stretched"):
            continue
        expected = row.get("expected")
        if expected is not None:
            edge = float(expected.get("per_signal") or 0.0)
            n = int(expected.get("mcx_signals") or 0)
            basis = (f"US backtest {window} counted as {expected.get('prior_signals')} signals"
                     if expected.get("us_backtest") is not None else "no US backtest (starts from zero)")
            source = f"{basis}, plus {n} MCX signal{'' if n == 1 else 's'}"
            label = "its expected return is"
        else:
            edge = float((record or {}).get("avg_return") or 0.0)
            source = f"pairs backtest {window}".strip()
            label = "its backtest averaged"
        if edge <= 0.0:
            skipped.append({"pair": pair["key"], "z": row["z"],
                            "reason": f"stretched at z={row['z']:.2f} but {label} {_pct(edge)} per signal"})
            continue
        z, beta = float(row["z"]), float(row.get("beta") or 1.0)
        # z < 0: leg a is cheap against b, so buy a and sell b (and the reverse).
        a_side, b_side = ("LONG", "SHORT") if z < 0 else ("SHORT", "LONG")
        facts = [_fact("pair", pair.get("label") or pair["key"], "fund universe"),
                 _fact("spread z-score", f"{z:.2f}", f"pairs tracker, data through {row.get('date')}"),
                 _fact("entry rule", f"|z| >= {rule.get('entry_z', 2.0)}"
                       + (f", price ratio |z| >= {rule['ratio_confirm_z']} the same way" if rule.get("ratio_confirm_z") else ""),
                       "pairs tracker"),
                 _fact("expected return per signal after costs", _pct(edge), source)]
        if row.get("z_ratio") is not None:
            facts.append(_fact("price ratio z-score", f"{float(row['z_ratio']):.2f}",
                               f"pairs tracker, data through {row.get('date')}"))
        tracker_long = tracker.get("long_run") or {}
        long_view = _long_run_fact(row.get("long_run"), tracker_long.get("driver_record") or {})
        if long_view:
            facts.append(long_view)
        # The long-run label sizes the trade: a bet away from the 10-year average is taken smaller
        # (commodity_pairs.TIDE_AWAY_SIZE, tested in scripts/pair_tide_backtest.py), and its record,
        # tested and live, rides along so the label's credibility is visible on every trade.
        label_info = tracker_long.get("tide") or {}
        label = (row.get("long_run") or {}).get("tide")
        size = float(label_info.get("away_size") or 1.0) if label == "away" else 1.0
        label_fact = _tide_fact(label, label_info, size)
        if label_fact:
            facts.append(label_fact)
        if record:
            facts.append(_fact("US backtest win rate", _pct(float(record.get("win_rate") or 0.0)), "pairs backtest"))
        facts.append(_fact("hedge ratio", f"{beta:.2f}", "pairs tracker"))
        # Equal-dollar legs; the regression hedge ratio is reported, not applied. On 1997-2026 oil
        # pairs, sizing by it did no better (2026-11-17), and on a short history it can be near zero.
        for leg, side in (("a", a_side), ("b", b_side)):
            signals.append(Signal(analyst=analyst, instrument=dict(pair[leg]), side=side, price=0.0,
                                  edge=edge, trust=trust * size, facts=facts, pair_key=pair["key"]))
    return signals, skipped


def graceful_exits(snapshot: Mapping[str, Any], watch: Mapping[str, Mapping[str, Any]], now: datetime, *,
                   owner_holds: Sequence[Mapping[str, Any]] = ()) -> tuple[list[Order], dict[str, dict]]:
    """Sales of held prediction-market sides that have lost half their price, and the new watch list.

    The rule (docs/fund.md, "Graceful exits"): at or below EXIT_FRACTION of the entry price on two
    checks at least EXIT_CONFIRM_MINUTES apart. ``watch`` maps "instrument|side" to when a side was
    first seen below the level (the last board's ``exit_watch``). A side that recovers leaves the watch.
    Option spreads, futures pairs, sides already worth pennies and markets the owner holds
    (``owner_holds`` entries with an ``instrument_id``) are left alone."""
    held = {h.get("instrument_id") for h in owner_holds if h.get("instrument_id")}
    orders: list[Order] = []
    out: dict[str, dict] = {}
    for pos in snapshot.get("positions") or []:
        entry, mark = float(pos.get("entry_price") or 0.0), pos.get("mark")
        if pos.get("kind") != "binary" or mark is None or entry <= 0 or not float(pos.get("quantity") or 0):
            continue
        mark, key = float(mark), f"{pos['instrument_id']}|{pos['side']}"
        if pos["instrument_id"] in held or mark > EXIT_FRACTION * entry or mark < EXIT_MIN_PRICE:
            continue
        since = str((watch.get(key) or {}).get("since") or now.isoformat())
        out[key] = {"since": since, "entry_price": entry, "mark": mark}
        waited = (now - datetime.fromisoformat(since)).total_seconds()
        if key not in watch or waited < EXIT_CONFIRM_MINUTES * 60:
            continue
        level = EXIT_FRACTION * entry
        orders.append(Order("sell", {"id": pos["instrument_id"], "label": pos.get("label")}, pos["side"],
                            pos["quantity"], mark, "exit", pos.get("attribution") or {},
                            [_fact("position", f"{pos['side']} {pos.get('label') or pos['instrument_id']}", "fund ledger"),
                             _fact("entry price", _cents(entry), "fund ledger"),
                             _fact("price now", _cents(mark), "order book"),
                             _fact("exit level", f"{_cents(level)}, half the entry price", "risk limits"),
                             _fact("below it since", since[:16].replace("T", " ") + " UTC", "risk limits")],
                            reason="price at or below half its entry on two checks in a row: out before it can lose the rest"))
    return orders, out


def stop_sales(snapshot: Mapping[str, Any], stop: Mapping[str, Any]) -> list[Order]:
    """Sales of every spread and futures leg with a price once the fund's own stop has tripped (fund_risk.fund_stop).
    Prediction-market bets keep their own exit (graceful_exits); the owner's holds do not apply. A pair with an
    unpriced leg waits, so neither leg is left alone."""
    waiting = {p["pair_key"] for p in snapshot.get("positions") or [] if p.get("pair_key") and not p.get("mark")}
    return [Order("sell", {"id": p["instrument_id"], "label": p.get("label")}, p["side"], float(p["quantity"]), float(p["mark"]),
                  "exit", p.get("attribution") or {},
                  [_fact("position", f"{p['side']} {p.get('label') or p['instrument_id']}", "fund ledger"),
                   _fact("highest fund value", f"${float(stop['peak_usd']):,.0f}", "fund ledger"),
                   _fact("stop level", f"${float(stop['level_usd']):,.0f}, passed {str(stop['since'])[:10]}", "risk limits")],
                  pair_key=p.get("pair_key"),
                  reason=f"the fund fell {_share_text(fund_risk.FUND_STOP)} from its highest value: out of everything until the owner restarts it")
            for p in snapshot.get("positions") or []
            if p.get("kind") in ("option", "linear") and p.get("mark") and float(p.get("quantity") or 0)
            and p.get("pair_key") not in waiting]


def blocked_pairs(signals: Sequence[Signal], held: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[str, str]:
    """Pairs whose signals must not be opened now, with why.

    The same pair held the other way round: the two would cancel and pay the costs twice (2026-12-01: the fund sold
    copper / bought aluminium against the pair the owner asked to keep open). And a pair one of whose legs is already
    held: that leg would be skipped and the other opened alone."""
    flip = {"LONG": "SHORT", "SHORT": "LONG"}
    out: dict[str, str] = {}
    for key in {s.pair_key for s in signals if s.pair_key}:
        legs = [(s.instrument["id"], s.side) for s in signals if s.pair_key == key]
        have = [leg in held for leg in legs]
        if any((held.get((iid, flip.get(side, ""))) or {}).get("pair_key") == key for iid, side in legs):
            out[key] = "the fund holds this pair the other way round"
        elif any(have) and not all(have):
            out[key] = "one of its legs is already held, and a leg is not opened alone"
    return out


def owner_closes(snapshot: Mapping[str, Any], closes: Sequence[Mapping[str, Any]],
                 fills: Mapping[str, Mapping[str, float]]) -> tuple[list[Order], list[dict]]:
    """Sales of the positions the owner asked to close, and those that cannot be sold yet, with why.

    ``closes`` are entries of configs/fund_owner_actions.json: ``instrument_id``, ``side`` and ``requested_at``. Only a
    position opened before the request is sold, so an entry never sells a later bet. ``fills`` gives, per
    "instrument|side", the quantity its bids take now and the average price (a thin book sells the rest on a later
    cycle); a futures leg is sold at its mark, with its pair."""
    held = {(p["instrument_id"], p["side"]): p for p in snapshot.get("positions") or []}
    orders: list[Order] = []
    waiting: list[dict] = []
    for c in closes:
        pos = held.get((c.get("instrument_id"), c.get("side")))
        if pos is None or pos.get("kind") not in ("binary", "linear") or not float(pos.get("quantity") or 0):
            continue
        if datetime.fromisoformat(str(pos.get("opened_at"))) > datetime.fromisoformat(str(c["requested_at"])):
            continue
        fill = fills.get(f"{pos['instrument_id']}|{pos['side']}")
        if pos.get("awaiting_result") or not fill or not fill["quantity"] > 0:
            waiting.append({"instrument": pos["instrument_id"], "label": pos.get("label"),
                            "reason": "owner asked to close it; nothing is bidding for it now"})
            continue
        quantity = min(float(pos["quantity"]), float(fill["quantity"]))
        binary = pos["kind"] == "binary"
        money = (lambda x: _cents(round(x, 4))) if binary else (lambda x: f"{x:,.2f}")
        orders.append(Order("sell", {"id": pos["instrument_id"], "label": pos.get("label")}, pos["side"], quantity,
                            float(fill["price"]), "exit", pos.get("attribution") or {},
                            [_fact("position", f"{pos['side']} {pos.get('label') or pos['instrument_id']}", "fund ledger"),
                             _fact("entry price", money(float(pos["entry_price"])), "fund ledger"),
                             _fact("price", money(float(fill["price"])) + (", the average of the bids it sells into" if binary else ""),
                                   "order book" if binary else "last trade"),
                             _fact("instruction", str(c.get("reason") or "close it"), str(c.get("id") or ""))],
                            pair_key=pos.get("pair_key"), reason=str(c.get("reason") or "owner: close it")))
    return orders, waiting


def _share_text(share: float) -> str:
    """3% as "3%", 4.1% as "4.1%"."""
    return f"{share * 100:g}%"


def earn_your_keep(signals: Sequence[Signal], realized: Mapping[str, float], unrealized: Mapping[str, float], nav: float,
                   paused: Mapping[str, Any], now: datetime) -> tuple[list[Signal], list[dict], dict[str, dict]]:
    """Signals after the loss rule, the ones held back with why, and the new paused list.

    ``paused`` is the last board's ``earn_keep``: analyst -> when it was paused. Only the analysts in
    KEEP_ANALYSTS are judged, on their own closed and open profit; the proven strategies have their scorecard."""
    out: dict[str, dict] = {}
    for analyst in KEEP_ANALYSTS:
        total = float(realized.get(analyst) or 0.0) + float(unrealized.get(analyst) or 0.0)
        was = analyst in paused
        if nav > 0 and (total <= -KEEP_PAUSE * nav or (was and total < -KEEP_RESUME * nav)):
            out[analyst] = {"since": str((paused.get(analyst) or {}).get("since") or now.isoformat()), "total_usd": round(total, 2)}
    kept, held = [], []
    for s in signals:
        p = out.get(s.analyst)
        if p is None:
            kept.append(s)
            continue
        held.append({"instrument": s.instrument["id"], "label": s.instrument.get("label"),
                     "reason": f"{s.analyst} is {p['total_usd']:+,.0f} dollars in all, past its {KEEP_PAUSE:.1%} of the fund limit: "
                               f"no new bets until it recovers (paused {p['since'][:10]})"})
    return kept, held, out


def pair_exit_reason(row: Mapping[str, Any], entry: Mapping[str, Any], *, rv_rule: Optional[Mapping[str, Any]],
                     exit_z: float = 0.5, max_hold: int = 20) -> Optional[str]:
    """Why a held pair should close now, or None to keep it.

    Under relative value (``rv_rule``), a held pair closes back near its 10-year normal, after the
    rule's holding limit, or when it bets on the ratio moving further from that normal (a trade
    opened under the 60-session rule can, as copper / aluminium did in November 2026). A pair
    whose long view is missing today is kept: a failed fetch is not a reason to trade. Without
    ``rv_rule`` the 60-session rule's band and limit apply.
    """
    sessions = int(entry.get("sessions") or 0)
    if rv_rule is None:
        z = row.get("z")
        if z is not None and abs(float(z)) < exit_z:
            return f"spread back inside |z| < {exit_z}"
        return f"held {sessions} sessions, the {max_hold}-session limit" if sessions >= max_hold else None
    rv, side = row.get("relative_value"), entry.get("side")
    if not rv or not side:
        return None
    z, rv_exit = float(rv["z"]), float(rv_rule.get("exit_z", 0.5))
    if abs(z) < rv_exit:
        return f"price ratio back near its 10-year normal (|z| {abs(z):.2f} < {rv_exit})"
    if side * z > 0:
        return (f"this trade needs the price ratio to move further from its 10-year normal (z {z:+.2f}): relative "
                f"value says {rv.get('rich')} is the dear leg, the one this trade holds")
    limit = int(rv_rule.get("max_sessions") or 504)
    return f"held {sessions} sessions, the {limit}-session limit" if sessions >= limit else None


def _tide_fact(label: Optional[str], info: Mapping[str, Any], size: float) -> Optional[dict[str, str]]:
    """How trades with this long-run label have done: the tested record and the live one."""
    if label not in ("toward", "away") or not info.get("backtest"):
        return None
    bt = info["backtest"]

    def rec(r: Mapping[str, Any]) -> str:
        return f"{float(r['avg_return']) * 100:+.1f}% a trade, won {float(r['win_rate']) * 100:.0f}% (n={int(r['closed'])})"

    parts = [f"{'half' if size < 1 else 'full'} size: bets {'away from' if label == 'away' else 'toward'} "
             "the 10-year average",
             f"on {bt['sample']}: away {rec(bt['away'])}; toward {rec(bt['toward'])}"]
    unseen = bt.get("unseen") or {}
    if unseen and label == "away":
        dd = unseen["worst_drawdown"]
        parts.append(f"on unseen {unseen['years']}, half-sizing away trades cut the worst drawdown from "
                     f"{dd[0] * 100:.0f}% to {dd[1] * 100:.0f}%")
    live = info.get("live") or {}
    closed = {k: v for k, v in live.items() if (v or {}).get("closed")}
    if closed:
        parts.append("live MCX so far: " + "; ".join(f"{k} {rec(v)}" for k, v in sorted(closed.items())))
    else:
        parts.append("no live trades with this label closed yet")
    return _fact("long-run label record", "; ".join(parts), "pairs tracker (scripts/pair_tide_backtest.py)")


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _long_run_fact(long_run: Optional[Mapping[str, Any]], record: Mapping[str, Mapping[str, int]]
                   ) -> Optional[dict[str, str]]:
    """The pair's place in its 10-year history and the story behind it (pair_history): evidence only."""
    if not long_run:
        return None
    pct = _ordinal(max(1, min(99, round(float(long_run["percentile"]) * 100))))
    parts = [f"price ratio at the {pct} percentile of the last {int(long_run['window_months']) // 12} years"]
    direction = {"toward": "toward", "away": "away from"}.get(long_run.get("tide") or "")
    if direction:
        parts.append(f"this trade bets on a move {direction} that 10-year average")
    story = long_run.get("story")
    if story:
        parts.append(f"cause ({story['driver']}): {story['cause'].split('. ')[0].rstrip('.')}")
        kinds = ("temporary", "lasting") if story["driver"] == "mixed" else (story["driver"],)
        tallies = [f"{k} causes {record[k]['back']} of {record[k]['episodes']}" for k in kinds
                   if (record.get(k) or {}).get("episodes")]
        if tallies:
            parts.append("past extremes across the pairs back to normal within two years: " + ", ".join(tallies))
    analog = long_run.get("analogues") or {}
    if analog.get("back_12m") is not None:
        parts.append(f"after past months this far out it moved back toward usual within 12 months "
                     f"{analog['back_12m'] * 100:.0f}% of the time")
    return _fact("long-run context", "; ".join(parts), f"pairs tracker long view ({long_run.get('source')})")


def _attribution(signals: Sequence[Signal]) -> dict[str, float]:
    weights: dict[str, float] = {}
    for s in signals:
        weights[s.analyst] = weights.get(s.analyst, 0.0) + max(s.trust * s.edge, 1e-9)
    total = sum(weights.values())
    return {k: round(v / total, 4) for k, v in weights.items()}


def _option_book(instrument_id: str) -> str:
    """One structure per index and expiry: "nse_fo:NIFTY:condor:2026-11-17:..." -> "nse_fo:NIFTY:2026-11-17"."""
    venue, symbol, _kind, expiry = (instrument_id.split(":") + ["", "", "", ""])[:4]
    return f"{venue}:{symbol}:{expiry}"


def plan(snapshot: Mapping[str, Any], signals: Sequence[Signal], quotes: Mapping[str, Mapping[str, Any]],
         hedges: Mapping[str, dict], *, forecasts: Mapping[str, Mapping[str, Any]] = (),
         held_pairs: Mapping[str, Mapping[str, Any]] = (), pair_rows: Mapping[str, Mapping[str, Any]] = (),
         option_values: Mapping[str, float] = (), rates: Mapping[str, float] = (),
         exit_z: float = 0.5, max_hold: int = 20, rv_rule: Optional[Mapping[str, Any]] = None,
         owner_trims: Sequence[Mapping[str, Any]] = (), owner_holds: Sequence[Mapping[str, Any]] = (),
         entries: bool = True, risk_trims: bool = False) -> dict[str, Any]:
    """Orders for one cycle from the fund's nav() ``snapshot``, ``signals`` and ``quotes``.

    ``hedges`` maps an underlying to the instrument that offsets it. ``forecasts`` maps an event
    instrument id to its latest fresh forecast row (model_probability, forecasted_at): a held
    side is sold only when such a forecast values it below its bid, so positions the model has
    not looked at again are kept. ``held_pairs`` maps a held pair to the sessions it has been
    held and the side it holds on the price ratio (+1: first leg long), and ``pair_rows`` gives
    each pair's latest tracker row; ``rv_rule`` is the tracker's relative-value rule, which then
    decides pair exits (pair_exit_reason); a pair in ``owner_holds`` (the owner's "keep it
    open", configs/fund_owner_actions.json) is never closed by the rules and the exit it skipped
    is listed as passed. ``option_values`` is the index
    model's value of each held option structure, per unit; ``rates`` gives units of each
    currency per USD, so a rupee contract is sized in rupees. ``entries=False`` is the
    end-of-day check: exits, owner trims and hedges only, and every signal not already held
    is listed as passed. ``risk_trims`` sells down any other held position whose worst case is
    over the per-position limit (fund_risk.MAX_LOSS_PER_POSITION), as an owner trim would.
    """
    nav = float(snapshot["nav_usd"])
    cash = float(snapshot["cash_usd"])
    orders: list[Order] = []
    passed: list[dict] = []
    held = {(p["instrument_id"], p["side"]): p for p in snapshot.get("positions") or []}
    by_class = dict(snapshot.get("by_asset_class") or {})
    exposure = dict(snapshot.get("net_exposure_by_underlying") or {})
    forecasts = dict(forecasts)
    option_values = dict(option_values)
    rates = dict(rates)

    def rate(instrument: Mapping[str, Any]) -> float:
        return float(rates.get(instrument.get("currency", "USD"), 1.0))

    # 1. Exits, held to the same bar as entries: a held event side is sold only when a fresh
    #    forecast values it below its bid by MIN_GAP points and MIN_EDGE per dollar after costs,
    #    and never on a forecast far enough from the market to be a likely model error. A pair
    #    exits back in its band or after its holding limit.
    for (iid, side), pos in held.items():
        row = forecasts.get(iid)
        if pos["kind"] != "binary" or row is None or pos.get("mark") is None or row.get("model_probability") is None:
            continue
        p_yes, bid = float(row["model_probability"]), float(pos["mark"])
        worth = p_yes if side == "YES" else 1.0 - p_yes
        market_bid, market_ask = row.get("market_bid"), row.get("market_ask")
        if market_bid is not None and market_ask is not None and \
                abs(p_yes - (float(market_bid) + float(market_ask)) / 2) > MAX_DISAGREEMENT:
            continue
        if bid <= 0 or bid - worth < MIN_GAP or (bid - worth) / bid - EVENT_COST < MIN_EDGE:
            continue
        source = f"forecast {str(row.get('forecasted_at'))[:16].replace('T', ' ')} UTC"
        orders.append(Order("sell", {"id": iid, "label": pos.get("label")}, side, pos["quantity"], bid,
                            "exit", pos.get("attribution") or {},
                            [_fact("position", f"{side} {pos.get('label') or iid}", "fund ledger"),
                             _fact(f"model probability of {side}", _pct(worth), source),
                             _fact("bid now", _cents(bid), "order book"),
                             _fact("bid above the model's value", f"{(bid - worth) * 100:.1f} points", "orchestrator")],
                            reason="the latest forecast values this side well below what it sells for",
                            limit=sell_limit(worth)))
    holds = {str(h["pair_key"]): h for h in owner_holds if h.get("pair_key")}
    for key, entry in dict(held_pairs).items():
        row = dict(pair_rows).get(key) or {}
        lost = -float(entry.get("pnl_usd") or 0.0)
        if nav > 0 and lost >= fund_risk.TRIAL_LOSS * nav:
            why = f"{PAIR_CUT} ${lost:,.0f}, past its limit of {_share_text(fund_risk.TRIAL_LOSS)} of the fund"
        else:
            why = pair_exit_reason(row, entry, rv_rule=rv_rule, exit_z=exit_z, max_hold=max_hold)
        if why and key in holds:
            passed.append({"instrument": key, "label": key,
                           "reason": f"owner hold {holds[key].get('id', '')}: kept open although {why}"})
            continue
        if why and any(p.get("pair_key") == key and p.get("mark") is None for p in held.values()):
            passed.append({"instrument": key, "label": key,
                           "reason": f"to be closed ({why}), but a leg has no price now and a leg is not sold alone"})
            continue
        if why:
            for (iid, side), pos in held.items():
                if pos.get("pair_key") == key:
                    orders.append(Order("sell", {"id": iid, "label": pos.get("label")}, side, pos["quantity"],
                                        pos["mark"], "exit", pos.get("attribution") or {},
                                        [_fact("pair", key, "fund ledger"), _fact("reason", why, "pairs tracker")],
                                        pair_key=key, reason=why))
    for (iid, side), pos in held.items():
        if pos["kind"] != "option" or iid not in option_values or not pos.get("mark"):
            continue
        bid, worth = float(pos["mark"]), float(option_values[iid])
        if (bid - worth) / bid - OPTION_COST < MIN_EDGE:
            continue
        orders.append(Order("sell", {"id": iid, "label": pos.get("label")}, side, pos["quantity"], bid, "exit",
                            pos.get("attribution") or {},
                            [_fact("position", pos.get("label") or iid, "fund ledger"),
                             _fact("model value at expiry", f"{worth:,.2f} per unit", "index model"),
                             _fact("bid now", f"{bid:,.2f} per unit", "order book")],
                            reason="the index model now values this structure well below what it sells for"))
    # 1b. Owner trims (configs/fund_owner_actions.json): sell part of a held position so its
    #     worst case (fund_risk) is at most the share of the fund the owner set. Skipped when the
    #     position is already being sold, and repeated only if it grows 10% past the limit again.
    selling = {(o.instrument["id"], o.side) for o in orders if o.action == "sell"}
    for trim in owner_trims:
        key = (trim.get("instrument_id"), trim.get("side"))
        pos = held.get(key)
        if pos is None or key in selling or not pos.get("mark") or not float(pos.get("quantity") or 0):
            continue
        worst = fund_risk.position_worst_case(pos)
        share = float(trim.get("max_worst_case_share") or fund_risk.MAX_LOSS_PER_POSITION)
        limit = share * nav
        if worst <= limit * 1.10:
            continue
        part = 1.0 - limit / worst
        orders.append(Order("sell", {"id": key[0], "label": pos.get("label")}, key[1],
                            float(pos["quantity"]) * part, float(pos["mark"]), "trim",
                            pos.get("attribution") or {},
                            [_fact("position", pos.get("label") or key[0], "fund ledger"),
                             _fact("worst case now", f"${worst:,.0f} ({worst / nav:.1%} of the fund)", "risk limits"),
                             _fact("owner's limit", f"{share:.0%} of the fund (${limit:,.0f})",
                                   f"owner instruction {trim.get('id', '')}".strip()),
                             _fact("selling", f"{part:.0%} of the position at {float(pos['mark']):,.2f} per unit",
                                   "orchestrator")],
                            reason=str(trim.get("reason") or f"owner: trim to a {share:.0%} worst case")))
    # 1c. Risk trims (2026-11-25): the per-position limit binds held positions too. A position
    #     whose worst case is over it (positions bought before the limit, or grown since) is sold
    #     down to it, with the same 10% slack as owner trims. Pair legs are left alone (they are
    #     small and a lone leg would unbalance the pair). The fund's one large loss so far, -$585
    #     on an inherited Kalshi NO, came from such a position, and on 2026-11-25 they filled the
    #     40% budget that a relative-value pair needed.
    if risk_trims and nav > 0:
        selling = {(o.instrument["id"], o.side) for o in orders if o.action == "sell"}
        for key, pos in sorted(held.items()):
            if key in selling or pos.get("pair_key") or not pos.get("mark") or not float(pos.get("quantity") or 0):
                continue
            share = fund_risk.held_limit(pos)
            limit = share * nav
            worst = fund_risk.position_worst_case(pos)
            if worst <= limit * 1.10:
                continue
            part = 1.0 - limit / worst
            orders.append(Order("sell", {"id": key[0], "label": pos.get("label")}, key[1],
                                float(pos["quantity"]) * part, float(pos["mark"]), "trim",
                                pos.get("attribution") or {},
                                [_fact("position", pos.get("label") or key[0], "fund ledger"),
                                 _fact("worst case now", f"${worst:,.0f} ({worst / nav:.1%} of the fund)", "risk limits"),
                                 _fact("limit", f"{_share_text(share)} of the fund per position "
                                       f"(${limit:,.0f})", "risk limits"),
                                 _fact("selling", f"{part:.0%} of the position at {float(pos['mark']):,.2f} per unit",
                                       "orchestrator")],
                                reason=f"over the {_share_text(share)} per-position risk limit: "
                                       f"sell {part:.0%} so its worst case is ${limit:,.0f}"))
    books = {_option_book(iid) for (iid, _side), pos in held.items() if pos["kind"] == "option"}

    # 2. Entries, best edge x trust first, inside every limit, and inside the risk limits
    # (fund_risk): no new position may lose more than 3% of the fund, and everything held
    # together no more than 40%. A pair's two legs are sized together.
    # Sales planned above (exits, trims) run first, so the risk and cash they free count here.
    freed_risk = freed_cash = 0.0
    for o in orders:
        pos = held.get((o.instrument["id"], o.side))
        if o.action == "sell" and pos and float(pos.get("quantity") or 0):
            part = min(1.0, float(o.quantity) / float(pos["quantity"]))
            freed_risk += fund_risk.position_worst_case(pos) * part
            freed_cash += float(pos.get("value_usd") or 0.0) * part
    budget = max(0.0, cash + freed_cash - CASH_FLOOR * nav)
    worst_total = max(0.0, fund_risk.portfolio_worst_case(snapshot.get("positions") or []) - freed_risk)
    pair_room: dict[str, float] = {}
    blocked = blocked_pairs(signals, held)
    for s in sorted(signals, key=lambda s: -(s.edge * s.trust)):
        iid = s.instrument["id"]
        if (iid, s.side) in held:
            continue
        if s.pair_key in blocked:
            passed.append({"instrument": iid, "label": s.instrument.get("label"), "pair_key": s.pair_key, "reason": blocked[s.pair_key]})
            continue
        if not entries:
            passed.append({"instrument": iid, "label": s.instrument.get("label"),
                           "reason": "end-of-day check: exits and risk only; new positions wait for the next open"})
            continue
        other = {"YES": "NO", "NO": "YES"}.get(s.side)
        if other and (iid, other) in held:
            # Buying the other side of a held market only pays the spread twice.
            passed.append({"instrument": iid, "label": s.instrument.get("label"),
                           "reason": f"the fund holds {other} on this market"})
            continue
        quote = quotes.get(iid) or {}
        if s.instrument.get("asset_class") == "event":
            price = s.price
            target = min(POSITION_CAP, KELLY_FRACTION * s.trust * float(s.kelly or 0.0)) * nav
        elif s.side in OPTION_SIDES:
            if _option_book(iid) in books:
                passed.append({"instrument": iid, "label": s.instrument.get("label"),
                               "reason": "the fund already holds a structure on this index and expiry"})
                continue
            price = s.price
            target = min(POSITION_CAP, OPTION_RISK * s.trust * 4) * nav  # trust 0.25 -> 2% at risk
        else:
            price = quote.get("ask") if s.side == "LONG" else quote.get("bid")
            if price is None:
                passed.append({"instrument": iid, "reason": "no price to trade at"})
                continue
            target = min(POSITION_CAP, PAIR_RISK * s.trust * 4) * nav  # trust 0.25 -> 5% per leg
        cls = s.instrument.get("asset_class", "")
        cap = OPTION_CLASS_CAP if cls == "option" else CLASS_CAP
        target = min(target, cap * nav - by_class.get(cls, 0.0), budget)
        kind = fund_risk.kind_of(cls, s.side, OPTION_SIDES)
        per_dollar = fund_risk.loss_per_dollar(kind, cls)
        limit = min(fund_risk.position_limit(s.analyst), 1.0 if s.max_loss is None else s.max_loss)
        if s.pair_key and s.pair_key in pair_room:
            room = pair_room[s.pair_key]
        else:
            room = fund_risk.entry_room(nav, worst_total, per_dollar, legs=2 if s.pair_key else 1, limit=limit)
            if s.pair_key:
                pair_room[s.pair_key] = room
        if room < target:
            if room < MIN_ORDER_USD:
                passed.append({"instrument": iid, "label": s.instrument.get("label"),
                               "reason": "no room under the risk limits (worst case per position "
                                         f"{_share_text(limit)}, all positions "
                                         f"{fund_risk.MAX_LOSS_TOTAL:.0%} of the fund)"})
                continue
            target = room
        if target < MIN_ORDER_USD:
            passed.append({"instrument": iid, "reason": "no room under the fund's limits"})
            continue
        worst = target * per_dollar
        qty = target * rate(s.instrument) / (price * float(s.instrument.get("multiplier") or 1.0))
        orders.append(Order("buy", s.instrument, s.side, qty, price, "view", _attribution([s]),
                            s.facts + [_fact("size", f"{target / nav * 100:.1f}% of the fund", "orchestrator"),
                                       _fact("worst case", f"${worst:,.0f} ({worst / nav:.1%} of the fund)"
                                             + ("" if kind != "linear" else f", on a {per_dollar:.0%} move"),
                                             "risk limits")],
                            pair_key=s.pair_key, reason=s.reason or f"edge {_pct(s.edge)} per dollar after costs",
                            limit=buy_limit(price * (1.0 + s.edge + EVENT_COST)) if cls == "event" else None))
        budget -= target
        worst_total += worst
        by_class[cls] = by_class.get(cls, 0.0) + target
        if s.side in OPTION_SIDES:
            books.add(_option_book(iid))
        sign = DIRECTION.get(s.side, 1.0)
        exposure[s.instrument.get("underlying", iid)] = exposure.get(s.instrument.get("underlying", iid), 0.0) + sign * target

    # A leg whose partner found no room or price would be a bare bet on one metal: the pair waits.
    legs = {}
    for o in orders:
        if o.action == "buy" and o.pair_key:
            legs.setdefault(o.pair_key, []).append(o)
    for key, pair_orders in legs.items():
        if len(pair_orders) == 1 and sum(s.pair_key == key for s in signals) > 1:
            [lone] = pair_orders
            orders.remove(lone)
            budget += lone.notional / rate(lone.instrument)
            sign = DIRECTION.get(lone.side, 1.0)
            under = lone.instrument.get("underlying", lone.instrument["id"])
            exposure[under] = exposure.get(under, 0.0) - sign * lone.notional / rate(lone.instrument)
            passed.append({"instrument": lone.instrument["id"], "label": lone.instrument.get("label"), "pair_key": key,
                           "reason": "the pair's other leg could not be opened"})

    # 3. Hedges: offset any non-event underlying beyond its limit on another venue.
    for underlying, net in exposure.items():
        excess = abs(net) - UNDERLYING_CAP * nav
        hedge = hedges.get(underlying)
        if excess < MIN_ORDER_USD or hedge is None or ":" in underlying:
            continue
        side = "SHORT" if net > 0 else "LONG"
        quote = quotes.get(hedge["id"]) or {}
        price = quote.get("bid") if side == "SHORT" else quote.get("ask")
        if price is None or excess > budget:
            passed.append({"instrument": hedge["id"], "reason": f"could not hedge {underlying}"})
            continue
        orders.append(Order("buy", hedge, side, excess * rate(hedge) / (price * float(hedge.get("multiplier") or 1.0)), price,
                            "hedge", {"risk_overlay": 1.0},
                            [_fact("underlying", underlying, "fund ledger"),
                             _fact("net exposure", f"${abs(net):,.0f}", "fund ledger"),
                             _fact("limit", f"${UNDERLYING_CAP * nav:,.0f}", "orchestrator"),
                             _fact("hedge leg", hedge.get("label") or hedge["id"], "fund universe")],
                            reason=f"{underlying} exposure above {UNDERLYING_CAP:.0%} of the fund"))
        budget -= excess
    return {"orders": orders, "passed": passed}
