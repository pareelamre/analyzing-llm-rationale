"""Questions Foresea forecasts only to learn from (docs/fund.md, "Questions that settle soon").

The nightly pass re-forecasts the Edge board's questions, most of which close months away, so almost nothing
settles: 14 markets in the three weeks to 2026-11-30. This module finds questions that close within two weeks,
asking each venue for that window directly. Each is forecast once; its snapshot key ends in ``_learn``, which keeps
it off the Edge board, out of the fund's signals and out of the public record. Only the weekly learning step
(scripts/fund_learn.py) reads them, once they settle.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

#: Snapshot keys of learning questions end with this.
KEY_SUFFIX = "_learn"
MIN_DAYS, MAX_DAYS = 1.5, 14.0
PRICE_LOW, PRICE_HIGH = 0.05, 0.95
MAX_SPREAD = 0.06
#: 24-hour volume below which a price says little: dollars on Polymarket, contracts on Kalshi.
MIN_VOLUME = {"Polymarket": 500.0, "Kalshi": 100.0}
#: At most this share of a night from one busy group; the rest of the night is spread over the other groups.
GROUP_SHARE = {"Sports": 0.10, "Crypto": 0.15}
PAGES = {"Polymarket": 8, "Kalshi": 8}
#: Bets inside one game or on a machine-made grid: many, alike, and nothing the news can tell the model.
GRID = re.compile(r"exact (score|margin)|set winner|first set|fastest lap|up or down|\bo/u\b|over/under|spread:|total (goals|points|runs|sets|games)"
                  r"|both teams to score|first (goal|touchdown)|map \d|odd or even|# tweets", re.I)


def is_learning_key(key: Any) -> bool:
    return str(key or "").endswith(KEY_SUFFIX)


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _stamp(when: datetime) -> str:
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def _lead(close_time: Any, now: datetime) -> Optional[float]:
    try:
        when = datetime.fromisoformat(str(close_time).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return (when - now).total_seconds() / 86400.0


def usable(quote: Dict[str, Any], bid: Optional[float], ask: Optional[float], volume: Optional[float], now: datetime) -> bool:
    price, lead = quote.get("probability"), _lead(quote.get("close_time"), now)
    if price is None or not PRICE_LOW <= price <= PRICE_HIGH or lead is None or not MIN_DAYS <= lead <= MAX_DAYS:
        return False
    if bid is None or ask is None or bid <= 0 or ask >= 1 or ask - bid > MAX_SPREAD:
        return False
    return (volume or 0.0) >= MIN_VOLUME.get(str(quote.get("platform")), 0.0) and not GRID.search(str(quote.get("question") or ""))


def polymarket(md, now: datetime) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for page in range(PAGES["Polymarket"]):
        rows = md._get_json(md.POLYMARKET_GAMMA_URL, params={
            "active": "true", "closed": "false", "limit": 100, "offset": 100 * page, "order": "volume24hr", "ascending": "false",
            "end_date_min": _stamp(now + timedelta(days=MIN_DAYS)), "end_date_max": _stamp(now + timedelta(days=MAX_DAYS))})
        rows = rows if isinstance(rows, list) else []
        for m in rows:
            quote = md._polymarket_quote(m)
            if {str(o["label"]).strip().lower() for o in quote.get("outcomes") or []} != {"yes", "no"}:
                continue
            volume = _number(m.get("volume24hr"))
            event = (m.get("events") or [{}])[0] or {}
            title = str(event.get("title") or "")
            if not usable(quote, _number(m.get("bestBid")), _number(m.get("bestAsk")), volume, now) or GRID.search(title):
                continue
            sport = bool(m.get("sportsMarketType") or m.get("gameId"))
            group = "Sports" if sport else md._market_category(f"{quote.get('question')} {title}", quote.get("category"))
            out.append({**quote, "category": group, "_event": f"p:{event.get('slug') or m.get('slug')}", "_volume": volume or 0.0})
        if len(rows) < 100:
            break
    return out


def kalshi(md, now: datetime) -> List[Dict[str, Any]]:
    """Kalshi's most traded question per event; its topic is read from the event when it is picked."""
    cursor, best = None, {}
    for _ in range(PAGES["Kalshi"]):
        params = {"status": "open", "limit": 1000, "mve_filter": "exclude",
                  "min_close_ts": int((now + timedelta(days=MIN_DAYS)).timestamp()),
                  "max_close_ts": int((now + timedelta(days=MAX_DAYS)).timestamp())}
        if cursor:
            params["cursor"] = cursor
        data = md._get_json(md.KALSHI_API_URL, params=params)
        data = data if isinstance(data, dict) else {}
        for m in data.get("markets") or []:
            if m.get("mve_collection_ticker"):
                continue
            quote = md._kalshi_quote(m)
            volume = _number(m.get("volume_24h_fp") or m.get("volume_24h"))
            if not usable(quote, quote.get("yes_bid"), quote.get("yes_ask"), volume, now):
                continue
            row = {**quote, "_event": f"k:{m.get('event_ticker')}", "_event_ticker": m.get("event_ticker"),
                   "_yes": m.get("yes_sub_title"), "_volume": volume or 0.0}
            if row["_volume"] > best.get(row["_event"], {"_volume": -1.0})["_volume"]:
                best[row["_event"]] = row
        cursor = data.get("cursor")
        if not cursor:
            break
    return list(best.values())


def _name_kalshi(md, row: Dict[str, Any]) -> Dict[str, Any]:
    data = md._get_json(f"{md.KALSHI_EVENTS_URL}/{row['_event_ticker']}")
    event = (data or {}).get("event") or {}
    title, sub = str(event.get("title") or row.get("question") or ""), str(row.get("_yes") or "").strip()
    question = f"{title} — {sub}" if sub and sub.lower() not in title.lower() else title
    category = str(event.get("category") or "")
    group = "Sports" if category.lower() == "sports" else md._market_category(question, category)
    return {**row, "question": question, "category": group, "description": row.get("description") or event.get("sub_title")}


def choose(rows: Iterable[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """One question per event, the busiest first, taken in turn from each topic so no topic fills the night."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    seen: Set[str] = set()
    for row in sorted(rows, key=lambda r: -r["_volume"]):
        if row["_event"] not in seen:
            seen.add(row["_event"])
            groups.setdefault(str(row.get("category") or "Other"), []).append(row)
    room = {g: (max(1, int(limit * GROUP_SHARE[g])) if g in GROUP_SHARE else limit) for g in groups}
    picked: List[Dict[str, Any]] = []
    while len(picked) < limit and any(groups[g] and room[g] for g in groups):
        for g in sorted(groups):
            if len(picked) < limit and groups[g] and room[g]:
                picked.append(groups[g].pop(0))
                room[g] -= 1
    return picked


def find(md, known: Set[Tuple[str, str]], ident_of, *, limit: int, now: Optional[datetime] = None, pause_s: float = 0.1) -> List[Dict[str, Any]]:
    """Up to ``limit`` new questions, half from each venue (a short venue leaves its room to the other).

    ``known`` holds (platform, ident) pairs already forecast; ``ident_of`` gives a quote's ident."""
    now = now or datetime.now(timezone.utc)
    if limit <= 0:
        return []
    pools: Dict[str, List[Dict[str, Any]]] = {}
    for name, lister in (("Polymarket", polymarket), ("Kalshi", kalshi)):
        try:
            pools[name] = [r for r in lister(md, now) if (r.get("platform"), ident_of(r)) not in known]
        except md.MarketDataError:
            pools[name] = []
    named: List[Dict[str, Any]] = []
    # Kalshi's list has no topic; read the events of the busiest ones only.
    for row in sorted(pools["Kalshi"], key=lambda r: -r["_volume"])[: 3 * limit]:
        try:
            row = _name_kalshi(md, row)
        except md.MarketDataError:
            continue
        if not GRID.search(row["question"]):
            named.append(row)
        time.sleep(pause_s)
    half = limit // 2
    from_k = choose(named, half)
    from_p = choose(pools["Polymarket"], limit - len(from_k))
    if len(from_k) + len(from_p) < limit:
        from_k = choose(named, limit - len(from_p))
    return [{**{k: v for k, v in r.items() if not k.startswith("_")}, "learning": True} for r in [*from_p, *from_k]]
