"""Fetch live prices from prediction-market venues (Polymarket, Kalshi).

Each fetcher returns a normalized dict compatible with the ``/predict``
``market_*`` fields, so a quote can be piped straight into an edge analysis::

    {
        "platform": "Polymarket",
        "question": "...",
        "market_url": "https://polymarket.com/market/...",
        "outcome": "Yes",
        "probability": 0.54,            # 0..1, or None when unpriced
        "outcomes": [{"label": "Yes", "probability": 0.54}, ...],
    }
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlparse

from opentelemetry import metrics, trace

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
venue_requests = metrics.get_meter(__name__).create_counter("market_data.requests", unit="1")

POLYMARKET_GAMMA_URL = "https://gamma-api.polymarket.com/markets"
POLYMARKET_EVENTS_URL = "https://gamma-api.polymarket.com/events"
POLYMARKET_TAGS_URL = "https://gamma-api.polymarket.com/tags"
# Gamma caps /tags at 100 rows per page and defaults to 50.
POLYMARKET_TAGS_PAGE_LIMIT = 100
POLYMARKET_CLOB_BOOK_URL = "https://clob.polymarket.com/book"
POLYMARKET_HISTORY_URL = "https://clob.polymarket.com/prices-history"
POLYMARKET_SPORTS_URL = "https://gamma-api.polymarket.com/sports"
POLYMARKET_COMMENTS_URL = "https://gamma-api.polymarket.com/comments"
POLYMARKET_SERIES_URL = "https://gamma-api.polymarket.com/series"
POLYMARKET_TRADES_URL = "https://data-api.polymarket.com/trades"
POLYMARKET_LEADERBOARD_URL = "https://data-api.polymarket.com/v1/leaderboard"
KALSHI_API_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"
KALSHI_EVENTS_URL = "https://api.elections.kalshi.com/trade-api/v2/events"
KALSHI_EXCHANGE_STATUS_URL = "https://api.elections.kalshi.com/trade-api/v2/exchange/status"
KALSHI_EXCHANGE_SCHEDULE_URL = "https://api.elections.kalshi.com/trade-api/v2/exchange/schedule"
KALSHI_LIVE_DATA_URL = "https://api.elections.kalshi.com/trade-api/v2/live_data"
KALSHI_SERIES_URL = "https://api.elections.kalshi.com/trade-api/v2/series"
_TIMEOUT_S = 12
_HEADERS = {"User-Agent": "foresea-market-bot/1.0"}

# The edge scan only considers genuinely contested markets. Near-certain
# longshots (e.g. a 0.2% World Cup outcome) have huge volume but produce
# spurious "edges" from small model differences, so they're filtered out.
_SCAN_MIN_PRICE = 0.05
_SCAN_MAX_PRICE = 0.95


class MarketDataError(RuntimeError):
    """Raised when a market cannot be fetched or parsed."""


class MarketDataNotFound(MarketDataError):
    """The venue returned HTTP 404, allowing an archive lookup."""


class MarketDataInputError(ValueError):
    """The caller supplied an invalid venue or market identifier."""


@tracer.start_as_current_span("market_data.fetch")
def _get_json(url: str, params: Optional[Dict[str, Any]] = None) -> Any:
    import requests

    host = urlparse(url).hostname or "unknown"
    trace.get_current_span().set_attribute("server.address", host)
    try:
        resp = requests.get(url, params=params, headers=_HEADERS, timeout=_TIMEOUT_S)
        if resp.status_code == 404:
            raise MarketDataNotFound("Market not found.")
        if resp.status_code != 200:
            raise MarketDataError(f"Market provider returned status {resp.status_code}.")
        result = resp.json()
    except Exception as exc:
        venue_requests.add(1, {"server.address": host, "outcome": "failure"})
        logger.warning("Market data request failed", extra={"venue_host": host}, exc_info=True)
        if isinstance(exc, MarketDataError):
            raise
        raise MarketDataError(f"Market request failed: {exc}") from exc
    venue_requests.add(1, {"server.address": host, "outcome": "success"})
    return result


def market_platform(platform: str, reference: str = "") -> str:
    """Honor explicit venue selection; infer only unambiguous legacy IDs."""
    value = platform.strip().lower()
    if value in ("poly", "polymarket"):
        return "polymarket"
    if value == "kalshi":
        return value
    if value:
        raise MarketDataInputError("platform must be kalshi or polymarket")
    if reference.isdigit():
        return "polymarket"
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+", reference):
        return "kalshi"
    raise MarketDataInputError("Specify platform for this market identifier")


def _object_rows(payload: Any, label: str) -> List[Dict[str, Any]]:
    if not isinstance(payload, list) or any(not isinstance(row, dict) for row in payload):
        raise MarketDataError(f"Invalid {label} response: expected a list of objects")
    return payload


def _as_list(value: Any) -> List[Any]:
    """Polymarket returns outcomes/prices as JSON-encoded strings or lists."""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except ValueError:
            return []
    return []


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _venue_news_articles(payload: Dict[str, Any], platform: str) -> List[Dict[str, Any]]:
    """Normalize any venue-supplied article objects without inventing sources.

    Neither venue guarantees an article collection in every market response, but
    both evolve their public payloads. Preserve recognized article collections
    when present so the forecasting API can merge them with its live news search.
    """
    articles: List[Dict[str, Any]] = []
    containers = [payload]
    containers.extend(
        item for item in (payload.get("events") or [])
        if isinstance(item, dict)
    )
    for container in containers:
        for field in ("news", "news_articles", "newsArticles", "articles", "relatedArticles"):
            values = container.get(field)
            if isinstance(values, dict):
                values = values.get("items") or values.get("articles") or []
            if not isinstance(values, list):
                continue
            for item in values:
                if not isinstance(item, dict):
                    continue
                title = item.get("title") or item.get("headline")
                url = item.get("url") or item.get("link")
                summary = item.get("summary") or item.get("description")
                if not any((title, url, summary)):
                    continue
                articles.append({
                    "title": str(title) if title else None,
                    "url": str(url) if url else None,
                    "summary": str(summary) if summary else None,
                    "source": str(item.get("source") or item.get("publisher") or platform),
                    "publish_date": item.get("publish_date")
                    or item.get("publishedAt")
                    or item.get("published_at"),
                })
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for article in articles:
        key = (
            (article.get("url") or "").strip().lower()
            or (article.get("title") or "").strip().lower()
        )
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(article)
    return deduped[:20]


def _polymarket_rules(market: Dict[str, Any]) -> Optional[str]:
    parts: List[str] = []
    for value in (
        market.get("rules"),
        market.get("description"),
        *[
            event.get("description")
            for event in (market.get("events") or [])
            if isinstance(event, dict)
        ],
    ):
        text = str(value or "").strip()
        if text and text not in parts:
            parts.append(text)
    return "\n\n".join(parts) or None


def _within_close_window(close_time: Any, min_days: Optional[float], max_days: Optional[float]) -> bool:
    """Whether a market's resolution time falls in [min_days, max_days] from now.

    Used to keep the track record to markets that will actually resolve in a
    useful window (not same-day noise, not multi-decade markets that never
    score). ``None`` bounds disable that side; an unparseable/absent close time
    is kept only when there's no max bound.
    """
    if min_days is None and max_days is None:
        return True
    if not close_time:
        return max_days is None
    try:
        cdt = datetime.fromisoformat(str(close_time).strip().replace("Z", "+00:00"))
    except ValueError:
        return max_days is None
    if cdt.tzinfo is None:
        cdt = cdt.replace(tzinfo=timezone.utc)
    lead = (cdt - datetime.now(timezone.utc)).total_seconds() / 86400.0
    if min_days is not None and lead < min_days:
        return False
    if max_days is not None and lead > max_days:
        return False
    return True


def _primary_outcome(options: List[Dict[str, Any]]) -> tuple[str, Optional[float]]:
    """Prefer a 'Yes' outcome, else the highest-probability option."""
    for opt in options:
        if str(opt.get("label", "")).strip().lower() == "yes":
            return opt["label"], opt.get("probability")
    priced = [o for o in options if o.get("probability") is not None]
    if priced:
        top = max(priced, key=lambda o: o["probability"])
        return top["label"], top["probability"]
    return (options[0]["label"], options[0].get("probability")) if options else ("", None)


def _polymarket_fee(market: Dict[str, Any]) -> Optional[float]:
    """The market's own taker rate: 0 when it charges none, None when the venue does not say."""
    if market.get("feesEnabled") is False:
        return 0.0
    schedule = market.get("feeSchedule")
    return _to_float(schedule.get("rate")) if isinstance(schedule, dict) else None


def _polymarket_quote(market: Dict[str, Any]) -> Dict[str, Any]:
    labels = _as_list(market.get("outcomes"))
    prices = [_to_float(p) for p in _as_list(market.get("outcomePrices"))]
    options = [
        {"label": str(label), "probability": prices[i] if i < len(prices) else None}
        for i, label in enumerate(labels)
    ]
    outcome, probability = _primary_outcome(options)
    # The YES-outcome CLOB token id -- what /market/batch needs to fetch order
    # book depth / price history for this market from marketd. Only set for a
    # clean binary Yes/No market (matches services/marketd/polymarket.go's
    # normalizePolymarket, which is equally conservative).
    token_ids = _as_list(market.get("clobTokenIds"))
    token_id = None
    for i, label in enumerate(labels):
        if str(label).strip().lower() == "yes" and i < len(token_ids):
            token_id = str(token_ids[i]).strip() or None
            break
    slug = market.get("slug") or ""
    events = market.get("events") or []
    event = events[0] if events and isinstance(events[0], dict) else {}
    event_metadata = event.get("eventMetadata") or {}
    description = (
        event_metadata.get("context_description")
        or event.get("description")
        or market.get("description")
        or ""
    ).strip() or None
    event_sources = [
        str(event.get("resolutionSource") or "").strip()
        for event in events
        if isinstance(event, dict) and event.get("resolutionSource")
    ]
    return {
        "platform": "Polymarket",
        "market_id": str(market.get("id") or "").strip() or None,
        "question": market.get("question") or market.get("title") or "",
        "market_url": f"https://polymarket.com/market/{slug}" if slug else "",
        "ident": slug,
        "outcome": outcome,
        "probability": probability,
        "outcomes": options,
        "close_time": market.get("endDate") or market.get("endDateIso"),
        "created_time": market.get("startDate") or market.get("createdAt"),
        "description": description,
        "resolution_criteria": _polymarket_rules(market),
        "volume": _to_float(market.get("volume24hr") or market.get("volume")),
        "liquidity": _to_float(market.get("liquidity") or market.get("liquidityNum")),
        "price_change_24h": _to_float(
            market.get("oneDayPriceChange")
            or market.get("priceChange24hr")
            or market.get("priceChange24h")
        ),
        "yes_bid": _to_float(market.get("bestBid")),
        "yes_ask": _to_float(market.get("bestAsk")),
        "last_trade_price": _to_float(market.get("lastTradePrice") or market.get("last_trade_price")),
        "price_change_7d": _to_float(market.get("oneWeekPriceChange") or market.get("weekPriceChange")),
        "resolution_source": (
            market.get("resolverUrl")
            or market.get("resolutionSource")
            or (event_sources[0] if event_sources else "")
            or ""
        ).strip() or None,
        "venue_news_articles": _venue_news_articles(market, "Polymarket"),
        "category": market.get("category"),
        "token_id": token_id,
        # The taker's fee is rate x p x (1 - p) a share, set by the venue for each market.
        "fee_rate": _polymarket_fee(market),
        # A market that has closed has an empty book: its bid and ask are not prices.
        "trading": not bool(market.get("closed")),
    }


def resolve_polymarket(slug: str) -> Optional[int]:
    """Return 1/0 if a binary Polymarket market has resolved YES/NO, else None.

    A market is resolved when ``closed`` and ``umaResolutionStatus == resolved``;
    the winning outcome's ``outcomePrices`` entry settles to ~1. Used by the live
    track record to score a forecast once its market resolves.
    """
    if not slug:
        return None
    # The Gamma /markets endpoint excludes closed markets by default, so a plain
    # slug lookup returns nothing once a market resolves — which silently blocked
    # all resolution. closed=true is required to see a settled market.
    data = _get_json(POLYMARKET_GAMMA_URL, params={"slug": slug, "closed": "true"})
    if isinstance(data, list):
        market = data[0] if data else None
    elif isinstance(data, dict):
        market = data
    else:
        market = None
    if not market:
        return None
    closed = bool(market.get("closed"))
    status = str(market.get("umaResolutionStatus") or "").strip().lower()
    if not (closed and status == "resolved"):
        return None
    labels = _as_list(market.get("outcomes"))
    prices = [_to_float(p) for p in _as_list(market.get("outcomePrices"))]
    for i, label in enumerate(labels):
        if str(label).strip().lower() == "yes" and i < len(prices) and prices[i] is not None:
            # A market resolved 50-50 answered neither way: it is not scored (about 3 in 10,000).
            return 1 if prices[i] >= 0.95 else 0 if prices[i] <= 0.05 else None
    return None


def _closed_polymarket(slug: str) -> Optional[Dict[str, Any]]:
    """The raw Gamma record of a closed Polymarket market (a plain lookup leaves closed ones out)."""
    data = _get_json(POLYMARKET_GAMMA_URL, params={"slug": slug, "closed": "true"})
    market = (data[0] if data else None) if isinstance(data, list) else data
    return market if isinstance(market, dict) and market.get("closed") else None


def fetch_closed_polymarket(slug: str) -> Dict[str, Any]:
    """The last quote of a Polymarket market that has closed."""
    market = _closed_polymarket(slug) if slug else None
    if not market:
        raise MarketDataError("Polymarket market not found.")
    return _polymarket_quote(market)


def polymarket_payout(slug: str) -> Optional[float]:
    """What a Yes share of a resolved binary Polymarket market pays (1, 0, or 0.5 for a tie), else None."""
    market = _closed_polymarket(slug) if slug else None
    if not market or str(market.get("umaResolutionStatus") or "").strip().lower() != "resolved":
        return None
    prices = [_to_float(p) for p in _as_list(market.get("outcomePrices"))]
    for i, label in enumerate(_as_list(market.get("outcomes"))):
        if str(label).strip().lower() == "yes" and i < len(prices) and prices[i] is not None:
            return next((paid for paid in (0.0, 0.5, 1.0) if abs(prices[i] - paid) <= 0.01), None)
    return None


def resolve_kalshi(ticker: str) -> Optional[int]:
    """Return 1/0 if a Kalshi market has settled YES/NO, else None.

    A settled market has ``status`` in {settled, finalized} and ``result`` in
    {yes, no}.
    """
    if not ticker:
        return None
    ticker = ticker.strip()
    # Normalise a "series/ticker" ident produced by an older ident_from_url
    # that did not strip the series-ticker prefix from Kalshi two-level web
    # URLs. This must run BEFORE _kalshi_market_detail, which percent-encodes
    # the whole ticker (safe="") and would turn a surviving "/" into "%2F".
    if "/" in ticker:
        ticker = ticker.rsplit("/", 1)[-1]
    data = _kalshi_market_detail(ticker.upper())
    market = data.get("market") if isinstance(data, dict) else None
    if not market:
        return None
    status = str(market.get("status") or "").strip().lower()
    result = str(market.get("result") or "").strip().lower()
    if status in ("settled", "finalized") and result in ("yes", "no"):
        return 1 if result == "yes" else 0
    return None


def fetch_polymarket(slug: Optional[str] = None, market_id: Optional[str] = None) -> Dict[str, Any]:
    """Fetch a Polymarket market by slug or numeric id via the Gamma API."""
    if not slug and not market_id:
        raise MarketDataError("Provide a Polymarket market slug or id.")
    params: Dict[str, Any] = {}
    if slug:
        params["slug"] = slug
    if market_id:
        params["id"] = market_id
    data = _get_json(POLYMARKET_GAMMA_URL, params=params)
    if isinstance(data, list):
        market = data[0] if data else None
    elif isinstance(data, dict):
        market = data
    else:
        market = None
    if not market:
        if slug and not market_id:
            # polymarket.com/event/... links name an event, not one market.
            return _fetch_polymarket_event(slug)
        raise MarketDataError("Polymarket market not found.")
    return _polymarket_quote(market)


def _fetch_polymarket_event(slug: str) -> Dict[str, Any]:
    """Quote one market of a Polymarket event.

    An event holds one market per outcome (each candidate, or win/draw/win).
    As for Kalshi events, the description lists every open outcome's price,
    `event_options` lists them for a forecast per option, and a closed event
    says how it resolved.
    """
    data = _get_json(POLYMARKET_EVENTS_URL, params={"slug": slug})
    event = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
    # _polymarket_quote reads the description and resolution source from the
    # market's parent event, which nested markets don't carry.
    parent = {k: v for k, v in event.items() if k != "markets"}
    quoted = [
        (m, _polymarket_quote({**m, "events": [parent]}))
        for m in event.get("markets") or [] if isinstance(m, dict)
    ]
    if not quoted:
        raise MarketDataError("Polymarket market not found.")

    def label(m: Dict[str, Any], q: Dict[str, Any]) -> str:
        return str(m.get("groupItemTitle") or q["question"])

    # Inactive markets are placeholders for candidates not yet listed.
    ranked = sorted(
        ((q["probability"], m, q) for m, q in quoted
         if m.get("active") and not m.get("closed") and q["probability"] is not None),
        key=lambda r: r[0], reverse=True,
    )
    closed_note = None
    if not ranked:
        won = [label(m, q) for m, q in quoted if (q["probability"] or 0) >= 0.99]
        closed_note = f'The linked event "{event.get("title") or slug}" has closed.'
        if won:
            closed_note += f" Resolved Yes: {', '.join(won)}."
        ranked = [max(((q["probability"] or 0, m, q) for m, q in quoted), key=lambda r: r[0])]
    if event.get("negRisk") is False:
        # Independent markets (each state in a map): the most contested one
        # is the informative forecast, not one already priced at 99%.
        result = min(ranked, key=lambda r: abs(r[0] - 0.5))[2]
    else:
        result = ranked[0][2]
    if closed_note is None and len(ranked) > 1:
        result["event_title"] = str(event.get("title") or slug)
        result["event_exclusive"] = event.get("negRisk") if isinstance(event.get("negRisk"), bool) else None
        result["event_options"] = [
            {"label": label(m, q), "question": q["question"], "probability": p, "quoted": q is result}
            for p, m, q in ranked
        ]
    field = "; ".join(f"{label(m, q)} {p:.0%}" for p, m, q in ranked[:40]) if len(ranked) > 1 else ""
    parts = [closed_note, result.get("description"), field and f"Outcomes in this event (market price): {field}"]
    parts = [part.strip() for part in parts if part and part.strip()]
    if parts:
        result["description"] = " ".join(p if p[-1] in ".?!" else f"{p}." for p in parts)
    return result


_CATEGORY_KEYWORDS = {
    "Politics": ["election", "president", "senate", "congress", "trump", "biden",
                 "vote", "governor", "parliament", "prime minister", "government",
                 "shutdown", "poll", "democrat", "republican", "mayor", "cabinet"],
    "Crypto": ["bitcoin", "btc", "ethereum", " eth ", "crypto", "solana",
               "dogecoin", "token", "blockchain", "coinbase", "stablecoin"],
    "Sports": ["nfl", "nba", "mlb", "nhl", "soccer", "football", "basketball",
               "world cup", "super bowl", "premier league", "champion", "playoff",
               "tournament", " vs ", "ufc", "formula 1", " f1 ", "golf", "tennis",
               "olympic", "world series", "spread", "ballon", "coach", "cfb",
               "ncaa", "uefa", "fc ", "league"],
    "Economics": ["fed", "interest rate", "inflation", "gdp", "jobs report",
                  "recession", "cpi", "unemployment", "economy", "jobless", "rate cut"],
    "Entertainment": ["movie", "film", "oscar", "album", "song", "box office",
                      "grammy", "emmy", "netflix", "celebrity", "tv show", "season",
                      "rotten tomatoes", "spotify", "billboard"],
    "Tech": ["openai", "tesla", "apple", "google", "nvidia", "chip", "gpt",
             "spacex", "artificial intelligence", "iphone", "software", "startup"],
    "World": ["ukraine", "russia", "china", "israel", "gaza", "war", "nuclear",
              "climate", "nato", "united nations", "summit", "ceasefire"],
}


def _market_category(question: Optional[str], raw: Optional[str] = None) -> str:
    """Normalise a market into a browse category. Uses keyword heuristics on the
    question (works for Polymarket, whose listing has no category), then falls
    back to the venue's own category (Kalshi provides one)."""
    q = (question or "").lower()
    for category, keywords in _CATEGORY_KEYWORDS.items():
        if any(k in q for k in keywords):
            return category
    return str(raw) if raw else "Other"


def list_polymarket(limit: int = 5, query: Optional[str] = None,
                    min_close_days: Optional[float] = None,
                    max_close_days: Optional[float] = None,
                    contested_only: bool = True,
                    category: Optional[str] = None) -> List[Dict[str, Any]]:
    """List liquid, contested binary Polymarket markets (for the edge scan).

    Pulls high-volume markets, then keeps binary Yes/No markets priced in the
    mid-range so the scan focuses on genuinely contested questions. When
    ``query`` is given, only markets whose question contains that keyword are
    kept. ``category`` filters by the market's category (substring, case-
    insensitive). ``min_close_days``/``max_close_days`` optionally restrict to a
    resolution-horizon window (used by the live track record).
    """
    limit = max(1, min(int(limit), 200))
    want = (query or "").strip().lower()
    cat = (category or "").strip().lower()
    # Search deeper when filtering, since matches may not be top-volume.
    deeper = bool(want or cat or min_close_days is not None or max_close_days is not None)
    candidate_cap = min(500, limit * (60 if deeper else 10))
    params: Dict[str, Any] = {
        "active": "true",
        "closed": "false",
        "limit": candidate_cap,
        "order": "volume24hr",
        "ascending": "false",
    }
    if cat in ("sports", "sport"):
        params["tag_id"] = "1"
    data = _get_json(
        POLYMARKET_GAMMA_URL,
        params=params,
    )
    quotes: List[Dict[str, Any]] = []
    for market in data if isinstance(data, list) else []:
        quote = _polymarket_quote(market)
        labels = {str(o["label"]).strip().lower() for o in quote["outcomes"]}
        prob = quote["probability"]
        if prob is None or labels != {"yes", "no"}:
            continue
        if contested_only and not (_SCAN_MIN_PRICE <= prob <= _SCAN_MAX_PRICE):
            continue
        if want and want not in (quote["question"] or "").lower():
            continue
        raw_cat = quote.get("category")
        if cat in ("sports", "sport") and not raw_cat:
            raw_cat = "Sports"
        quote["category"] = _market_category(quote["question"], raw_cat)
        if cat and cat not in quote["category"].lower():
            continue
        if not _within_close_window(quote.get("close_time"), min_close_days, max_close_days):
            continue
        quotes.append(quote)
        if len(quotes) >= limit:
            break
    return quotes


def clean_market_url(url: Optional[str], platform: Optional[str] = None) -> str:
    """Normalize and fix market URLs for Polymarket and Kalshi.

    - For Polymarket: replaces /event/<slug> with /market/<slug> so binary market links
      redirect cleanly to the active market page instead of 404ing.
    - For Kalshi: routes to /markets/<series_ticker> by extracting root series ticker.
    """
    if not url:
        return ""
    cleaned = str(url).strip()
    plat = (platform or "").strip().lower()
    if "polymarket.com" in cleaned or plat == "polymarket":
        if "/event/" in cleaned:
            cleaned = cleaned.replace("/event/", "/market/")
        return cleaned
    if "kalshi.com" in cleaned or plat == "kalshi":
        if "/markets/" in cleaned:
            parts = cleaned.split("/markets/", 1)
            target = parts[1].split("/")[0].split("?")[0].split("#")[0]
            series = target.split("-")[0].lower()
            return f"{parts[0]}/markets/{series}"
        return cleaned
    return cleaned


def _kalshi_series_ticker(market: Dict[str, Any], event: Optional[Dict[str, Any]] = None) -> str:
    """The series ticker — the root of a Kalshi web market URL.

    Kalshi web pages live at ``/markets/<series_ticker>`` (lowercase), NOT at the
    raw event ticker (which carries a date suffix and 404s). Prefer the explicit
    ``series_ticker``; else strip the event ticker's trailing segments to reach
    the root series ticker; else fall back to the market ticker's first segment.
    """
    event = event or {}
    series = (market.get("series_ticker") or event.get("series_ticker") or "").strip()
    if not series:
        event_ticker = (market.get("event_ticker") or event.get("ticker") or "").strip()
        base = event_ticker or (market.get("ticker") or "").strip()
        series = base.split("-")[0] if "-" in base else base
    return series.lower()


def _kalshi_quote(
    market: Dict[str, Any],
    event: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    events = market.get("events") or []
    event = event or (
        events[0] if events and isinstance(events[0], dict) else {}
    )
    ticker = (market.get("ticker") or "").strip().upper()
    # The raw series ticker -- what /market/batch needs to fetch candlesticks
    # for this market from marketd (which requires both series_ticker and
    # ticker). Distinct from _kalshi_series_ticker() below, which lowercases
    # and falls back to a derived value for building a *display* URL; the
    # candlesticks API needs the exact, canonically-cased value or nothing.
    series_ticker = (market.get("series_ticker") or event.get("series_ticker") or "").strip() or None
    # Kalshi prices are in the *_dollars fields (0..1). Use the current
    # actionable book midpoint before last trade: a thin contract's last print
    # can be days old and create a fake council-vs-crowd discrepancy even though
    # today's bid/ask agrees with the council.
    last = _to_float(market.get("last_price_dollars"))
    yes_bid = _to_float(market.get("yes_bid_dollars"))
    yes_ask = _to_float(market.get("yes_ask_dollars"))
    valid_book = (
        yes_bid is not None
        and yes_ask is not None
        and 0.0 <= yes_bid <= yes_ask <= 1.0
        and (yes_bid > 0.0 or yes_ask < 1.0)
    )
    if valid_book:
        probability = (yes_bid + yes_ask) / 2.0
    elif last is not None and 0.0 < last < 1.0:
        probability = last
    elif yes_bid is not None and yes_bid > 0.0:
        probability = yes_bid
    else:
        probability = None
    probability = round(probability, 4) if probability is not None else None
    no_probability = round(1.0 - probability, 4) if probability is not None else None
    settlement_sources = [
        source for source in (event.get("settlement_sources") or [])
        if isinstance(source, dict)
    ]
    source_labels = [
        " — ".join(
            value for value in (
                str(source.get("name") or "").strip(),
                str(source.get("url") or "").strip(),
            )
            if value
        )
        for source in settlement_sources
    ]
    return {
        "platform": "Kalshi",
        "question": market.get("title") or market.get("yes_sub_title") or market.get("subtitle") or ticker,
        "market_url": (lambda s: f"https://kalshi.com/markets/{s}" if s else "")(
            _kalshi_series_ticker(market, event)),
        "ident": ticker,
        "outcome": "Yes",
        "probability": probability,
        "outcomes": [
            {"label": "Yes", "probability": probability},
            {"label": "No", "probability": no_probability},
        ],
        "close_time": market.get("close_time"),
        "created_time": market.get("created_time") or market.get("open_time"),
        "description": (event.get("sub_title") or "").strip() or None,
        "volume": _to_float(market.get("volume_24h_fp") or market.get("volume")),
        "liquidity": _to_float(market.get("open_interest") or market.get("liquidity")),
        "price_change_24h": _to_float(
            market.get("price_change_24h")
            or market.get("last_price_change_dollars")
            or market.get("change_dollars")
        ),
        "yes_bid": yes_bid,
        "yes_ask": yes_ask,
        # Kalshi quotes the NO side directly, but these were never stored, so
        # MarketQuote fell through to deriving no_ask as 1 - yes_bid. That
        # derivation cannot distinguish "nobody is bidding YES" from a stale
        # or placeholder 0.0, and it is what every marketability check and
        # every NO-side close price is computed from. Use the venue's own
        # numbers and keep the derivation only as the fallback it was meant
        # to be.
        "no_bid": _to_float(market.get("no_bid_dollars")),
        "no_ask": _to_float(market.get("no_ask_dollars")),
        "last_trade_price": last if last is not None else None,
        "price_change_7d": None,  # not in Kalshi API
        "resolution_source": "; ".join(source_labels) or "Kalshi",
        # Keep the venue's structured source objects as well as the readable
        # summary above.  Weather-contract provenance must be derived from
        # the actual contract payload, never guessed from a city or ticker.
        "settlement_sources": settlement_sources,
        "resolution_criteria": " ".join(filter(None, [
            (market.get("rules_primary") or "").strip(),
            (market.get("rules_secondary") or "").strip(),
        ])) or None,
        "venue_news_articles": _venue_news_articles(market, "Kalshi"),
        "no_sub_title": (market.get("no_sub_title") or "").strip() or None,
        "expected_expiration_time": market.get("expected_expiration_time"),
        "floor_strike": market.get("floor_strike"),
        "cap_strike": market.get("cap_strike"),
        "category": None,  # set from the event in list_kalshi
        "series_ticker": series_ticker,
        # A market that has closed has an empty book (bid 0, ask 1), which is not a price.
        "trading": str(market.get("status") or "active").strip().lower() in ("active", "open"),
    }


def _kalshi_market_detail(ticker: str) -> Dict[str, Any]:
    ticker = quote(ticker, safe="")
    try:
        return _get_json(f"{KALSHI_API_URL}/{ticker}")
    except MarketDataNotFound:
        return _get_json(f"{KALSHI_API_URL.rsplit('/markets', 1)[0]}/historical/markets/{ticker}")


def fetch_kalshi_result(ticker: str) -> Optional[str]:
    """"yes" or "no" once a Kalshi market has settled, else None."""
    market = (_kalshi_market_detail(ticker.strip().upper()) or {}).get("market") or {}
    result = str(market.get("result") or "").strip().lower()
    settled = str(market.get("status") or "").strip().lower() in ("settled", "finalized")
    return result if settled and result in ("yes", "no") else None


def fetch_kalshi(ticker: str) -> Dict[str, Any]:
    """Fetch a Kalshi market by ticker via the public trade API v2."""
    if not ticker:
        raise MarketDataError("Provide a Kalshi market ticker.")
    ticker = ticker.strip()
    # Normalise a "series/ticker" ident produced by an older ident_from_url
    # that did not strip the series-ticker prefix from Kalshi two-level web
    # URLs. This must run BEFORE _kalshi_market_detail, which percent-encodes
    # the whole ticker (safe="") and would turn a surviving "/" into "%2F".
    if "/" in ticker:
        ticker = ticker.rsplit("/", 1)[-1]
    ticker = ticker.upper()
    try:
        data = _kalshi_market_detail(ticker)
    except MarketDataNotFound:
        # Kalshi web links name an event or a whole series, not one contract.
        return _fetch_kalshi_event(ticker)
    market = data.get("market") if isinstance(data, dict) else None
    if not market:
        raise MarketDataError("Kalshi market not found.")
    event_ticker = str(market.get("event_ticker") or "").strip()
    if event_ticker:
        try:
            event_data = _get_json(f"{KALSHI_EVENTS_URL}/{event_ticker}")
            event = event_data.get("event") if isinstance(event_data, dict) else None
            if isinstance(event, dict):
                market = {**market, "events": [event]}
        except MarketDataError:
            # The market detail still contains the canonical contract rules.
            # Event-level article enrichment is best effort.
            pass
    quote = _kalshi_quote(market)
    event = (market.get("events") or [{}])[0]
    event_category = event.get("category") if isinstance(event, dict) else None
    quote["category"] = _market_category(quote.get("question"), event_category)
    result = str(market.get("result") or "").strip().lower()
    if str(market.get("status") or "").strip().lower() in ("settled", "finalized") and result in ("yes", "no"):
        # The last price of a settled contract reads like a live forecast.
        quote["description"] = " ".join(filter(None, [
            f"This market has closed and settled {result.capitalize()}.", quote.get("description"),
        ]))
    return quote


def _kalshi_series_open_event(series_ticker: str) -> Optional[Dict[str, Any]]:
    """The soonest-closing open event of a series, if it has one."""
    data = _get_json(KALSHI_EVENTS_URL, params={
        "series_ticker": series_ticker, "status": "open", "with_nested_markets": "true", "limit": 200,
    })
    events = [e for e in (data.get("events") or [] if isinstance(data, dict) else []) if e.get("markets")]
    if not events:
        return None
    return min(events, key=lambda e: min(str(m.get("close_time") or "9999") for m in e["markets"]))


def _kalshi_event(ticker: str) -> Dict[str, Any]:
    """The event `ticker` names, else the soonest-closing open event of the series it names."""
    try:
        data = _get_json(f"{KALSHI_EVENTS_URL}/{quote(ticker, safe='')}", params={"with_nested_markets": "true"})
        event = data.get("event") if isinstance(data, dict) else None
        if isinstance(event, dict) and event.get("markets"):
            return event
    except MarketDataNotFound:
        pass
    event = _kalshi_series_open_event(ticker)
    if event is None:
        raise MarketDataNotFound("Kalshi market not found.")
    return event


def _kalshi_open_markets(event: Dict[str, Any]) -> List[tuple]:
    """(price, market) for the event's tradable non-parlay markets, highest price first."""
    ranked: List[tuple] = []
    for market in event.get("markets") or []:
        market_status = str(market.get("status") or "").strip().lower()
        if market.get("mve_collection_ticker") or (market_status and market_status not in {"active", "open", "trading"}):
            continue
        prob = _kalshi_quote(market, event)["probability"]
        ranked.append((prob if prob is not None else -1.0, market))
    return sorted(ranked, key=lambda r: r[0], reverse=True)


def _kalshi_settled_note(event: Dict[str, Any], ticker: str) -> str:
    settled: Dict[str, List[str]] = {"yes": [], "no": []}
    for market in event.get("markets") or []:
        result = str(market.get("result") or "").strip().lower()
        if result in settled:
            settled[result].append(str(market.get("yes_sub_title") or market.get("ticker")))
    outcome = " ".join(f"Settled {r.capitalize()}: {', '.join(names)}." for r, names in settled.items() if names)
    return f'The linked event "{event.get("title") or ticker}" has closed. {outcome}'.strip()


def _fetch_kalshi_event(ticker: str) -> Dict[str, Any]:
    """Quote one open market of an event (or series) ticker.

    A multi-outcome event lists every outcome's price in the description, so a
    forecast made from one contract still sees the whole field, and in
    `event_options` for a forecast per option. A closed event
    (yesterday's weather, a finished game) says how it settled, then quotes the
    series' current event when there is one.
    """
    event = _kalshi_event(ticker)
    ranked = _kalshi_open_markets(event)
    closed_note = replaced_title = None
    if not ranked:
        closed_note = _kalshi_settled_note(event, ticker)
        series = str(event.get("series_ticker") or "").strip()
        current = _kalshi_series_open_event(series) if series else None
        if current is not None:
            replaced_title = event.get("title") or ticker
            event, ranked = current, _kalshi_open_markets(current)
            closed_note += f' The market below is from the series\' current event, "{current.get("title")}".'
        elif event.get("markets"):
            ranked = [(-1.0, min(event["markets"], key=lambda m: str(m.get("result") or "").lower() != "yes"))]
    if not ranked:
        raise MarketDataNotFound("Kalshi market not found.")
    if event.get("mutually_exclusive") is False:
        # Independent contracts (rain in each city): the most contested one is
        # the informative forecast, not one already priced at 99%.
        leader = min(ranked, key=lambda r: abs(r[0] - 0.5))[1]
    else:
        leader = ranked[0][1]
    result = fetch_kalshi(leader["ticker"])
    options = [
        {"label": str(m.get("yes_sub_title") or m.get("ticker")), "question": str(m.get("title") or ""),
         "probability": p, "quoted": m is leader, "ticker": m.get("ticker")}
        for p, m in ranked if p >= 0
    ]
    if len(options) > 1:
        result["event_title"] = str(event.get("title") or ticker)
        exclusive = event.get("mutually_exclusive")
        result["event_exclusive"] = exclusive if isinstance(exclusive, bool) else None
        result["event_options"] = options
    field = "; ".join(
        f"{m.get('yes_sub_title') or m.get('ticker')} {p:.0%}" for p, m in ranked[:40] if p >= 0
    ) if len(ranked) > 1 else ""
    parts = [closed_note, result.get("description"), field and f"Outcomes in this event (market price): {field}"]
    parts = [part.strip().rstrip(".") for part in parts if part and part.strip()]
    if parts:
        result["description"] = ". ".join(parts) + "."
    if replaced_title:
        result["replaced_closed_event"] = replaced_title
    return result


def list_kalshi(limit: int = 5, query: Optional[str] = None,
                min_close_days: Optional[float] = None,
                max_close_days: Optional[float] = None,
                contested_only: bool = True,
                category: Optional[str] = None,
                paginate: bool = False,
                series_ticker: Optional[str] = None) -> List[Dict[str, Any]]:
    """List open, priced Kalshi markets via the ``/events`` endpoint.

    The flat ``/markets?status=open`` listing is saturated by auto-generated
    multi-leg "MVE" parlay markets, so we pull real markets grouped under events
    instead, skip MVE legs, and build a readable question from the event title
    (plus the candidate sub-title for multi-outcome events). ``query`` filters by
    keyword; ``min_close_days``/``max_close_days`` restrict the resolution
    horizon. Results are sorted soonest-resolving first.
    Set ``paginate=True`` to follow cursors up to 1000 events (used by the tick).
    ``series_ticker`` directly filters Kalshi events by their parent series.
    """
    limit = max(1, min(int(limit), 200))
    want = (query or "").strip().lower()
    cat = (category or "").strip().lower()
    events: List[Dict[str, Any]] = []
    cursor: Optional[str] = None
    while len(events) < (1000 if paginate else 200):
        params: Dict[str, Any] = {
            "status": "open", "with_nested_markets": "true", "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        if series_ticker:
            params["series_ticker"] = series_ticker
        data = _get_json(KALSHI_EVENTS_URL, params=params)
        if not isinstance(data, dict):
            break
        page = data.get("events") or []
        events.extend(page)
        cursor = data.get("cursor")
        if not paginate or not cursor or len(page) < 200:
            break
    quotes: List[Dict[str, Any]] = []
    for event in events:
        title = event.get("title") or ""
        event_category = event.get("category")
        for market in event.get("markets", []) or []:
            if market.get("mve_collection_ticker"):
                continue  # skip multi-leg parlay markets
            market_status = str(market.get("status") or "").strip().lower()
            if market_status and market_status not in {"active", "open", "trading"}:
                continue
            quote = _kalshi_quote(market, event)
            prob = quote["probability"]
            if prob is None:
                continue
            if contested_only and not (_SCAN_MIN_PRICE <= prob <= _SCAN_MAX_PRICE):
                continue
            sub = (market.get("yes_sub_title") or "").strip()
            question = f"{title} — {sub}" if (sub and sub.lower() not in title.lower()) else (title or quote["question"])
            quote["question"] = question
            quote["category"] = _market_category(question, event_category)
            if want and want not in question.lower():
                continue
            if cat and cat not in quote["category"].lower():
                continue
            if not _within_close_window(quote.get("close_time"), min_close_days, max_close_days):
                continue
            quotes.append(quote)
    # Prefer soonest-resolving so the track record accrues scored outcomes sooner.
    quotes.sort(key=lambda q: q.get("close_time") or "9999")
    return quotes[:limit]


def fetch_kalshi_exchange_status() -> Dict[str, Any]:
    """Fetch live exchange status from Kalshi API (/exchange/status)."""
    data = _get_json(KALSHI_EXCHANGE_STATUS_URL)
    if not isinstance(data, dict) or any(not isinstance(data.get(key), bool) for key in ("exchange_active", "trading_active")):
        raise MarketDataError("Invalid Kalshi exchange status response")
    return data


def fetch_kalshi_exchange_schedule() -> Dict[str, Any]:
    """Fetch trading schedule and maintenance windows from Kalshi API (/exchange/schedule)."""
    data = _get_json(KALSHI_EXCHANGE_SCHEDULE_URL)
    return data if isinstance(data, dict) else {"schedule": []}


def fetch_kalshi_orderbook(ticker: str) -> Dict[str, Any]:
    """Fetch live orderbook depth for a Kalshi market ticker."""
    url = f"https://api.elections.kalshi.com/trade-api/v2/markets/{ticker}/orderbook"
    data = _get_json(url)
    if isinstance(data, dict) and "orderbook" in data:
        return data["orderbook"]
    return data if isinstance(data, dict) else {}


def fetch_polymarket_tags(limit: int = POLYMARKET_TAGS_PAGE_LIMIT) -> List[Dict[str, Any]]:
    """Fetch one page of categories/tags from Polymarket Gamma API.

    The page size is sent explicitly rather than left to the upstream default.
    That default is 50 and is not part of any published contract, so leaving it
    implicit makes the size of every response ours to discover rather than ours
    to choose. Gamma caps the page at 100 and ignores anything larger.
    """
    data = _get_json(POLYMARKET_TAGS_URL, params={"limit": limit})
    return _object_rows(data, "tags")


def fetch_polymarket_orderbook(token_id: str) -> Dict[str, Any]:
    """Fetch live CLOB orderbook for a Polymarket token ID."""
    data = _get_json(POLYMARKET_CLOB_BOOK_URL, params={"token_id": token_id})
    return data if isinstance(data, dict) else {}


def fetch_twin_market_payload(
    platform: str, identifier: str
) -> tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Fetch only the raw market and exact outcome books required by the twin.

    The caller normalizes and rejects incomplete data in ``twin.market``. This
    intentionally does not broaden the public endpoint inventory or derive an
    executable price from display-market data.
    """
    venue = market_platform(platform, identifier)
    market_id = str(identifier or "").strip()
    if not market_id:
        raise MarketDataInputError("market identifier is required")
    if venue == "kalshi":
        data = _kalshi_market_detail(market_id.upper())
        market = data.get("market") if isinstance(data, dict) else None
        if not isinstance(market, dict):
            raise MarketDataNotFound("Kalshi market not found")
        return market, {}
    data = _get_json(POLYMARKET_GAMMA_URL, params={"id": market_id})
    market = data[0] if isinstance(data, list) and data else data if isinstance(data, dict) else None
    if not isinstance(market, dict):
        raise MarketDataNotFound("Polymarket market not found")
    token_ids = [str(token).strip() for token in _as_list(market.get("clobTokenIds")) if str(token).strip()]
    return market, {token_id: fetch_polymarket_orderbook(token_id) for token_id in token_ids}


def fetch_polymarket_price_history(market: str, interval: str = "1d") -> List[Dict[str, Any]]:
    """Fetch historical prices for a Polymarket market condition or token."""
    data = _get_json(POLYMARKET_HISTORY_URL, params={"market": market, "interval": interval})
    return _object_rows(data.get("history") if isinstance(data, dict) else None, "price history")


def fetch_kalshi_candlesticks(
    ticker: str, series_ticker: str = "", *, start_ts: Optional[int] = None,
    end_ts: Optional[int] = None, period_interval: int = 60,
) -> List[Dict[str, Any]]:
    """Fetch historical OHLC candlesticks for a Kalshi market ticker."""
    s_ticker = series_ticker or ticker.split("-")[0]
    end_ts = int(datetime.now(timezone.utc).timestamp()) if end_ts is None else end_ts
    start_ts = end_ts - 86400 if start_ts is None else start_ts
    if not ticker or start_ts < 0 or start_ts >= end_ts or period_interval not in (1, 60, 1440):
        raise MarketDataInputError("Provide a ticker, start_ts < end_ts, and period_interval of 1, 60, or 1440")
    url = f"https://api.elections.kalshi.com/trade-api/v2/series/{quote(s_ticker, safe='')}/markets/{quote(ticker, safe='')}/candlesticks"
    params = {"start_ts": start_ts, "end_ts": end_ts, "period_interval": period_interval}
    try:
        data = _get_json(url, params=params)
    except MarketDataNotFound:
        data = None
    if data is not None and not isinstance(data, dict):
        raise MarketDataError("Invalid candlesticks response: expected an object")
    rows = _object_rows(data.get("candlesticks"), "candlesticks") if isinstance(data, dict) else None
    if rows:
        return rows
    historical_url = f"{KALSHI_API_URL.rsplit('/markets', 1)[0]}/historical/markets/{quote(ticker, safe='')}/candlesticks"
    try:
        archived = _get_json(historical_url, params=params)
    except MarketDataNotFound:
        if rows is not None:
            return rows
        raise
    return _object_rows(archived.get("candlesticks") if isinstance(archived, dict) else None, "historical candlesticks")


def fetch_kalshi_live_data(event_ticker: str = "", data_type: str = "", *, milestone_id: str = "") -> Dict[str, Any]:
    """Read event charts or milestone feeds; game_stats requires a milestone ID."""
    if milestone_id:
        path = f"milestone/{quote(milestone_id, safe='')}"
        if data_type == "game_stats":
            path += "/game_stats"
        elif data_type:
            path = f"{quote(data_type, safe='')}/{path}"
    elif event_ticker and not data_type:
        path = f"events/{quote(event_ticker, safe='')}"
    else:
        raise MarketDataInputError("Provide event_ticker, or milestone_id for typed/game_stats feeds")
    data = _get_json(f"{KALSHI_LIVE_DATA_URL}/{path}")
    if not isinstance(data, dict):
        raise MarketDataError("Invalid Kalshi live data response")
    return data


@tracer.start_as_current_span("market_data.polymarket_teams")
def fetch_polymarket_teams() -> List[Dict[str, Any]]:
    """Fetch teams rather than the distinct sports/league catalog."""
    return _object_rows(_get_json("https://gamma-api.polymarket.com/teams"), "teams")


def fetch_polymarket_sports() -> List[Dict[str, Any]]:
    """Fetch active sports leagues and market types from Polymarket Gamma API."""
    data = _get_json(POLYMARKET_SPORTS_URL)
    return _object_rows(data, "sports")


def fetch_polymarket_comments(market_id: str = "", parent_entity_type: str = "Market") -> List[Dict[str, Any]]:
    """Fetch event discussion for a market, or an explicitly selected event/series."""
    if parent_entity_type not in ("Market", "Event", "Series"):
        raise MarketDataInputError("parent_entity_type must be Market, Event, or Series")
    parent_id = market_id
    if market_id and parent_entity_type == "Market":
        # Gamma's spec lists a market parent, but the live comments endpoint only
        # accepts Event/Series/PerpsAsset. Market discussion belongs to its event.
        markets = _object_rows(_get_json(POLYMARKET_GAMMA_URL, params={"id": market_id}), "markets")
        matching = [m for m in markets if str(m.get("id")) == str(market_id)]
        events = matching[0].get("events", []) if matching else []
        if not events or not isinstance(events[0], dict) or events[0].get("id") is None:
            raise MarketDataInputError("No parent event found for this Polymarket market")
        parent_entity_type = "Event"
        parent_id = str(events[0]["id"])
    params = {"parent_entity_type": parent_entity_type, "parent_entity_id": parent_id} if parent_id else None
    data = _get_json(POLYMARKET_COMMENTS_URL, params=params)
    return _object_rows(data, "comments")


def fetch_polymarket_series() -> List[Dict[str, Any]]:
    """Fetch active event series listings from Polymarket Gamma API."""
    data = _get_json(POLYMARKET_SERIES_URL)
    return _object_rows(data, "series")


def fetch_recent_trades(platform: str = "kalshi", ticker_or_token: str = "", limit: int = 20) -> List[Dict[str, Any]]:
    """Fetch recent executed trade prints / public tape for Kalshi or Polymarket."""
    ref = ticker_or_token.strip()
    venue = market_platform(platform, ref)
    params: Dict[str, Any] = {"limit": max(1, min(limit, 50))}
    if venue == "polymarket":
        if ref:
            condition_id = ref
            if ref.isdigit():
                markets = _get_json(POLYMARKET_GAMMA_URL, params={"clob_token_ids": ref, "limit": 1})
                matching = [m for m in _object_rows(markets, "markets") if ref in [str(t) for t in _as_list(m.get("clobTokenIds"))]]
                condition_id = str(matching[0].get("conditionId") or "") if matching else ""
            if not re.fullmatch(r"0x[0-9a-fA-F]{64}", condition_id):
                raise MarketDataInputError("Polymarket trades require a condition ID or a resolvable CLOB token ID")
            params["market"] = condition_id
        rows = _object_rows(_get_json(POLYMARKET_TRADES_URL, params=params), "trades")
        return [row for row in rows if not ref.isdigit() or str(row.get("asset")) == ref]
    if ref:
        params["ticker"] = ref
    data = _get_json(f"{KALSHI_API_URL}/trades", params=params)
    return _object_rows(data.get("trades") if isinstance(data, dict) else None, "trades")


def fetch_trader_leaderboard(limit: int = 20) -> List[Dict[str, Any]]:
    """Fetch top profitable prediction market trader leaderboard from Polymarket."""
    data = _get_json(POLYMARKET_LEADERBOARD_URL, params={"limit": max(1, min(limit, 50))})
    return _object_rows(data, "leaderboard")


def fetch_kalshi_series(series_ticker: str = "", *, strict: bool = False) -> Any:
    """Fetch Kalshi series catalog or specific series metadata."""
    url = f"{KALSHI_SERIES_URL}/{series_ticker}" if series_ticker else KALSHI_SERIES_URL
    try:
        data = _get_json(url)
        return data
    except Exception:
        if strict:
            raise
        return {} if series_ticker else []
