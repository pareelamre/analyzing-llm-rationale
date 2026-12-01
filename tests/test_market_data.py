from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzing_llm_rationale.market_data import (  # noqa: E402
    MarketDataError,
    fetch_kalshi,
    fetch_polymarket,
    list_kalshi,
    list_polymarket,
    resolve_kalshi,
    resolve_polymarket,
)


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload


def _fake_requests(payload, status=200, capture=None):
    def fake_get(url, params=None, headers=None, timeout=None):
        if capture is not None:
            capture.append((url, params))
        return FakeResponse(payload, status)

    return SimpleNamespace(get=fake_get)


class KalshiNoSideQuoteTests(unittest.TestCase):
    def test_no_side_comes_from_the_venue_not_from_one_minus_yes_bid(self):
        # MarketQuote.ask("no") already preferred a stored no_ask and only
        # fell back to 1 - yes_bid, but _kalshi_quote never stored one, so the
        # fallback was always what ran. That derivation cannot tell "nobody is
        # bidding YES" apart from a stale or placeholder 0.0 -- and it is what
        # every marketability check and every NO-side close price is computed
        # from. Kalshi quotes the NO side directly; use it.
        from analyzing_llm_rationale.accounting import MarketQuote

        market = {
            "ticker": "KXTEST", "title": "t", "status": "active",
            "yes_bid_dollars": 0.0, "yes_ask_dollars": 0.93,
            "no_bid_dollars": 0.07, "no_ask_dollars": 1.00,
        }
        from analyzing_llm_rationale.market_data import _kalshi_quote

        quote = _kalshi_quote(market, {})
        self.assertEqual(quote["no_bid"], 0.07)
        self.assertEqual(quote["no_ask"], 1.00)
        mq = MarketQuote.from_mapping(quote)
        self.assertEqual(mq.ask("NO"), 1.00)
        self.assertEqual(mq.bid("NO"), 0.07)

    def test_no_side_still_derives_when_the_venue_omits_it(self):
        from analyzing_llm_rationale.accounting import MarketQuote

        market = {
            "ticker": "KXTEST", "title": "t", "status": "active",
            "yes_bid_dollars": 0.40, "yes_ask_dollars": 0.44,
        }
        from analyzing_llm_rationale.market_data import _kalshi_quote

        quote = _kalshi_quote(market, {})
        self.assertIsNone(quote["no_ask"])
        # Fallback intact: 1 - yes_bid.
        self.assertAlmostEqual(MarketQuote.from_mapping(quote).ask("NO"), 0.60)


class MarketDataTests(unittest.TestCase):
    def setUp(self):
        self._orig = sys.modules.get("requests")

    def tearDown(self):
        if self._orig is None:
            sys.modules.pop("requests", None)
        else:
            sys.modules["requests"] = self._orig

    def test_polymarket_parses_json_encoded_outcomes(self):
        payload = [{
            "id": "12345",
            "question": "Will X happen?",
            "slug": "will-x",
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.62", "0.38"]',
            "description": "Resolves Yes only if X occurs before the deadline.",
            "resolutionSource": "https://example.com/rules",
            "newsArticles": [{
                "headline": "X moves closer",
                "link": "https://news.example/x",
                "publisher": "Example News",
            }],
            "events": [{
                "description": "Background on X.",
                "eventMetadata": {"context_description": "Latest context about X."},
            }],
        }]
        capture = []
        sys.modules["requests"] = _fake_requests(payload, capture=capture)

        quote = fetch_polymarket(slug="will-x")

        self.assertEqual(quote["platform"], "Polymarket")
        self.assertEqual(quote["outcome"], "Yes")
        self.assertAlmostEqual(quote["probability"], 0.62)
        self.assertEqual(quote["market_url"], "https://polymarket.com/market/will-x")
        self.assertEqual(len(quote["outcomes"]), 2)
        self.assertIn(
            "Resolves Yes only if X occurs before the deadline.",
            quote["resolution_criteria"],
        )
        self.assertIn("Background on X.", quote["resolution_criteria"])
        self.assertEqual(quote["resolution_source"], "https://example.com/rules")
        self.assertEqual(quote["venue_news_articles"][0]["title"], "X moves closer")
        self.assertEqual(quote["description"], "Latest context about X.")
        self.assertEqual(capture[0][1]["slug"], "will-x")

    def test_polymarket_captures_yes_token_id(self):
        # The YES-outcome CLOB token id is what /market/batch needs to fetch
        # order book depth / price history for this market from marketd.
        payload = [{
            "id": "12345",
            "question": "Will X happen?",
            "slug": "will-x",
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.62", "0.38"]',
            "clobTokenIds": '["111111", "222222"]',
        }]
        sys.modules["requests"] = _fake_requests(payload)

        quote = fetch_polymarket(slug="will-x")

        self.assertEqual(quote["token_id"], "111111")
        self.assertEqual(quote["market_id"], "12345")

    def test_polymarket_token_id_is_none_without_clob_token_ids(self):
        payload = [{
            "question": "Will X happen?",
            "slug": "will-x",
            "outcomes": '["Yes", "No"]',
            "outcomePrices": '["0.62", "0.38"]',
        }]
        sys.modules["requests"] = _fake_requests(payload)

        quote = fetch_polymarket(slug="will-x")

        self.assertIsNone(quote["token_id"])

    def test_polymarket_requires_identifier(self):
        with self.assertRaises(MarketDataError):
            fetch_polymarket()

    def test_polymarket_empty_result_is_not_found(self):
        sys.modules["requests"] = _fake_requests([])
        with self.assertRaises(MarketDataError):
            fetch_polymarket(slug="missing")

    @staticmethod
    def _polymarket_venue(event):
        """Fake Gamma API: no market has the slug, and /events returns `event`."""
        def fake_get(url, params=None, headers=None, timeout=None):
            return FakeResponse([event] if url.endswith("/events") else [])

        return SimpleNamespace(get=fake_get)

    def test_polymarket_event_link_resolves_to_the_leading_open_market(self):
        # polymarket.com/event/{slug} names an event; its markets have their own slugs.
        def market(slug, name, yes, active=True):
            return {"slug": slug, "question": f"Will {name} win?", "groupItemTitle": name, "active": active,
                    "closed": False, "outcomes": '["Yes", "No"]', "outcomePrices": f'["{yes}", "{1 - yes:.3f}"]'}

        sys.modules["requests"] = self._polymarket_venue({
            "slug": "nominee", "title": "Nominee", "negRisk": True, "description": "Who will be the nominee?",
            "markets": [market("n-alice", "Alice", 0.2), market("n-bob", "Bob", 0.6),
                        market("n-placeholder", "Person X", 0.49, active=False)],
        })

        quote = fetch_polymarket(slug="nominee")

        self.assertEqual(quote["question"], "Will Bob win?")
        self.assertEqual(quote["market_url"], "https://polymarket.com/market/n-bob")
        self.assertAlmostEqual(quote["probability"], 0.6)
        self.assertEqual(quote["description"], (
            "Who will be the nominee? Outcomes in this event (market price): Bob 60%; Alice 20%."
        ))
        # Each open option, for a forecast per option.
        self.assertEqual(quote["event_title"], "Nominee")
        self.assertIs(quote["event_exclusive"], True)
        self.assertEqual(quote["event_options"], [
            {"label": "Bob", "question": "Will Bob win?", "probability": 0.6, "quoted": True},
            {"label": "Alice", "question": "Will Alice win?", "probability": 0.2, "quoted": False},
        ])

    def test_polymarket_closed_event_link_says_how_it_resolved(self):
        sys.modules["requests"] = self._polymarket_venue({"slug": "game", "title": "A vs. B", "markets": [
            {"slug": "game-a", "question": "Will A win?", "groupItemTitle": "A", "active": True, "closed": True,
             "outcomes": '["Yes", "No"]', "outcomePrices": '["1", "0"]'},
            {"slug": "game-b", "question": "Will B win?", "groupItemTitle": "B", "active": True, "closed": True,
             "outcomes": '["Yes", "No"]', "outcomePrices": '["0", "1"]'},
        ]})

        quote = fetch_polymarket(slug="game")

        self.assertEqual(quote["question"], "Will A win?")
        self.assertEqual(quote["description"], 'The linked event "A vs. B" has closed. Resolved Yes: A.')
        self.assertNotIn("event_options", quote)

    def test_kalshi_reads_dollar_price(self):
        market_payload = {"market": {
            "ticker": "KXTEST",
            "title": "Will Y?",
            "last_price_dollars": "0.42",
            "rules_primary": "Y must be confirmed by the official source.",
            "rules_secondary": "The deadline is 5 PM Eastern.",
            "articles": [{
                "title": "Official update on Y",
                "url": "https://news.example/y",
                "source": "Kalshi News",
            }],
        }}
        sys.modules["requests"] = _fake_requests(market_payload)

        quote = fetch_kalshi("kxtest")

        self.assertEqual(quote["platform"], "Kalshi")
        self.assertEqual(quote["category"], "Other")
        self.assertAlmostEqual(quote["probability"], 0.42)
        self.assertEqual(quote["outcome"], "Yes")
        # Web URL is rooted on the (lowercase) series ticker, not the event ticker.
        self.assertEqual(quote["market_url"], "https://kalshi.com/markets/kxtest")
        self.assertAlmostEqual(quote["outcomes"][1]["probability"], 0.58)
        self.assertEqual(
            quote["resolution_criteria"],
            "Y must be confirmed by the official source. The deadline is 5 PM Eastern.",
        )
        self.assertEqual(
            quote["venue_news_articles"][0]["title"],
            "Official update on Y",
        )

    def test_kalshi_merges_event_level_articles(self):
        payloads = [
            {"market": {
                "ticker": "KXTEST-YES",
                "event_ticker": "KXTEST",
                "title": "Will Y?",
                "last_price_dollars": "0.42",
                "rules_primary": "Official confirmation controls.",
            }},
            {"event": {
                "event_ticker": "KXTEST",
                "news": [{
                    "headline": "Event-level update",
                    "link": "https://news.example/event-update",
                }],
            }},
        ]

        class SequencedRequests:
            @staticmethod
            def get(url, params=None, headers=None, timeout=None):
                return FakeResponse(payloads.pop(0))

        sys.modules["requests"] = SequencedRequests()

        quote = fetch_kalshi("KXTEST-YES")

        self.assertEqual(
            quote["venue_news_articles"][0]["title"],
            "Event-level update",
        )

    def test_kalshi_captures_raw_series_ticker_from_market(self):
        # Distinct from the URL-building helper (_kalshi_series_ticker), which
        # lowercases and derives a fallback -- the candlesticks API needs the
        # exact, canonically-cased series_ticker or nothing.
        payload = {"market": {
            "ticker": "KXTEST",
            "series_ticker": "KXTEST",
            "title": "Will Y?",
            "last_price_dollars": "0.42",
        }}
        sys.modules["requests"] = _fake_requests(payload)

        quote = fetch_kalshi("KXTEST")

        self.assertEqual(quote["series_ticker"], "KXTEST")

    def test_kalshi_captures_series_ticker_from_event_when_absent_on_market(self):
        payloads = [
            {"market": {
                "ticker": "KXTEST-YES",
                "event_ticker": "KXTEST",
                "title": "Will Y?",
                "last_price_dollars": "0.42",
            }},
            {"event": {
                "event_ticker": "KXTEST",
                "series_ticker": "KXTEST",
            }},
        ]

        class SequencedRequests:
            @staticmethod
            def get(url, params=None, headers=None, timeout=None):
                return FakeResponse(payloads.pop(0))

        sys.modules["requests"] = SequencedRequests()

        quote = fetch_kalshi("KXTEST-YES")

        self.assertEqual(quote["series_ticker"], "KXTEST")

    def test_kalshi_series_ticker_is_none_when_unavailable(self):
        payload = {"market": {
            "ticker": "KXTEST",
            "title": "Will Y?",
            "last_price_dollars": "0.42",
        }}
        sys.modules["requests"] = _fake_requests(payload)

        quote = fetch_kalshi("KXTEST")

        self.assertIsNone(quote["series_ticker"])

    def test_kalshi_url_uses_series_ticker_not_event_ticker(self):
        payload = {"market": {
            "ticker": "KXMEDIARELEASEPRISONBREAK-30JAN01-26JUL01",
            "event_ticker": "KXMEDIARELEASEPRISONBREAK-30JAN01",
            "title": "When will Prison Break return?",
            "last_price_dollars": "0.07",
        }}
        sys.modules["requests"] = _fake_requests(payload)
        quote = fetch_kalshi("KXMEDIARELEASEPRISONBREAK-30JAN01-26JUL01")
        # Must drop the event's -30JAN01 date suffix and lowercase.
        self.assertEqual(quote["market_url"], "https://kalshi.com/markets/kxmediareleaseprisonbreak")

    def test_kalshi_uses_bid_ask_midpoint_without_last_price(self):
        payload = {"market": {"ticker": "KXT", "title": "t",
                              "last_price_dollars": None, "yes_bid_dollars": "0.40", "yes_ask_dollars": "0.50"}}
        sys.modules["requests"] = _fake_requests(payload)

        quote = fetch_kalshi("KXT")

        self.assertAlmostEqual(quote["probability"], 0.45)

    def test_kalshi_prefers_current_book_over_stale_last_trade(self):
        payload = {"market": {
            "ticker": "KXTHIN",
            "title": "Thin market",
            "last_price_dollars": "0.95",
            "yes_bid_dollars": "0.07",
            "yes_ask_dollars": "0.16",
        }}
        sys.modules["requests"] = _fake_requests(payload)

        quote = fetch_kalshi("KXTHIN")

        self.assertAlmostEqual(quote["probability"], 0.115)
        self.assertAlmostEqual(quote["last_trade_price"], 0.95)

    def test_kalshi_requires_ticker(self):
        with self.assertRaises(MarketDataError):
            fetch_kalshi("")

    @staticmethod
    def _kalshi_venue(routes):
        """Fake Kalshi API: (path suffix, series_ticker param) -> payload; anything else 404s."""
        def fake_get(url, params=None, headers=None, timeout=None):
            key = (url.split("/trade-api/v2")[-1], (params or {}).get("series_ticker"))
            return FakeResponse(routes[key]) if key in routes else FakeResponse({}, 404)

        return SimpleNamespace(get=fake_get)

    def test_kalshi_series_link_resolves_to_the_leading_open_market(self):
        # A pasted kalshi.com/markets/{series} link names no single contract.
        markets = [
            {"ticker": "KXNATO-99-A", "status": "active", "yes_sub_title": "Alice",
             "yes_bid_dollars": "0.18", "yes_ask_dollars": "0.22"},
            {"ticker": "KXNATO-99-B", "status": "active", "yes_sub_title": "Bob",
             "yes_bid_dollars": "0.58", "yes_ask_dollars": "0.62"},
            {"ticker": "KXNATO-99-C", "status": "closed", "yes_sub_title": "Carol",
             "yes_bid_dollars": "0.90", "yes_ask_dollars": "0.95"},
        ]
        event = {"event_ticker": "KXNATO-99", "sub_title": "Before 2099", "markets": markets}
        sys.modules["requests"] = self._kalshi_venue({
            ("/events", "KXNATO"): {"events": [event]},
            ("/markets/KXNATO-99-B", None): {"market": {
                "ticker": "KXNATO-99-B", "event_ticker": "KXNATO-99",
                "title": "Will Bob be the next NATO chief?", "last_price_dollars": "0.60",
            }},
            ("/events/KXNATO-99", None): {"event": event},
        })

        quote = fetch_kalshi("kxnato")

        self.assertEqual(quote["ident"], "KXNATO-99-B")
        self.assertEqual(quote["question"], "Will Bob be the next NATO chief?")
        self.assertEqual(
            quote["description"],
            "Before 2099. Outcomes in this event (market price): Bob 60%; Alice 20%.",
        )
        self.assertIsNone(quote["event_exclusive"])
        self.assertEqual([(o["label"], o["probability"], o["quoted"]) for o in quote["event_options"]],
                         [("Bob", 0.6, True), ("Alice", 0.2, False)])

    def test_kalshi_event_link_with_one_market_quotes_it_unchanged(self):
        market = {"ticker": "KXMARS-99", "event_ticker": "KXMARS-99", "status": "active",
                  "title": "Will Elon Musk visit Mars?", "last_price_dollars": "0.09"}
        event = {"event_ticker": "KXMARS", "sub_title": "Before 2099", "markets": [market]}
        sys.modules["requests"] = self._kalshi_venue({
            ("/events/KXMARS", None): {"event": event, "markets": []},
            ("/markets/KXMARS-99", None): {"market": market},
        })

        quote = fetch_kalshi("KXMARS")

        self.assertEqual(quote["ident"], "KXMARS-99")
        self.assertAlmostEqual(quote["probability"], 0.09)
        self.assertIsNone(quote["description"])
        self.assertNotIn("event_options", quote)

    def test_kalshi_closed_event_link_reports_results_and_quotes_the_current_event(self):
        # Yesterday's "where will it rain" link: say how it settled, then
        # forecast today's event. Its contracts are independent, so the most
        # contested city is quoted, not one already priced near certain.
        closed = {"event_ticker": "KXRAIN-01", "series_ticker": "KXRAIN", "title": "Rain on Nov 1?", "markets": [
            {"ticker": "KXRAIN-01-MIA", "status": "finalized", "result": "yes", "yes_sub_title": "Miami"},
            {"ticker": "KXRAIN-01-NYC", "status": "finalized", "result": "no", "yes_sub_title": "New York"},
        ]}
        today = {"event_ticker": "KXRAIN-02", "title": "Rain on Nov 2?", "mutually_exclusive": False, "markets": [
            {"ticker": "KXRAIN-02-MIA", "status": "active", "yes_sub_title": "Miami", "last_price_dollars": "0.99",
             "close_time": "2099-01-02"},
            {"ticker": "KXRAIN-02-NYC", "status": "active", "yes_sub_title": "New York",
             "last_price_dollars": "0.40", "close_time": "2099-01-02"},
        ]}
        sys.modules["requests"] = self._kalshi_venue({
            ("/events/KXRAIN-01", None): {"event": closed},
            ("/events", "KXRAIN"): {"events": [today]},
            ("/markets/KXRAIN-02-NYC", None): {"market": {
                "ticker": "KXRAIN-02-NYC", "title": "Will it rain in New York on Nov 2?", "last_price_dollars": "0.40",
            }},
        })

        quote = fetch_kalshi("kxrain-01")

        self.assertEqual(quote["ident"], "KXRAIN-02-NYC")
        self.assertEqual(quote["replaced_closed_event"], "Rain on Nov 1?")
        self.assertEqual(quote["description"], (
            'The linked event "Rain on Nov 1?" has closed. Settled Yes: Miami. Settled No: New York. '
            'The market below is from the series\' current event, "Rain on Nov 2?". '
            "Outcomes in this event (market price): Miami 99%; New York 40%."
        ))
        # The options are the current event's.
        self.assertEqual(quote["event_title"], "Rain on Nov 2?")
        self.assertIs(quote["event_exclusive"], False)
        self.assertEqual([(o["label"], o["quoted"]) for o in quote["event_options"]],
                         [("Miami", False), ("New York", True)])

    def test_kalshi_settled_market_says_it_settled(self):
        sys.modules["requests"] = _fake_requests({"market": {
            "ticker": "KXRAIN-01-MIA", "title": "Will it rain in Miami on Nov 1?", "status": "finalized",
            "result": "yes", "last_price_dollars": "0.99",
        }})

        quote = fetch_kalshi("KXRAIN-01-MIA")

        self.assertEqual(quote["description"], "This market has closed and settled Yes.")

    def test_kalshi_unknown_ticker_is_still_not_found(self):
        sys.modules["requests"] = self._kalshi_venue({("/events", "KXNOPE"): {"events": []}})

        with self.assertRaisesRegex(MarketDataError, "not found"):
            fetch_kalshi("KXNOPE")

    def test_list_polymarket_keeps_priced_binary_only(self):
        payload = [
            {"question": "A?", "slug": "a", "outcomes": '["Yes","No"]', "outcomePrices": '["0.3","0.7"]'},
            {"question": "B (no price)", "slug": "b", "outcomes": '["Yes","No"]', "outcomePrices": '[]'},
            {"question": "C (multi)", "slug": "c", "outcomes": '["X","Y","Z"]', "outcomePrices": '["0.3","0.3","0.4"]'},
        ]
        sys.modules["requests"] = _fake_requests(payload)
        quotes = list_polymarket(limit=10)
        self.assertEqual([q["question"] for q in quotes], ["A?"])
        self.assertAlmostEqual(quotes[0]["probability"], 0.3)

    def test_list_kalshi_via_events_skips_unpriced_and_mve(self):
        payload = {"events": [{"title": "Event One",
            "sub_title": "Event background.",
            "settlement_sources": [{"name": "Official source", "url": "https://official.example"}],
            "markets": [
            {"ticker": "T1", "title": "One", "last_price_dollars": "0.60",
             "close_time": "2026-12-01T00:00:00Z",
             "rules_primary": "Resolves Yes when the official source reports one."},
            {"ticker": "T2", "title": "Two", "last_price_dollars": None,
             "yes_bid_dollars": None, "yes_ask_dollars": None},
            {"ticker": "T3", "title": "Parlay", "last_price_dollars": "0.50",
             "mve_collection_ticker": "KXMVE-X"},
            {"ticker": "T4", "title": "Finished", "last_price_dollars": "0.50",
             "status": "finalized", "close_time": "2026-12-01T00:00:00Z"},
        ]}]}
        sys.modules["requests"] = _fake_requests(payload)
        quotes = list_kalshi(limit=10)
        # Unpriced, MVE parlay, and finalized nested markets are dropped.
        self.assertEqual([q["question"] for q in quotes], ["Event One"])
        self.assertAlmostEqual(quotes[0]["probability"], 0.6)
        self.assertEqual(
            quotes[0]["resolution_criteria"],
            "Resolves Yes when the official source reports one.",
        )
        self.assertIn("https://official.example", quotes[0]["resolution_source"])

    def test_list_polymarket_keyword_filter(self):
        payload = [
            {"question": "Will the Lakers win the NBA title?", "slug": "nba1",
             "outcomes": '["Yes","No"]', "outcomePrices": '["0.4","0.6"]'},
            {"question": "Will the Fed cut rates?", "slug": "fed",
             "outcomes": '["Yes","No"]', "outcomePrices": '["0.5","0.5"]'},
        ]
        sys.modules["requests"] = _fake_requests(payload)
        quotes = list_polymarket(limit=10, query="nba")
        self.assertEqual([q["question"] for q in quotes], ["Will the Lakers win the NBA title?"])

    def test_list_kalshi_keyword_filter(self):
        payload = {"events": [
            {"title": "Will an NBA team relocate?", "markets": [
                {"ticker": "NBA1", "last_price_dollars": "0.45", "close_time": "2026-12-01T00:00:00Z"}]},
            {"title": "Will CPI exceed 3%?", "markets": [
                {"ticker": "CPI1", "last_price_dollars": "0.50", "close_time": "2026-12-01T00:00:00Z"}]},
        ]}
        sys.modules["requests"] = _fake_requests(payload)
        quotes = list_kalshi(limit=10, query="nba")
        self.assertEqual([q["question"] for q in quotes], ["Will an NBA team relocate?"])

    def test_list_kalshi_horizon_window(self):
        payload = {"events": [{"title": "soon vs far", "markets": [
            {"ticker": "SOON", "yes_sub_title": "soon", "last_price_dollars": "0.50",
             "close_time": "2099-01-01T00:00:00Z"},   # ~decades out -> excluded by max
        ]}]}
        sys.modules["requests"] = _fake_requests(payload)
        self.assertEqual(list_kalshi(limit=10, min_close_days=2, max_close_days=365), [])

    def test_a_resolved_polymarket_market_pays_yes_no_or_a_tie(self):
        from analyzing_llm_rationale import market_data as md
        for prices, want in ((["1", "0"], 1.0), (["0", "1"], 0.0), (["0.5", "0.5"], 0.5), (["0.3", "0.7"], None)):
            market = {"slug": "s", "closed": True, "umaResolutionStatus": "resolved", "outcomes": '["Yes", "No"]', "outcomePrices": json.dumps(prices)}
            with patch("analyzing_llm_rationale.market_data._get_json", return_value=[market]) as get:
                self.assertEqual(md.polymarket_payout("s"), want)
            self.assertEqual(get.call_args.kwargs["params"], {"slug": "s", "closed": "true"})
        for answer in ([], [{**market, "umaResolutionStatus": "proposed"}], [{**market, "closed": False}]):
            with patch("analyzing_llm_rationale.market_data._get_json", return_value=answer):
                self.assertIsNone(md.polymarket_payout("s"))

    def test_a_tie_is_not_scored_and_the_fee_is_the_market_s_own(self):
        from analyzing_llm_rationale import market_data as md
        for prices, want in (('["0.5","0.5"]', None), ('["0.9995","0.0005"]', 1), ('["0","1"]', 0)):
            market = {"closed": True, "umaResolutionStatus": "resolved", "outcomes": '["Yes","No"]', "outcomePrices": prices}
            with patch("analyzing_llm_rationale.market_data._get_json", return_value=[market]):
                self.assertEqual(md.resolve_polymarket("s"), want)
        for fields, want in (({"feesEnabled": False}, 0.0), ({"feesEnabled": True, "feeSchedule": {"rate": 0.01}}, 0.01), ({}, None)):
            self.assertEqual(md._polymarket_quote({"slug": "s", **fields})["fee_rate"], want)

    def test_a_quote_says_whether_its_market_still_trades(self):
        from analyzing_llm_rationale import market_data as md
        for status, trading in (("active", True), ("closed", False), ("determined", False), ("finalized", False), (None, True)):
            self.assertIs(md._kalshi_quote({"ticker": "KXX", "status": status})["trading"], trading)
        self.assertIs(md._polymarket_quote({"slug": "s", "closed": True})["trading"], False)
        self.assertIs(md._polymarket_quote({"slug": "s"})["trading"], True)

    def test_resolve_polymarket_yes_no(self):
        # Resolved YES (Yes price settled to 1).
        sys.modules["requests"] = _fake_requests([
            {"closed": True, "umaResolutionStatus": "resolved",
             "outcomes": '["Yes","No"]', "outcomePrices": '["1","0"]'}
        ])
        self.assertEqual(resolve_polymarket("slug"), 1)
        # Resolved NO.
        sys.modules["requests"] = _fake_requests([
            {"closed": True, "umaResolutionStatus": "resolved",
             "outcomes": '["Yes","No"]', "outcomePrices": '["0","1"]'}
        ])
        self.assertEqual(resolve_polymarket("slug"), 0)
        # Still open -> None.
        sys.modules["requests"] = _fake_requests([
            {"closed": False, "umaResolutionStatus": "",
             "outcomes": '["Yes","No"]', "outcomePrices": '["0.5","0.5"]'}
        ])
        self.assertIsNone(resolve_polymarket("slug"))

    def test_resolve_kalshi_settled(self):
        sys.modules["requests"] = _fake_requests({"market": {"status": "finalized", "result": "yes"}})
        self.assertEqual(resolve_kalshi("T1"), 1)
        sys.modules["requests"] = _fake_requests({"market": {"status": "settled", "result": "no"}})
        self.assertEqual(resolve_kalshi("T1"), 0)
        sys.modules["requests"] = _fake_requests({"market": {"status": "active", "result": ""}})
        self.assertIsNone(resolve_kalshi("T1"))

    def test_clean_market_url_polymarket(self):
        from analyzing_llm_rationale.market_data import clean_market_url

        self.assertEqual(
            clean_market_url("https://polymarket.com/event/some-slug"),
            "https://polymarket.com/market/some-slug",
        )
        self.assertEqual(
            clean_market_url("https://polymarket.com/market/some-slug"),
            "https://polymarket.com/market/some-slug",
        )

    def test_clean_market_url_kalshi(self):
        from analyzing_llm_rationale.market_data import clean_market_url

        self.assertEqual(
            clean_market_url("https://kalshi.com/markets/KXAGICO-COMP-26Q3"),
            "https://kalshi.com/markets/kxagico",
        )
        self.assertEqual(
            clean_market_url("https://kalshi.com/markets/kxipooura"),
            "https://kalshi.com/markets/kxipooura",
        )

    def test_kalshi_series_ticker_resolution(self):
        from analyzing_llm_rationale.market_data import _kalshi_series_ticker

        # Direct series ticker
        self.assertEqual(_kalshi_series_ticker({"series_ticker": "KXAGICO"}), "kxagico")
        # Derived from event ticker with suffix
        self.assertEqual(_kalshi_series_ticker({"event_ticker": "KXAGICO-COMP"}), "kxagico")
        # Derived from contract ticker with strike/date
        self.assertEqual(_kalshi_series_ticker({"ticker": "KXHIGHNY-26SEP07-B77.5"}), "kxhighny")
        # Inherited from event dict
        self.assertEqual(_kalshi_series_ticker({}, {"series_ticker": "KXFED"}), "kxfed")


class KalshiSeriesTests(unittest.TestCase):
    def test_strict_series_fetch_propagates_data_failure(self):
        from analyzing_llm_rationale.market_data import fetch_kalshi_series

        with patch(
            "analyzing_llm_rationale.market_data._get_json",
            side_effect=MarketDataError("offline"),
        ):
            self.assertEqual(fetch_kalshi_series("KXTEST"), {})
            with self.assertRaisesRegex(MarketDataError, "offline"):
                fetch_kalshi_series("KXTEST", strict=True)


if __name__ == "__main__":
    unittest.main()

