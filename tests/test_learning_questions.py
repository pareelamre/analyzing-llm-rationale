"""Questions that settle soon, forecast once to learn from (docs/fund.md, "Questions that settle soon")."""
from __future__ import annotations

import asyncio
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from analyzing_llm_rationale import forecast_ledger  # noqa: E402
from analyzing_llm_rationale import learning_questions as lq  # noqa: E402
from analyzing_llm_rationale import market_data as real_md  # noqa: E402
from analyzing_llm_rationale import track_record_live as trl  # noqa: E402
from analyzing_llm_rationale.trackrec_store import DuckDBStore  # noqa: E402

try:
    import duckdb  # noqa: F401
    HAVE_DUCKDB = True
except ImportError:
    HAVE_DUCKDB = False

NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)


def _poly(slug, event, *, volume=5000.0, price=0.4, days=5.0, question=None, bid=None, ask=None, **kw):
    return {"slug": slug, "question": question or f"Will {slug} happen?", "outcomes": '["Yes","No"]',
            "outcomePrices": f'["{price}","{1 - price}"]', "volume24hr": volume, "endDate": (NOW + timedelta(days=days)).isoformat(),
            "bestBid": price - 0.01 if bid is None else bid, "bestAsk": price + 0.01 if ask is None else ask,
            "events": [{"slug": event, "title": event}], **kw}


def _kalshi(ticker, event, *, volume=500.0, price=0.4, days=5.0, title="Will it?"):
    return {"ticker": ticker, "event_ticker": event, "title": title, "yes_sub_title": "Above 3", "volume_24h_fp": str(volume),
            "yes_bid_dollars": str(price - 0.01), "yes_ask_dollars": str(price + 0.01), "close_time": (NOW + timedelta(days=days)).isoformat()}


def _md(poly=(), kalshi=(), events=None):
    md = types.SimpleNamespace(
        MarketDataError=real_md.MarketDataError, POLYMARKET_GAMMA_URL=real_md.POLYMARKET_GAMMA_URL, KALSHI_API_URL=real_md.KALSHI_API_URL,
        KALSHI_EVENTS_URL=real_md.KALSHI_EVENTS_URL, _polymarket_quote=real_md._polymarket_quote, _kalshi_quote=real_md._kalshi_quote,
        _market_category=real_md._market_category, calls=[])

    def get(url, params=None):
        md.calls.append((url, params))
        if url == md.POLYMARKET_GAMMA_URL:
            return list(poly)[params["offset"]: params["offset"] + 100]
        if url == md.KALSHI_API_URL:
            return {"markets": list(kalshi), "cursor": ""}
        ticker = url.rsplit("/", 1)[-1]
        return {"event": (events or {}).get(ticker, {"title": f"Event {ticker}", "category": "Economics"})}

    md._get_json = get
    return md


def _find(md, known=frozenset(), limit=10):
    return lq.find(md, set(known), trl._quote_ident, limit=limit, now=NOW, pause_s=0)


class FindTests(unittest.TestCase):
    def test_the_window_is_asked_of_the_venue_not_filtered_afterwards(self):
        md = _md(poly=[_poly("a", "e1")], kalshi=[_kalshi("KXA-1", "KXA")])
        self.assertEqual({q["ident"] for q in _find(md)}, {"a", "KXA-1"})
        poly = next(p for u, p in md.calls if u == md.POLYMARKET_GAMMA_URL)
        kalshi = next(p for u, p in md.calls if u == md.KALSHI_API_URL)
        self.assertEqual(poly["end_date_min"][:10], "2026-12-03")
        self.assertEqual(poly["end_date_max"][:10], "2026-12-15")
        self.assertEqual(kalshi["max_close_ts"] - kalshi["min_close_ts"], int(12.5 * 86400))
        self.assertEqual(kalshi["mve_filter"], "exclude")

    def test_one_question_per_event_and_the_busiest(self):
        md = _md(poly=[_poly("small", "e1", volume=600), _poly("big", "e1", volume=9000), _poly("other", "e2")],
                 kalshi=[_kalshi("KXA-1", "KXA", volume=200), _kalshi("KXA-2", "KXA", volume=900)])
        self.assertEqual({q["ident"] for q in _find(md)}, {"big", "other", "KXA-2"})

    def test_poor_questions_are_left_out(self):
        bad = [_poly("sure", "e1", price=0.99), _poly("thin", "e2", volume=10), _poly("wide", "e3", bid=0.2, ask=0.6),
               _poly("today", "e4", days=0.5), _poly("far", "e5", days=30), _poly("grid", "e6", question="Exact Score: Any Other Score?"),
               _poly("nobid", "e7", bid=0.0), _poly("two", "e8") | {"outcomes": '["Up","Down"]'}]
        self.assertEqual(_find(_md(poly=bad, kalshi=[_kalshi("KXT-1", "KXT", volume=5)])), [])

    def test_questions_already_forecast_are_skipped(self):
        md = _md(poly=[_poly("a", "e1"), _poly("b", "e2")], kalshi=[_kalshi("KXA-1", "KXA")])
        self.assertEqual([q["ident"] for q in _find(md, {("Polymarket", "a"), ("Kalshi", "KXA-1")})], ["b"])

    def test_sports_cannot_fill_the_night(self):
        sports = [_poly(f"s{i}", f"se{i}", volume=90000, gameId="1") for i in range(40)]
        rest = [_poly(f"fed{i}", f"fe{i}", question=f"Will the Fed decide {i}?") for i in range(40)]
        got = _find(_md(poly=sports + rest), limit=20)
        self.assertEqual(len(got), 20)
        self.assertEqual(sum(q["category"] == "Sports" for q in got), 2)

    def test_kalshi_questions_get_their_event_title_and_topic(self):
        md = _md(kalshi=[_kalshi("KXCPI-3", "KXCPI")], events={"KXCPI": {"title": "CPI in November", "category": "Economics"}})
        got = _find(md)
        self.assertEqual((got[0]["question"], got[0]["category"]), ("CPI in November — Above 3", "Economics"))
        self.assertTrue(got[0]["learning"])
        self.assertFalse([k for k in got[0] if k.startswith("_")])

    def test_a_venue_that_fails_leaves_its_room_to_the_other(self):
        md = _md(poly=[_poly(f"a{i}", f"e{i}") for i in range(12)])
        inner = md._get_json

        def get(url, params=None):
            if url == md.KALSHI_API_URL:
                raise md.MarketDataError("down")
            return inner(url, params)

        md._get_json = get
        self.assertEqual(len(_find(md, limit=10)), 10)


@unittest.skipUnless(HAVE_DUCKDB, "needs duckdb")
class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = DuckDBStore(Path(self.tmp.name) / "t.duckdb")
        self.close = (datetime.now(timezone.utc) + timedelta(days=5)).isoformat()
        self.asked = []

        async def forecast(quote, top_k, model=None):
            self.asked.append((quote["ident"], model))
            return {"model_probability": 0.7, "market_probability": quote["probability"], "evidence_count": 2}

        self.forecast = forecast

    def _quote(self, ident, learning):
        return {"platform": "Kalshi", "ident": ident, "question": f"Will {ident}?", "probability": 0.4, "close_time": self.close,
                "market_url": "https://kalshi.com/markets/x", "market_price_history": [], **({"learning": True} if learning else {})}

    def _record(self, models=("m",)):
        return asyncio.run(trl.record_snapshots(self.store, None, self.forecast, models=list(models),
                                                prepared_targets=[self._quote("KXBOARD", False), self._quote("KXLEARN", True)]))

    def _keys(self):
        return sorted(e.key.id for e in self.store.query(kind=trl.SNAPSHOT_KIND).fetch())

    def test_a_learning_question_is_forecast_once_by_the_model_only(self):
        self._record(("m", "crowd-follow"))
        self.assertEqual(sum(k.endswith("_learn") for k in self._keys()), 1)
        self.assertIn(("KXLEARN", "m"), self.asked)
        self.asked.clear()
        self._record()
        self.assertNotIn(("KXLEARN", "m"), self.asked)

    def test_it_stays_off_the_board_the_price_points_and_the_ledger(self):
        self._record()
        self.assertEqual({i for _, i in trl._open_idents(self.store)}, {"KXBOARD"})
        self.assertEqual({i for _, i in trl._known_idents(self.store)}, {"KXBOARD", "KXLEARN"})
        with mock.patch.object(trl, "build_edge_board", wraps=trl.build_edge_board) as board:
            trl.aggregate(self.store, model="m", variant="v", temperature=0.0)
        self.assertEqual([r["ident"] for r in board.call_args.args[0]], ["KXBOARD"])
        self.assertEqual(forecast_ledger.sync_snapshot_ledger(self.store)["snapshots_scanned"], 1)

    def test_it_settles_after_its_close_and_stays_out_of_the_record(self):
        self._record()
        md = types.SimpleNamespace(MarketDataError=real_md.MarketDataError, resolve_kalshi=mock.Mock(return_value=1), resolve_polymarket=mock.Mock())
        trl.resolve_open_snapshots(self.store, md)
        self.assertEqual([c.args[0] for c in md.resolve_kalshi.call_args_list], ["KXBOARD"])  # KXLEARN is not due
        with mock.patch.object(trl, "_now", return_value=datetime.now(timezone.utc) + timedelta(days=6)):
            trl.resolve_open_snapshots(self.store, md)
        rows = {e["ident"]: e for e in self.store.query(kind=trl.SNAPSHOT_KIND).fetch()}
        self.assertEqual((rows["KXLEARN"]["resolved"], rows["KXLEARN"]["outcome"]), (True, 1))
        agg = trl.aggregate(self.store, model="m", variant="v", temperature=0.0)
        self.assertEqual(agg["n_markets_resolved"], 1)  # the board's question only

    def test_repeated_idents_take_one_place_and_learning_questions_come_on_top(self):
        self._record()
        quote = self._quote("KXSAME", False)
        md = types.SimpleNamespace(
            MarketDataError=real_md.MarketDataError, list_polymarket=lambda **k: [], list_kalshi=lambda **k: [],
            fetch_polymarket=lambda slug=None: None, fetch_kalshi=lambda ticker: dict(quote) if "LEARN" not in ticker else self._quote("KXNEW", False))
        with mock.patch.object(trl, "_open_idents", return_value={("Kalshi", "a"): {"platform": "Kalshi", "ident": "series/KXSAME"},
                                                                  ("Kalshi", "b"): {"platform": "Kalshi", "ident": "KXSAME"}}), \
                mock.patch.object(lq, "find", return_value=[{**self._quote("KXLEARN2", True), "category": "Economics"}]) as find:
            got = trl.discover_forecast_targets(self.store, md, max_targets=1, learn_per_night=5)
        self.assertEqual([bool(t.get("learning")) for t in got], [False, True])
        self.assertEqual(got[0]["ident"], "KXSAME")
        self.assertIn(("Kalshi", "KXLEARN"), find.call_args.args[1])  # forecast before, so not offered again
        self.assertEqual(trl.discover_forecast_targets(None, md, max_targets=5), [])


class WorkflowTests(unittest.TestCase):
    def test_the_nightly_pass_asks_for_learning_questions_when_it_prepares_targets(self):
        import yaml
        parsed = yaml.safe_load((_ROOT / ".github" / "workflows" / "track-record-forecast.yml").read_text())
        env = next(s["env"] for s in parsed["jobs"]["prepare-targets"]["steps"] if s.get("name") == "Discover and prepare unified target contexts")
        self.assertEqual(env["TRACK_LEARN_PER_NIGHT"], "40")


if __name__ == "__main__":
    unittest.main()
