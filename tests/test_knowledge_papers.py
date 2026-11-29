from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzing_llm_rationale import knowledge_papers as papers  # noqa: E402
from analyzing_llm_rationale import knowledge_reports as reports  # noqa: E402
from analyzing_llm_rationale import knowledge_watch as watch  # noqa: E402

TODAY = date(2026, 11, 30)

RSS = """<?xml version='1.0' encoding='UTF-8'?>
<rss xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns:dc="http://purl.org/dc/elements/1.1/" version="2.0">
<channel><title>cs.LG updates on arXiv.org</title>
<item><title>Calibrated forecasts from language model agents on prediction markets</title>
  <link>https://arxiv.org/abs/2611.01234</link>
  <description>arXiv:2611.01234v1 Announce Type: new
Abstract: We study LLM agents that forecast Kalshi and Polymarket questions and measure their Brier score.</description>
  <guid isPermaLink="false">oai:arXiv.org:2611.01234v1</guid>
  <category>cs.LG</category><arxiv:announce_type>new</arxiv:announce_type>
  <dc:rights>http://creativecommons.org/licenses/by/4.0/</dc:rights>
  <dc:creator>Ada Lovelace, Alan Turing</dc:creator></item>
<item><title>A faster sorting network</title>
  <link>https://arxiv.org/abs/2611.05678</link>
  <description>arXiv:2611.05678v1 Announce Type: new
Abstract: We sort things quickly.</description>
  <category>cs.LG</category><arxiv:announce_type>new</arxiv:announce_type>
  <dc:creator>Someone Else</dc:creator></item>
<item><title>Forecasting with an old trick</title>
  <link>https://arxiv.org/abs/2610.09999</link>
  <description>arXiv:2610.09999v2 Announce Type: replace
Abstract: A new version of a forecasting paper.</description>
  <arxiv:announce_type>replace</arxiv:announce_type></item>
</channel></rss>"""


def _work(**kw):
    base = {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1016/j.ijforecast.2026.10.003",
            "display_name": "Coherent forecast combination for prediction markets", "publication_date": "2026-11-20",
            "type": "article", "authorships": [{"author": {"display_name": "Daniele Girolimetto"}}],
            "primary_location": {"source": {"display_name": "International Journal of Forecasting"}},
            "best_oa_location": {"pdf_url": "https://example.org/paper.pdf", "license": "cc-by"},
            "abstract_inverted_index": {"We": [0], "combine": [1], "forecasts": [2]}}
    base.update(kw)
    return base


class CardTests(unittest.TestCase):
    def test_arxiv_feed_keeps_forecasting_papers_and_skips_replacements(self):
        cards = papers.parse_arxiv_rss(RSS, "cs.LG", "forecast", TODAY.isoformat())
        self.assertEqual([c["id"] for c in cards], ["arxiv:2611.01234"])
        card = cards[0]
        self.assertEqual(card["pdf_url"], "https://arxiv.org/pdf/2611.01234")
        self.assertEqual(card["authors"], ["Ada Lovelace", "Alan Turing"])
        self.assertIn("prediction-markets", card["topics"])
        self.assertTrue(card["abstract"].startswith("We study LLM agents"))
        everything = papers.parse_arxiv_rss(RSS, "q-fin", "all", TODAY.isoformat())
        self.assertEqual(len(everything), 2)  # quantitative finance keeps every new paper

    def test_openalex_cards_rebuild_the_abstract_and_map_arxiv_dois(self):
        card = papers.openalex_card(_work(), TODAY.isoformat())
        self.assertEqual(card["id"], "doi:10.1016/j.ijforecast.2026.10.003")
        self.assertEqual(card["abstract"], "We combine forecasts")
        arxiv = papers.openalex_card(_work(doi="https://doi.org/10.48550/arXiv.2611.01234"), TODAY.isoformat())
        self.assertEqual(arxiv["id"], "arxiv:2611.01234")

    def test_unreviewed_foreign_and_non_paper_works_are_left_out(self):
        zenodo = _work(primary_location={"source": {"display_name": "Zenodo (CERN European Organization for Nuclear Research)"}})
        self.assertIsNone(papers.openalex_card(zenodo, TODAY.isoformat()))
        self.assertIsNone(papers.openalex_card(_work(display_name="概率判断与群体智慧"), TODAY.isoformat()))
        self.assertIsNone(papers.openalex_card(_work(type="dataset"), TODAY.isoformat()))
        bare = _work(abstract_inverted_index=None, primary_location={"source": {"display_name": "Some Blog"}})
        self.assertIsNone(papers.openalex_card(bare, TODAY.isoformat()))

    def test_score_is_led_by_the_main_topic_not_the_keyword_count(self):
        focused = papers.make_card(id="a", title="Prediction markets and the Brier score", abstract="",
                                   pdf_url="x", source="arxiv")
        soup = papers.make_card(id="b", title="Sports, elections, weather, epidemics, inflation and India", abstract="")
        self.assertGreater(focused["score"], soup["score"])
        self.assertEqual(focused["score"], 5 + 2 + 1 + 1)
        # Fitting a pricing model is not forecast calibration.
        self.assertNotIn("calibration-scoring", papers.topics("We calibrate the Heston model to option prices."))


class WeeklyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        cards = [
            papers.make_card(id="arxiv:1", title="LLM forecasting on prediction markets", abstract="", source="arxiv",
                             authors=["A"], pdf_url="https://arxiv.org/pdf/1", url="https://arxiv.org/abs/1",
                             venue="arXiv", found="2026-11-29"),
            papers.make_card(id="arxiv:2", title="More prediction markets and calibration error", abstract="",
                             source="arxiv", authors=["A"], pdf_url="https://arxiv.org/pdf/2", venue="arXiv",
                             found="2026-11-29"),  # same lead author: one paper per author a week
            papers.make_card(id="doi:3", title="Pairs trading with cointegration in commodities", abstract="",
                             authors=["B"], pdf_url="https://x/3.pdf", venue="Quantitative Finance",
                             published="2026-11-20", found="2026-11-29"),
            papers.make_card(id="doi:4", title="Dengue forecasting with neural networks", abstract="",
                             authors=["C"], pdf_url="https://x/4.pdf", venue="Epidemics", found="2026-11-29"),
            papers.make_card(id="doi:5", title="Prediction markets, no PDF", abstract="", authors=["D"],
                             venue="Electoral Studies", found="2026-11-29"),
        ]
        folder = self.root / "papers" / "cards"
        folder.mkdir(parents=True)
        (folder / "2026-11.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cards))

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_best_core_papers_with_a_pdf_are_queued_once(self):
        out = papers.weekly(self.root, TODAY)
        self.assertEqual(out["queued"], ["arxiv:1", "doi:3"])
        rows = [json.loads(line) for line in (self.root / "inbox.jsonl").read_text().splitlines()]
        self.assertEqual({r["kind"] for r in rows}, {"report"})
        self.assertEqual(rows[1]["files"][0]["content_type"], "application/pdf")
        self.assertEqual(reports._published(rows[1]), ("2026-11-20", False))
        digest = (self.root / "papers" / "digest" / "latest.md").read_text()
        self.assertIn("could inform", digest)
        self.assertTrue((self.root / "papers" / "digest" / "2026-W49.md").exists())
        self.assertEqual(papers.weekly(self.root, TODAY)["queued"], ["arxiv:2"])  # the rest wait their turn

    def test_a_language_model_paper_must_be_about_forecasting(self):
        def pick(title):
            card = papers.make_card(id="doi:9", title=title, abstract="", authors=["Z"], pdf_url="https://x/9.pdf",
                                    venue="Journal of Forecasting", found="2026-11-29")
            self.assertIn("llm-forecasting", card["topics"])
            return papers.pick_to_read([card], [], TODAY, min_score=0)
        self.assertEqual(pick("Fake review detection with large language models"), [])
        self.assertEqual(len(pick("Forecasting elections with large language models")), 1)

    def test_the_reader_queues_a_paper_from_the_inbox(self):
        papers.weekly(self.root, TODAY)
        jobs = reports.from_inbox(self.root)
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(j["id"].startswith("papers-") for j in jobs))
        self.assertTrue(all(j.get("file_url") for j in jobs))


class CollectTests(unittest.TestCase):
    def test_collect_adds_each_paper_once_across_feeds_and_days(self):
        def get(url, *, max_bytes=0):
            if url.endswith("/robots.txt"):
                return watch.Response(404, b"", "text/plain", url, None)
            if "rss.arxiv.org" in url:
                return watch.Response(200, RSS.encode(), "application/rss+xml", url, None)
            work = _work(doi="https://doi.org/10.48550/arXiv.2611.01234")  # the arXiv paper again
            body = json.dumps({"results": [work, _work()], "meta": {"next_cursor": None}})
            return watch.Response(200, body.encode(), "application/json", url, None)
        crawler = watch.Crawler(get, pause=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = papers.collect(root, crawler, TODAY)
            ids = sorted(c["id"] for c in first["found"])
            self.assertEqual(ids, ["arxiv:2611.01234", "arxiv:2611.05678", "doi:10.1016/j.ijforecast.2026.10.003"])
            self.assertEqual(papers.collect(root, crawler, TODAY)["found"], [])
            self.assertEqual(len(papers.all_cards(root)), 3)


class SearchTests(unittest.TestCase):
    def setUp(self):
        def card(i, title, abstract, published="2024-05-01", pdf=True):
            return papers.make_card(id=f"doi:{i}", title=title, abstract=abstract, authors=["A"], published=published,
                                    venue="Journal", pdf_url="https://x/p.pdf" if pdf else None, found="2026-11-29")
        self.index = papers.PaperIndex([
            card(1, "Carry and the term structure of commodity futures", "We study backwardation in commodity futures."),
            card(2, "Pairs trading with cointegration", "A commodity pairs strategy.", published="2012-01-01"),
            card(3, "Predicting the World Cup", "Elo ratings and football.", pdf=False)])

    def test_all_words_must_match_before_any_word(self):
        self.assertEqual([c["id"] for c in self.index.search("commodity carry")], ["doi:1"])
        self.assertEqual({c["id"] for c in self.index.search("commodity elo")}, {"doi:1", "doi:2", "doi:3"})

    def test_filters_by_year_and_pdf(self):
        self.assertNotIn("doi:2", [c["id"] for c in self.index.search("pairs commodity", since=2020)])  # 2012 is left out
        self.assertEqual(self.index.search("World Cup", open_only=True), [])

    def test_no_words_no_results(self):
        self.assertEqual(self.index.search("  ?! "), [])


class _Catalogue:
    """A stand-in for OpenAlex: one work per month going back, paged by cursor."""

    def __init__(self, months, fail=(), page=200):
        self.months, self.fail, self.page, self.calls = months, set(fail), page, []

    def fetch(self, url):
        from urllib.parse import parse_qs, urlsplit
        q = parse_qs(urlsplit(url).query)
        flt = q["filter"][0]
        self.calls.append(flt)
        name = "journals" if "source.id" in flt else "search"
        lo = flt.split("from_publication_date:")[1].split(",")[0]
        hi = flt.split("to_publication_date:")[1].split(",")[0]
        if name in self.fail:
            return watch.Response(503, b"", "", url)
        ids = [m for m in self.months if lo <= m <= hi]
        start = int(q.get("cursor", ["*"])[0]) if q.get("cursor", ["*"])[0].isdigit() else 0
        works = [_work(id=f"https://openalex.org/W{name}{m}", doi=f"https://doi.org/10.1/{name}.{m}",
                       display_name=f"Prediction market forecasts {name} {m}", publication_date=m,
                       abstract_inverted_index={"prediction": [0], "markets": [1]})
                 for m in ids[start:start + self.page]]
        more = str(start + self.page) if start + self.page < len(ids) else None
        body = json.dumps({"meta": {"count": len(ids), "next_cursor": more}, "results": works}).encode()
        return watch.Response(200, body, "application/json", url)


class BackfillTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.months = [f"{y}-{m:02d}-15" for y in range(2020, 2027) for m in range(1, 13) if (y, m) < (2026, 10)]

    def tearDown(self):
        self.tmp.cleanup()

    def test_it_walks_back_to_the_floor_and_remembers_where_it_is(self):
        out = papers.backfill(self.root, _Catalogue(self.months), TODAY, credits=10**7, key="k", floor=date(2020, 1, 1))
        cards = papers.all_cards(self.root)
        self.assertEqual(len(cards), out["found"])
        self.assertEqual(len({c["id"] for c in cards}), len(cards))
        self.assertTrue(all(c["backfill"] for c in cards))
        self.assertTrue(all(s.get("done") for s in out["state"].values()))
        again = papers.backfill(self.root, _Catalogue(self.months), TODAY, credits=10**7, key="k", floor=date(2020, 1, 1))
        self.assertEqual(again["found"], 0)

    def test_the_budget_stops_it_and_the_next_run_continues(self):
        first = papers.backfill(self.root, _Catalogue(self.months), TODAY, credits=50, floor=date(2020, 1, 1))
        self.assertFalse(all(s.get("done") for s in first["state"].values()))
        got = {c["id"] for c in papers.all_cards(self.root)}
        for _ in range(40):
            papers.backfill(self.root, _Catalogue(self.months), TODAY, credits=400, floor=date(2020, 1, 1))
        done = papers.backfill(self.root, _Catalogue(self.months), TODAY, credits=400, floor=date(2020, 1, 1))
        self.assertTrue(all(s.get("done") for s in done["state"].values()))
        ids = {c["id"] for c in papers.all_cards(self.root)}
        self.assertEqual(len(ids), len(papers.all_cards(self.root)))
        self.assertTrue(got <= ids)

    def test_the_time_guard_stops_it_cleanly_and_saves_the_place(self):
        ticks = iter(range(0, 10000, 100))
        out = papers.backfill(self.root, _Catalogue(self.months), TODAY, credits=10**6, floor=date(2020, 1, 1),
                              seconds=4000, clock=lambda: next(ticks))
        self.assertFalse(all(s.get("done") for s in out["state"].values()))
        self.assertTrue((self.root / "papers" / "backfill.json").exists())
        self.assertGreater(out["found"], 0)

    def test_a_failed_request_keeps_the_place(self):
        out = papers.backfill(self.root, _Catalogue(self.months, fail={"search"}), TODAY, credits=10**6,
                              floor=date(2020, 1, 1))
        self.assertIn("why", out["queries"]["prediction-markets"])
        self.assertEqual(out["state"]["prediction-markets"]["before"], "2026-10-31")
        self.assertTrue(out["state"]["journals"].get("done"))

    def test_a_full_window_is_cut_in_half(self):
        crowd = _Catalogue([f"2026-10-{d:02d}" for d in range(1, 31)] * 100, page=200)
        out = papers.backfill(self.root, crowd, TODAY, credits=300, floor=date(2026, 10, 1))
        self.assertLess(out["state"]["journals"]["days"], 31)

    def test_old_papers_take_at_most_half_the_weekly_reads(self):
        card = lambda i, back: dict(papers.make_card(  # noqa: E731
            id=f"doi:{i}", title=f"Prediction markets study {i}", abstract="", authors=[f"A{i}"], pdf_url="https://x/p.pdf",
            venue="International Journal of Forecasting", found="2026-11-29"), **({"backfill": True} if back else {}))
        picks = papers.pick_to_read([card(i, i < 6) for i in range(12)], [], TODAY, per_week=6, min_score=0)
        self.assertEqual(len(picks), 6)
        self.assertEqual(sum(bool(c.get("backfill")) for c in picks), papers.BACKFILL_READS)


if __name__ == "__main__":
    unittest.main()
