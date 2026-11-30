"""The weekly learning step: the blend changes only when a new fit wins on held-out markets (docs/fund.md)."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

try:
    import duckdb  # noqa: F401
    import numpy  # noqa: F401
    import sklearn  # noqa: F401

    _spec = importlib.util.spec_from_file_location("fund_learn", _ROOT / "scripts" / "fund_learn.py")
    learn = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(learn)
    HAVE = True
except ImportError:
    HAVE = False

CURRENT = {"coef": [0.7, 0.4, -0.3], "intercept": 0.17}


def _rows(n, weight, seed=1, per=3):
    """n markets: the outcome leans on the market and, by ``weight``, on the model."""
    rng, rows = random.Random(seed), []
    for i in range(n):
        m = rng.uniform(0.05, 0.95)
        p = rng.uniform(0.05, 0.95)
        z = (1 - weight) * math.log(m / (1 - m)) + weight * math.log(p / (1 - p)) * 1.6
        y = 1 if rng.random() < 1 / (1 + math.exp(-z)) else 0
        day = (date(2026, 9, 1) + timedelta(days=i // 4)).isoformat() + "T00:00:00+00:00"
        rows += [{"market": f"k:m{i}", "p": min(max(p + rng.uniform(-.02, .02), .02), .98), "m": m, "y": y, "resolved": day} for _ in range(per)]
    return rows


@unittest.skipUnless(HAVE, "needs duckdb, numpy and scikit-learn")
class LearnTests(unittest.TestCase):
    def test_the_held_out_markets_are_the_newest_and_never_fitted_on(self):
        rows = _rows(300, 0.3)
        fit, hold, _ = learn.split(rows)
        self.assertGreaterEqual(len({r["market"] for r in hold}), learn.MIN_HOLDOUT)
        self.assertFalse({r["market"] for r in fit} & {r["market"] for r in hold})
        self.assertLessEqual(max(r["resolved"] for r in fit), max(r["resolved"] for r in hold))

    def test_only_markets_settled_after_the_fit_in_use_are_held_out(self):
        rows = _rows(500, 0.3)
        days = sorted({r["resolved"][:10] for r in rows})
        since = days[-40]                              # four markets settle a day: 156 after it
        fit, hold, fresh = learn.split(rows, since)
        self.assertEqual(fresh, 156)
        self.assertTrue(all(r["resolved"][:10] > since for r in hold))
        self.assertEqual(len({r["market"] for r in hold}), 78)
        # Too few since the fit in use: nothing is held out, so nothing can be judged or adopted.
        fit, hold, fresh = learn.split(rows, days[-5])
        self.assertEqual((fresh, hold), (16, []))
        self.assertEqual(len(fit), len(rows))

    def test_too_few_new_markets_changes_nothing_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, blend, out = Path(tmp) / "s.duckdb", Path(tmp) / "fund_blend.json", Path(tmp) / "learning"
            rows = _rows(400, 0.9, seed=4, per=2)
            newest = max(r["resolved"] for r in rows)[:10]
            blend.write_text(json.dumps({"mode": "shadow", **CURRENT, "trained_on": {"resolved_through": newest}}))
            con = duckdb.connect(str(store))
            con.execute("""CREATE TABLE forecast_snapshot (platform TEXT, ident TEXT, key TEXT, model TEXT, model_probability DOUBLE,
                market_probability DOUBLE, outcome DOUBLE, resolved BOOLEAN, resolved_ts TIMESTAMP, domain TEXT)""")
            con.executemany("INSERT INTO forecast_snapshot VALUES (?,?,?,?,?,?,?,?,?,?)",
                            [("k", r["market"], f"{r['market']}_{i}", "qwen", r["p"], r["m"], float(r["y"]), True, r["resolved"], "crypto")
                             for i, r in enumerate(rows)])
            con.close()
            before = blend.read_text()
            with mock.patch.object(learn, "BLEND", blend), mock.patch.object(learn, "OUT", out):
                self.assertEqual(learn.main([str(store), "--today", "2026-12-20"]), 0)
            self.assertEqual(blend.read_text(), before)
            self.assertIn("0 markets settled since", (out / "latest.md").read_text())

    def test_a_market_counts_once_however_many_snapshots_it_has(self):
        rows = [{"market": "a", "p": .5, "m": .5, "y": 1}] * 9 + [{"market": "b", "p": .5, "m": .5, "y": 0}]
        self.assertEqual(learn.per_market(rows, lambda r: 0.5), {"a": .25, "b": .25})

    def test_a_fit_no_better_than_the_one_in_use_changes_nothing(self):
        rows = _rows(500, 0.05, seed=2)
        fit, hold, _ = learn.split(rows)
        model = learn._trainer().fit(fit)
        refit = {"coef": [float(c) for c in model.coef_[0]], "intercept": float(model.intercept_[0])}
        # Comparing a fit with itself can never adopt.
        self.assertFalse(learn.compare(refit, refit, hold)["adopt"])

    def test_a_clearly_better_fit_is_adopted(self):
        rows = _rows(800, 0.8, seed=3)
        fit, hold, _ = learn.split(rows)
        model = learn._trainer().fit(fit)
        refit = {"coef": [float(c) for c in model.coef_[0]], "intercept": float(model.intercept_[0])}
        bad = {"coef": [1.0, 0.0, 0.0], "intercept": 0.0}  # the price alone, which the model's odds now beat
        out = learn.compare(bad, refit, hold)
        self.assertTrue(out["adopt"])
        self.assertLess(out["brier_new"], out["brier_in_use"])

    def test_the_run_writes_the_blend_only_when_it_adopts_and_a_report_always(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, blend, out = Path(tmp) / "s.duckdb", Path(tmp) / "fund_blend.json", Path(tmp) / "learning"
            blend.write_text(json.dumps({"mode": "shadow", **CURRENT, "features": []}))
            con = duckdb.connect(str(store))
            con.execute("""CREATE TABLE forecast_snapshot (platform TEXT, ident TEXT, key TEXT, model TEXT, model_probability DOUBLE,
                market_probability DOUBLE, outcome DOUBLE, resolved BOOLEAN, resolved_ts TIMESTAMP, domain TEXT)""")
            rows = _rows(400, 0.9, seed=4, per=2)
            con.executemany("INSERT INTO forecast_snapshot VALUES (?,?,?,?,?,?,?,?,?,?)",
                            [("k", r["market"], f"{r['market']}_{i}", "qwen", r["p"], r["m"], float(r["y"]), True, r["resolved"], "crypto")
                             for i, r in enumerate(rows)])
            con.close()
            for dry, changed in ((True, False), (False, True)):
                with mock.patch.object(learn, "BLEND", blend), mock.patch.object(learn, "OUT", out):
                    before = blend.read_text()
                    self.assertEqual(learn.main([str(store), "--today", "2026-12-20", *(["--dry-run"] if dry else [])]), 0)
                self.assertEqual(blend.read_text() != before, changed)
            self.assertIn("What Foresea learned", (out / "latest.md").read_text())
            saved = json.loads(blend.read_text())
            self.assertEqual(saved["mode"], "shadow")  # everything but the numbers is kept
            self.assertEqual(saved["trained_on"]["markets"], 400)

    def test_only_recent_real_losses_are_listed(self):
        now = datetime(2026, 12, 1, tzinfo=timezone.utc)
        board = {"trades": [
            {"ts": "2026-11-30T10:00:00+00:00", "realized_pnl_usd": -20.0, "label": "A", "side": "YES", "purpose": "settlement", "attribution": {"blend_model": 1.0}},
            {"ts": "2026-11-30T10:00:00+00:00", "realized_pnl_usd": -2.0, "label": "small", "side": "NO", "purpose": "x", "attribution": {}},
            {"ts": "2026-10-01T10:00:00+00:00", "realized_pnl_usd": -90.0, "label": "old", "side": "NO", "purpose": "x", "attribution": {}}]}
        self.assertEqual([r["label"] for r in learn.fund_losses(board, now)], ["A"])


if __name__ == "__main__":
    unittest.main()
