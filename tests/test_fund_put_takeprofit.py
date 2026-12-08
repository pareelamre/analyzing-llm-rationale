from __future__ import annotations

import importlib.util
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

_spec = importlib.util.spec_from_file_location("fund_put_takeprofit_eval", _ROOT / "scripts" / "fund_put_takeprofit_eval.py")
tp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tp)

from analyzing_llm_rationale import fund_options as fo  # noqa: E402

H = tp.H


def _spread(short: float = 9_900.0, wing: float = 9_400.0) -> fo.Structure:
    legs = [fo.Leg(f"PE{short:g}", "PE", short, -1), fo.Leg(f"PE{wing:g}", "PE", wing, 1)]
    return fo.Structure("put_spread", "BULL", legs, const=short - wing)


def _half(mid: float, _forward: float) -> float:
    return max(0.5, 0.01 * mid)


def _index(levels: list[float], vol: float = 20.0) -> "tp.Index":
    closes = [(date(2020, 1, 1) + timedelta(days=k), lv) for k, lv in enumerate(levels)]

    def entry(i: int) -> dict:
        s = _spread()
        spot = closes[i][1]
        q = s.quote(tp.leg_quotes(s, spot, vol, H, _half))
        return {"structure": s, "cost": q["ask"]}

    return tp.Index("test", closes, lambda i: vol, entry, _half, 0)


class TakeProfitTests(unittest.TestCase):
    def test_holding_to_expiry_matches_the_published_return(self):
        ix = _index([10_000.0] * (2 * H + 1))
        held = tp.simulate(ix, None)
        self.assertEqual([t["sessions"] for t in held], [H, H])
        entry = ix.entry(0)
        self.assertAlmostEqual(held[0]["return"], tp.nifty.net_return(entry, 10_000.0), places=5)
        self.assertFalse(any(t["early"] for t in held))

    def test_a_rally_closes_the_spread_early_and_the_next_one_is_sold_that_close(self):
        levels = [10_000.0] + [11_500.0] * (3 * H)
        took = tp.simulate(_index(levels), tp.TAKE)
        first = took[0]
        self.assertTrue(first["early"])
        self.assertLess(first["sessions"], H)
        self.assertEqual(took[1]["sold"], first["closed"])

    def test_an_early_close_keeps_at_least_half_the_most_after_paying_charges_twice(self):
        levels = [10_000.0] + [11_500.0] * (3 * H)
        ix = _index(levels)
        s, cost = ix.entry(0)["structure"], ix.entry(0)["cost"]
        took = tp.simulate(ix, tp.TAKE)
        self.assertGreaterEqual(took[0]["return"], tp.TAKE * tp.max_net(s, cost) - 1e-9)
        self.assertAlmostEqual(tp.early_net(cost + 10.0, cost), (10.0 - 2 * 0.02 * cost) / cost)

    def test_a_fall_is_held_to_expiry_and_loses(self):
        levels = [10_000.0] + [9_200.0] * (H + 2)
        took = tp.simulate(_index(levels), tp.TAKE)
        self.assertFalse(took[0]["early"])
        self.assertLess(took[0]["return"], 0)

    def test_the_verdict_needs_a_gain_on_every_index_and_no_much_deeper_fall(self):
        key = f"fund_at_{int(tp.SHARE * 100)}pct_risk"

        def g(hold: float, take: float, fall_h: float = -0.1, fall_t: float = -0.1) -> dict:
            return {"hold": {"mean_yearly_sum": hold, key: {"largest_fall": fall_h}},
                    "take": {"mean_yearly_sum": take, key: {"largest_fall": fall_t}}}

        self.assertEqual(tp.verdict({"a": g(0.5, 0.52), "b": g(0.4, 0.45)}, [0.001, 0.05]), "GO")
        self.assertEqual(tp.verdict({"a": g(0.5, 0.505), "b": g(0.4, 0.45)}, [0.001, 0.05]), "NO-GO")
        self.assertEqual(tp.verdict({"a": g(0.5, 0.52), "b": g(0.4, 0.45)}, [-0.001, 0.05]), "NO-GO")
        self.assertEqual(tp.verdict({"a": g(0.5, 0.52, -0.10, -0.13), "b": g(0.4, 0.45)}, [0.001, 0.05]), "NO-GO")

    def test_a_spread_whose_credit_cannot_beat_its_charges_is_held_to_expiry(self):
        ix = _index([10_000.0] + [11_500.0] * (2 * H))
        far = _spread(8_000.0, 7_500.0)
        ix = ix._replace(entry=lambda i: {"structure": far, "cost": far.quote(tp.leg_quotes(far, 10_000.0, 20.0, H, _half))["ask"]})
        self.assertLessEqual(tp.max_net(far, ix.entry(0)["cost"]), 0)
        self.assertFalse(tp.simulate(ix, tp.TAKE)[0]["early"])

    def test_yearly_sums_count_a_trade_in_the_year_it_closes(self):
        trades = [{"sold": "2020-12-20", "closed": "2021-01-10", "return": 0.1},
                  {"sold": "2021-01-10", "closed": "2021-02-01", "return": -0.05}]
        self.assertEqual(tp.yearly(trades), {2021: 0.05})


if __name__ == "__main__":
    unittest.main()
