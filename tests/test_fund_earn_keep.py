"""Earn your keep: an analyst whose bets lose enough opens nothing new until it recovers (docs/fund.md, 2026-11-30)."""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzing_llm_rationale import fund_orchestrator as orch  # noqa: E402

NOW = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
NAV = 10_000.0


def _signal(analyst="blend_model"):
    inst = {"id": "kalshi:KX", "label": "Bet"}
    return orch.Signal(analyst=analyst, instrument=inst, side="YES", price=0.4, edge=0.1, trust=1.0, kelly=0.2)


class KeepTests(unittest.TestCase):
    def _run(self, total, paused=None, analyst="blend_model"):
        return orch.earn_your_keep([_signal(analyst)], {analyst: total}, {}, NAV, paused or {}, NOW)

    def test_a_small_loss_does_not_pause(self):
        kept, held, state = self._run(-49.0)
        self.assertEqual((len(kept), held, state), (1, [], {}))

    def test_half_a_percent_of_the_fund_pauses_new_bets(self):
        kept, held, state = self._run(-50.0)
        self.assertEqual(kept, [])
        self.assertIn("blend_model", state)
        self.assertIn("no new bets", held[0]["reason"])

    def test_it_stays_paused_until_the_smaller_loss_and_keeps_its_start(self):
        paused = {"blend_model": {"since": "2026-11-20T00:00:00+00:00"}}
        kept, _held, state = self._run(-30.0, paused)
        self.assertEqual((kept, state["blend_model"]["since"]), ([], "2026-11-20T00:00:00+00:00"))
        kept, _held, state = self._run(-19.0, paused)
        self.assertEqual((len(kept), state), (1, {}))

    def test_closed_and_open_profit_count_together(self):
        kept, _h, state = orch.earn_your_keep([_signal()], {"blend_model": -30.0}, {"blend_model": -25.0}, NAV, {}, NOW)
        self.assertEqual((kept, list(state)), ([], ["blend_model"]))

    def test_proven_strategies_are_not_judged_here(self):
        kept, held, state = self._run(-500.0, analyst="put_premium")
        self.assertEqual((len(kept), held, state), (1, [], {}))

    def test_no_side_under_five_cents_is_bought(self):
        self.assertEqual(orch.PRICE_BAND[0], 0.05)


if __name__ == "__main__":
    unittest.main()
