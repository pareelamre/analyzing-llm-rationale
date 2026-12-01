"""Positions the owner asked to close (docs/fund.md, "Owner closes", 2026-12-01)."""
from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from analyzing_llm_rationale import fund_orchestrator as orch  # noqa: E402

_spec = importlib.util.spec_from_file_location("fund_cycle", _ROOT / "scripts" / "fund_cycle.py")
cycle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cycle)

CLOSE = {"id": "close-x", "instrument_id": "kalshi:KXX", "side": "NO", "requested_at": "2026-12-01T08:55:00+00:00", "reason": "Owner: close it."}


def _pos(**kw):
    return {"instrument_id": "kalshi:KXX", "side": "NO", "label": "X?", "kind": "binary", "quantity": 100.0, "entry_price": 0.9, "mark": 0.91,
            "opened_at": "2026-11-08T23:10:50+00:00", "attribution": {"agent_transfer": 1.0}, **kw}


class OwnerCloseTests(unittest.TestCase):
    def test_it_sells_all_of_it_at_the_average_bid(self):
        [order], waiting = orch.owner_closes({"positions": [_pos()]}, [CLOSE], {"kalshi:KXX|NO": {"quantity": 100.0, "price": 0.905}})
        self.assertEqual((order.action, order.side, order.quantity, order.price, waiting), ("sell", "NO", 100.0, 0.905, []))

    def test_it_leaves_other_sides_later_bets_and_unlisted_markets_alone(self):
        fills = {"kalshi:KXX|NO": {"quantity": 100.0, "price": 0.905}}
        for pos in (_pos(side="YES"), _pos(opened_at="2026-12-02T04:01:00+00:00"), _pos(instrument_id="kalshi:OTHER"), _pos(kind="option", side="NO")):
            self.assertEqual(orch.owner_closes({"positions": [pos]}, [CLOSE], fills), ([], []))

    def test_a_thin_book_sells_what_it_takes_and_an_empty_or_closed_one_waits(self):
        [order], _ = orch.owner_closes({"positions": [_pos()]}, [CLOSE], {"kalshi:KXX|NO": {"quantity": 40.0, "price": 0.9}})
        self.assertEqual(order.quantity, 40.0)
        for pos, fills in ((_pos(), {}), (_pos(awaiting_result=True), {"kalshi:KXX|NO": {"quantity": 100.0, "price": 0.9}})):
            orders, [waiting] = orch.owner_closes({"positions": [pos]}, [CLOSE], fills)
            self.assertEqual((orders, waiting["instrument"]), ([], "kalshi:KXX"))

    def test_the_book_is_walked_on_both_venues(self):
        with mock.patch.object(cycle.market_data, "fetch_kalshi_orderbook",
                               return_value={"orderbook_fp": {"no_dollars": [["0.8000", "60"], ["0.9000", "50"]], "yes_dollars": [["0.0500", "9"]]}}):
            fill = cycle.exit_fill(_pos())
        self.assertAlmostEqual(fill["price"], (50 * 0.9 + 50 * 0.8) / 100)
        self.assertAlmostEqual(fill["quantity"], 100)
        with mock.patch.object(cycle.market_data, "fetch_polymarket", return_value={"token_id": "t"}), \
                mock.patch.object(cycle.market_data, "fetch_polymarket_orderbook",
                                  return_value={"bids": [{"price": "0.02", "size": "500"}], "asks": [{"price": "0.10", "size": "30"}, {"price": "0.09", "size": "20"}]}):
            fill = cycle.exit_fill(_pos(instrument_id="polymarket:x"))
        self.assertAlmostEqual(fill["quantity"], 50)  # only 50 NO are bid for
        self.assertAlmostEqual(fill["price"], (20 * 0.91 + 30 * 0.90) / 50)

    def test_a_futures_leg_is_closed_at_its_mark_with_its_pair(self):
        leg = _pos(instrument_id="mcx:COPPER", side="SHORT", kind="linear", mark=1167.7, entry_price=1153.85, pair_key="copper-aluminium", opened_at="2026-12-01T04:01:14+00:00")
        other = {**leg, "side": "LONG", "opened_at": "2026-11-16T08:01:17+00:00"}
        close = {**CLOSE, "instrument_id": "mcx:COPPER", "side": "SHORT"}
        [order], waiting = cycle.owner_close_orders({"positions": [leg, other]}, [close])
        self.assertEqual((order.side, order.price, order.pair_key, waiting), ("SHORT", 1167.7, "copper-aluminium", []))

    def test_no_book_means_no_sale(self):
        with mock.patch.object(cycle.market_data, "fetch_kalshi_orderbook", side_effect=cycle.market_data.MarketDataError("down")):
            orders, waiting = cycle.owner_close_orders({"positions": [_pos()]}, [CLOSE])
        self.assertEqual((orders, len(waiting)), ([], 1))

    def test_the_listed_closes_are_complete(self):
        closes = json.loads((_ROOT / "configs" / "fund_owner_actions.json").read_text())["closes"]
        for c in closes:
            self.assertTrue(c["id"] and c["side"] in ("YES", "NO", "LONG", "SHORT") and c["requested_at"])

    def test_a_closed_market_is_kept_out_with_the_reason(self):
        signal = mock.Mock(instrument={"id": "kalshi:KXX", "label": "X?"})
        kept, [left] = cycle.keep_out([signal], [{"instrument_id": "kalshi:KXX", "ts": "2026-12-01T10:00:00+00:00", "by": "the owner's instruction"}], None)
        self.assertEqual(kept, [])
        self.assertIn("by the owner's instruction", left["reason"])


if __name__ == "__main__":
    unittest.main()
