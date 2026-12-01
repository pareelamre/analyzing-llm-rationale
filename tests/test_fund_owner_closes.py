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

    def _order(self, **kw):
        return orch.Order(**{"action": "buy", "instrument": {"id": "kalshi:KXX", "label": "X?", "venue": "kalshi"}, "side": "YES", "quantity": 100.0, "price": 0.40,
                             "purpose": "view", "attribution": {}, "facts": [], **kw})

    KALSHI = {"orderbook_fp": {"yes_dollars": [["0.3500", "30"], ["0.3800", "20"]], "no_dollars": [["0.5500", "40"], ["0.6000", "25"]]}}

    def _fill(self, order, book=None):
        with mock.patch.object(cycle.market_data, "fetch_kalshi_orderbook", return_value=book or self.KALSHI):
            return cycle.fill_at_depth([order])

    def test_a_buy_pays_the_average_of_the_asks_it_reaches(self):
        # YES asks are the mirror of NO bids: 25 at 40 cents, then 40 at 45. $19 buys 25 + 20.
        [order], missed = self._fill(self._order(quantity=47.5))
        self.assertEqual(missed, [])
        self.assertAlmostEqual(order.quantity, 25 + 9.0 / 0.45)
        self.assertAlmostEqual(order.notional, 19.0)
        self.assertAlmostEqual(order.price, 19.0 / 45)

    def test_a_buy_stops_where_the_price_stops_being_worth_paying(self):
        [order], _ = self._fill(self._order(limit=0.42))
        self.assertAlmostEqual((order.quantity, order.price), (25.0, 0.40))
        orders, [missed] = self._fill(self._order(limit=0.39))
        self.assertEqual(orders, [])
        self.assertIn("only $0.00 on offer", missed["reason"])
        # Under the smallest order it is not worth placing: 5 contracts at 40 cents is $2.
        thin = {"orderbook_fp": {"yes_dollars": [], "no_dollars": [["0.6000", "5"]]}}
        self.assertEqual(self._fill(self._order(), thin)[0], [])

    def test_an_exit_sells_into_the_bids_above_its_limit_and_keeps_the_rest(self):
        [order], _ = self._fill(self._order(action="sell", quantity=40.0, limit=0.37))
        self.assertAlmostEqual((order.quantity, order.price), (20.0, 0.38))
        [order], _ = self._fill(self._order(action="sell", quantity=40.0))  # a trim has no limit
        self.assertAlmostEqual(order.price, (20 * 0.38 + 20 * 0.35) / 40)

    def test_other_venues_pass_through_and_no_book_is_no_order(self):
        future = self._order(instrument={"id": "mcx:COPPER", "label": "Copper"}, side="LONG")
        self.assertEqual(cycle.fill_at_depth([future]), ([future], []))
        with mock.patch.object(cycle.market_data, "fetch_kalshi_orderbook", side_effect=cycle.market_data.MarketDataError("down")):
            orders, [missed] = cycle.fill_at_depth([self._order()])
        self.assertEqual(orders, [])
        self.assertIn("no order book", missed["reason"])

    def test_the_limits_are_the_entry_and_exit_bars(self):
        for prob in (0.1, 0.3, 0.6, 0.9):
            p = orch.buy_limit(prob)
            self.assertGreaterEqual(prob - p, orch.MIN_GAP - 1e-9)
            self.assertGreaterEqual((prob - p) / p - orch.EVENT_COST, orch.MIN_EDGE - 1e-9)
            bid = orch.sell_limit(prob)
            self.assertGreaterEqual(bid - prob, orch.MIN_GAP - 1e-9)
            self.assertGreaterEqual((bid - prob) / bid - orch.EVENT_COST, orch.MIN_EDGE - 1e-9)

    def test_a_planned_buy_carries_its_limit(self):
        signal = orch.Signal(analyst="blend_model", instrument={"id": "kalshi:KXX", "label": "X?", "venue": "kalshi", "asset_class": "event", "underlying": "kalshi:KXX"},
                             side="YES", price=0.40, edge=(0.6 - 0.4) / 0.4 - orch.EVENT_COST, trust=0.25, kelly=1 / 3)
        snap = {"nav_usd": 10_000.0, "cash_usd": 9_000.0, "positions": [], "by_asset_class": {}, "net_exposure_by_underlying": {}}
        [order] = orch.plan(snap, [signal], {}, {})["orders"]
        self.assertAlmostEqual(order.limit, orch.buy_limit(0.6))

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
