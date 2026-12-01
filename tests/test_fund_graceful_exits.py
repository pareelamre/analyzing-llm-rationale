"""Graceful exits from prediction-market positions that have lost half their price (docs/fund.md, 2026-11-29)."""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from analyzing_llm_rationale import fund_ledger as ledger  # noqa: E402
from analyzing_llm_rationale import fund_orchestrator as orch  # noqa: E402

_spec = importlib.util.spec_from_file_location("fund_cycle", _ROOT / "scripts" / "fund_cycle.py")
cycle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cycle)

NOW = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)


def _pos(**kw):
    base = {"instrument_id": "kalshi:KXTEST", "side": "NO", "label": "Test?", "kind": "binary", "quantity": 100.0,
            "entry_price": 0.90, "mark": 0.40, "attribution": {"event_model": 1.0}}
    base.update(kw)
    return base


def _snap(*positions):
    return {"positions": list(positions)}


class RuleTests(unittest.TestCase):
    def test_one_check_watches_and_a_second_one_an_hour_later_sells(self):
        orders, watch = orch.graceful_exits(_snap(_pos()), {}, NOW)
        self.assertEqual(orders, [])
        self.assertIn("kalshi:KXTEST|NO", watch)
        # Too soon: the same cycle dispatched again by hand is not a second check.
        orders, again = orch.graceful_exits(_snap(_pos()), watch, NOW + timedelta(minutes=10))
        self.assertEqual(orders, [])
        self.assertEqual(again["kalshi:KXTEST|NO"]["since"], watch["kalshi:KXTEST|NO"]["since"])
        [order], _ = orch.graceful_exits(_snap(_pos()), again, NOW + timedelta(hours=2))
        self.assertEqual((order.action, order.purpose, order.quantity, order.price), ("sell", "exit", 100.0, 0.40))

    def test_a_side_that_recovers_leaves_the_watch(self):
        _, watch = orch.graceful_exits(_snap(_pos()), {}, NOW)
        orders, watch = orch.graceful_exits(_snap(_pos(mark=0.60)), watch, NOW + timedelta(hours=2))
        self.assertEqual((orders, watch), ([], {}))
        orders, _ = orch.graceful_exits(_snap(_pos()), {}, NOW + timedelta(hours=4))
        self.assertEqual(orders, [])  # it starts the two checks again

    def test_the_level_is_half_the_entry_price(self):
        self.assertIn("kalshi:KXTEST|NO", orch.graceful_exits(_snap(_pos(mark=0.45)), {}, NOW)[1])
        self.assertEqual(orch.graceful_exits(_snap(_pos(mark=0.46)), {}, NOW)[1], {})

    def test_pennies_holds_options_pairs_and_unpriced_sides_are_left_alone(self):
        snap = _snap(_pos(mark=0.01), _pos(instrument_id="kalshi:B", mark=None),
                     _pos(instrument_id="kalshi:C", kind="option"), _pos(instrument_id="kalshi:D", kind="linear"),
                     _pos(instrument_id="kalshi:E"))
        _, watch = orch.graceful_exits(snap, {}, NOW, owner_holds=[{"instrument_id": "kalshi:E"}])
        self.assertEqual(watch, {})


class CycleTests(unittest.TestCase):
    def test_an_exit_order_is_booked_at_its_price_inside_the_books_check(self):
        conn = sqlite3.connect(":memory:")
        ledger.ensure_schema(conn)
        ledger.open_fund(conn, cycle.FUND_ID, 10_000.0)
        inst = {"id": "kalshi:KXTEST", "label": "Test?", "venue": "kalshi", "asset_class": "event", "kind": "binary",
                "underlying": "kalshi:KXTEST", "currency": "USD", "multiplier": 1.0}
        ledger.buy(conn, cycle.FUND_ID, inst, "NO", 100.0, 0.90, attribution={"event_model": 1.0}, purpose="view",
                   cycle_id="c", now=NOW.isoformat(), note="n")
        quotes = {"kalshi:KXTEST": {"mark": 0.40, "bid": 0.40, "ask": 0.42, "no_bid": 0.40}}
        snap = ledger.nav(conn, cycle.FUND_ID, quotes, {})
        for p in snap["positions"]:
            p["mark"] = 0.40
        orders, _ = orch.graceful_exits(snap, {"kalshi:KXTEST|NO": {"since": (NOW - timedelta(hours=2)).isoformat()}}, NOW)
        self.assertEqual(len(orders), 1)
        with mock.patch.object(cycle, "note_writer", return_value=None), \
                mock.patch.object(cycle, "accounting_check", return_value=None):
            done, missed = cycle.place_orders(conn, orders, snap, quotes, {}, NOW, NOW.isoformat())
        self.assertEqual((len(done), missed), (1, []))
        self.assertAlmostEqual(ledger.nav(conn, cycle.FUND_ID, {}, {})["cash_usd"], 10_000 - 90.0 + 40.0 - 100 * 0.07 * 0.4 * 0.6, places=2)  # Kalshi's fee on the sale
        self.assertEqual(conn.execute("SELECT purpose FROM fund_trades ORDER BY ts DESC, rowid DESC LIMIT 1").fetchone()[0], "exit")

    def test_a_market_left_is_not_bought_again_for_a_month(self):
        board = {"exited": [{"instrument_id": "kalshi:KXTEST", "side": "NO", "ts": (NOW - timedelta(days=5)).isoformat()},
                            {"instrument_id": "kalshi:OLD", "side": "NO", "ts": (NOW - timedelta(days=40)).isoformat()}]}
        exits = cycle.recent_exits(board, NOW)
        self.assertEqual([e["instrument_id"] for e in exits], ["kalshi:KXTEST"])
        sig = lambda iid: orch.Signal(analyst="blend_model", instrument={"id": iid, "label": iid}, side="YES", price=0.4,  # noqa: E731
                                      edge=0.1, trust=1.0, kelly=0.2)
        kept, left = cycle.keep_out([sig("kalshi:KXTEST"), sig("kalshi:NEW")], exits, NOW)
        self.assertEqual([s.instrument["id"] for s in kept], ["kalshi:NEW"])
        self.assertIn("graceful exit", left[0]["reason"])


if __name__ == "__main__":
    unittest.main()
