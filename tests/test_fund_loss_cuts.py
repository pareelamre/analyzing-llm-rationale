"""Size follows proof (1% on trial, 10% proven), and losses are cut before they can sink the fund (owner, 2026-12-31)."""
from __future__ import annotations

import contextlib
import json
import shutil
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "scripts")]

import fund_cycle as cycle  # noqa: E402

from analyzing_llm_rationale import fund_ledger as ledger  # noqa: E402
from analyzing_llm_rationale import fund_orchestrator as orch  # noqa: E402
from analyzing_llm_rationale import fund_risk as risk  # noqa: E402
from analyzing_llm_rationale import fund_scorecard as sc  # noqa: E402

NAV = 10_000.0


def snap(positions=()):
    return {"nav_usd": NAV, "cash_usd": NAV, "positions": list(positions), "by_asset_class": {},
            "net_exposure_by_underlying": {}}


def curve(*values):
    return [(f"2026-12-{n + 1:02d}T00:00:00+00:00", v) for n, v in enumerate(values)]


def leg(iid, side, pnl=0.0, **extra):
    return {"instrument_id": iid, "side": side, "label": iid, "kind": "linear", "asset_class": "commodity", "quantity": 2.0,
            "mark": 100.0, "value_usd": 200.0, "collateral_usd": 200.0, "pnl_usd": pnl, "pair_key": "wti-natgas",
            "attribution": {"pairs_model": 1.0}, **extra}


class SizeFollowsProof(unittest.TestCase):
    def card(self, root=_ROOT):
        return {r["analyst"]: r for r in sc.scorecard(None, "fund", root)["strategies"]}

    def test_both_put_strategies_are_on_trial_at_one_percent(self):
        for analyst in ("put_premium", "weekly_put"):
            row = self.card()[analyst]
            self.assertEqual((row["status"], row["size"]), ("trial", "1.0% of the fund at risk per spread"), analyst)
        self.assertIn("65%", self.card()["put_premium"]["context"])

    def test_the_backtests_count_again_once_real_prices_support_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(_ROOT / "reports", Path(tmp) / "reports")
            path = Path(tmp) / "reports" / sc.CREDIT_REPORT
            path.write_text(json.dumps({"spreads": [{"paid": 82.0, "modelled": 100.0}]}))
            row = self.card(Path(tmp))["put_premium"]
            self.assertEqual((row["status"], row["size"]), ("proven", "10.0% of the fund at risk per spread"))
            path.unlink()  # no check of real prices: nothing is proven
            self.assertEqual(self.card(Path(tmp))["put_premium"]["status"], "trial")

    def test_a_trial_bet_risks_at_most_one_percent_whatever_kelly_says(self):
        inst = {"id": "kalshi:NEW", "label": "New", "venue": "kalshi", "asset_class": "event", "underlying": "kalshi:NEW",
                "currency": "USD", "multiplier": 1.0}
        s = orch.Signal(analyst="blend_model", instrument=inst, side="NO", price=0.94, edge=0.05, trust=0.25, kelly=0.9)
        [s], _ = sc.apply([s], {"strategies": list(self.card().values())})
        [order] = orch.plan(snap(), [s], {}, {})["orders"]
        self.assertAlmostEqual(order.quantity * order.price, 0.01 * NAV)

    def test_spreads_already_held_are_not_trimmed_to_the_new_size(self):
        held = [{"instrument_id": "nse_fo:BANKNIFTY:put_spread:2027-01-25:61500/59800", "side": "BULL", "label": "spread",
                 "kind": "option", "asset_class": "option", "quantity": 10.0, "mark": 95.0, "value_usd": 950.0,
                 "collateral_usd": 950.0, "pnl_usd": 0.0, "attribution": {"put_premium": 1.0}}]
        self.assertEqual(orch.plan(snap(held), [], {}, {}, risk_trims=True)["orders"], [])


class FundStop(unittest.TestCase):
    def test_it_trips_after_two_values_in_a_row_fifteen_percent_under_the_peak_and_stays_tripped(self):
        self.assertIsNone(risk.fund_stop(curve(100, 110, 110, 94, 93)))  # 93.5 is 15% under 110: one value below
        stop = risk.fund_stop(curve(110, 110, 93, 92, 109))
        self.assertEqual((stop["peak_usd"], stop["since"][:10]), (110, "2026-12-04"))

    def test_one_bad_value_does_not_trip_it(self):
        self.assertIsNone(risk.fund_stop(curve(100, 100, 50, 100, 50, 100)))
        self.assertIsNone(risk.fund_stop(curve(100, 100, 150, 100, 100)))  # nor does one false peak

    def test_only_the_owners_restart_clears_it_and_counts_afresh(self):
        values = curve(110, 110, 89, 88, 88)
        self.assertIsNotNone(risk.fund_stop(values))
        self.assertIsNone(risk.fund_stop(values, [{"at": "2026-12-04T00:00:00+00:00"}]))
        self.assertIsNotNone(risk.fund_stop(curve(110, 110, 89, 88, 88, 74, 73), [{"at": "2026-12-04T00:00:00+00:00"}]))

    def test_a_fund_that_falls_from_its_first_value_still_trips(self):
        self.assertEqual(risk.fund_stop(curve(100, 80, 80))["peak_usd"], 100)
        self.assertEqual(risk.fund_stop(curve(100, 0, 0))["peak_usd"], 100)
        self.assertIsNotNone(risk.fund_stop(curve(100, 95, 90, 85, 84)))  # a slow fall, no pair of highs

    def test_a_restart_time_without_a_zone_is_read_as_utc(self):
        self.assertIsNone(risk.fund_stop(curve(110, 110, 89, 88, 88), [{"at": "2026-12-04T00:00:00"}]))

    def test_it_sells_spreads_and_futures_but_not_prediction_bets_or_unpriced_positions(self):
        spread = leg("nse_fo:X", "BULL", kind="option", pair_key=None)
        bet = leg("kalshi:X", "NO", kind="binary", pair_key=None)
        orders = orch.stop_sales(snap([spread, leg("mcx:A", "LONG"), leg("mcx:B", "SHORT"), bet,
                                       leg("mcx:C", "LONG", pair_key="p2"), leg("mcx:D", "SHORT", pair_key="p2", mark=None)]),
                                 {"peak_usd": 11_000.0, "level_usd": 9_350.0, "since": "2026-12-31T00:00:00+00:00"})
        self.assertEqual([o.instrument["id"] for o in orders], ["nse_fo:X", "mcx:A", "mcx:B"])  # C waits for D: a leg is not sold alone
        self.assertIn("15%", orders[0].reason)


class PairLossCut(unittest.TestCase):
    def plan(self, pnl, **kw):
        held = [leg("mcx:CRUDEOILM", "SHORT"), leg("mcx:NATGASMINI", "LONG")]
        return orch.plan(snap(held), [], {}, {}, held_pairs={"wti-natgas": {"sessions": 3, "pnl_usd": pnl}}, **kw)

    def test_a_pair_that_has_lost_one_percent_of_the_fund_is_closed(self):
        self.assertEqual(self.plan(-99.0)["orders"], [])
        orders = self.plan(-100.0)["orders"]
        self.assertEqual({o.instrument["id"] for o in orders}, {"mcx:CRUDEOILM", "mcx:NATGASMINI"})
        self.assertTrue(orders[0].reason.startswith(orch.PAIR_CUT))

    def test_a_pair_the_owner_keeps_open_stays_open(self):
        out = self.plan(-150.0, owner_holds=[{"id": "h", "pair_key": "wti-natgas"}])
        self.assertEqual(out["orders"], [])
        self.assertIn(orch.PAIR_CUT, out["passed"][0]["reason"])

    def test_a_pair_with_an_unpriced_leg_waits_so_neither_leg_is_left_alone(self):
        held = [leg("mcx:CRUDEOILM", "SHORT"), leg("mcx:NATGASMINI", "LONG", mark=None)]
        out = orch.plan(snap(held), [], {}, {}, held_pairs={"wti-natgas": {"sessions": 3, "pnl_usd": -150.0}})
        self.assertEqual(out["orders"], [])
        self.assertIn("a leg has no price", out["passed"][0]["reason"])

    def test_losses_booked_by_rolling_the_contract_count(self):
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        ledger.ensure_schema(conn)
        ledger.open_fund(conn, cycle.FUND_ID, 10_000.0, now="2026-12-01T00:00:00+00:00")
        inst = {"id": "mcx:NATGASMINI", "label": "Natgas", "venue": "mcx", "asset_class": "commodity",
                "underlying": "natgas", "currency": "USD", "multiplier": 1.0}
        kw = {"pair_key": "wti-natgas", "attribution": {"pairs_model": 1.0}}
        ledger.buy(conn, cycle.FUND_ID, inst, "LONG", 1, 200.0, now="2026-12-02T00:00:00+00:00", **kw)
        ledger.sell(conn, cycle.FUND_ID, inst["id"], "LONG", 1, 140.0, purpose="roll", pair_key="wti-natgas",
                    now="2026-12-10T00:00:00+00:00")
        held = [leg("mcx:NATGASMINI", "LONG", pnl=-45.0, opened_at="2026-12-02T00:00:00+00:00")]
        self.assertAlmostEqual(cycle.pair_results(conn, held)["wti-natgas"], -105.0)
        # With one leg unpriced the pair's result is unknown, not the other leg's loss.
        held.append(leg("mcx:CRUDEOILM", "SHORT", mark=None, opened_at="2026-12-02T00:00:00+00:00"))
        self.assertEqual(cycle.pair_results(conn, held), {})

    def test_a_cut_pair_is_not_bought_again_at_once(self):
        s = orch.Signal(analyst="pairs_model", instrument={"id": "mcx:NATGASMINI", "label": "Natgas"}, side="LONG", price=0.0,
                        edge=0.1, trust=0.1, pair_key="wti-natgas")
        out = [{"pair_key": "wti-natgas", "ts": "2026-12-31T00:00:00+00:00", "by": "its loss limit"}]
        kept, left = cycle.keep_out([s], out, datetime(2027, 1, 2, tzinfo=timezone.utc))
        self.assertEqual((kept, len(left)), ([], 1))


class WholeCycle(unittest.TestCase):
    """fund_cycle.run() from a stored ledger to the published board, with the market feeds faked."""
    NOW = datetime(2027, 1, 4, 5, 0, tzinfo=timezone.utc)  # Monday 10:30 in India: options and MCX are open
    SPREAD = "nse_fo:BANKNIFTY:put_spread:2027-01-25:61500/59800"

    def run_cycle(self, tmp, *values):
        store, board = Path(tmp) / "fund.sqlite", Path(tmp) / "board.json"
        conn = sqlite3.connect(store)
        conn.row_factory = sqlite3.Row
        ledger.ensure_schema(conn)
        ledger.open_fund(conn, cycle.FUND_ID, 10_000.0, now="2026-12-01T00:00:00+00:00")
        spread = {"id": self.SPREAD, "label": "Bank Nifty spread", "venue": "nse_fo", "asset_class": "option",
                  "underlying": "india_equity", "currency": "USD", "multiplier": 1.0, "expiry": "2027-01-25",
                  "legs": [{"key": "x", "strike": 61500, "type": "PE", "quantity": -1}]}
        ledger.buy(conn, cycle.FUND_ID, spread, "BULL", 10, 95.0, attribution={"put_premium": 1.0},
                   now="2026-12-30T05:00:00+00:00")
        for n, value in enumerate(values):
            ledger.record_nav(conn, {"fund_id": cycle.FUND_ID, "nav_usd": value, "cash_usd": 9_050.0},
                              now=f"2027-01-0{n + 1}T00:00:00+00:00")
        conn.commit()
        conn.close()
        quote = {"bid": 20.0, "ask": 21.0, "last": 20.0, "at": self.NOW.isoformat(), "source": "last trade"}
        real_connect, opened = sqlite3.connect, []

        def connect(path):
            opened.append(real_connect(path))
            return opened[-1]
        fakes = {"STORE_PATH": store, "PAYLOAD_PATH": board, "CORRECTIONS_PATH": Path(tmp) / "none.json", "usd_inr": lambda: 88.0, "load_universe": lambda *_a: {},
                 "live_board": lambda *_a: ([], []), "fetch_quotes": lambda *_a, **_k: {}, "settle_expired": lambda *_a: [],
                 "settle_events": lambda *_a: [], "note_writer": lambda: None,
                 "options_cycle": lambda *_a, **_k: {"signals": [], "skipped": [], "values": {}, "quotes": {}, "sleeve": []}}
        with contextlib.ExitStack() as stack:
            for name, value in fakes.items():
                stack.enter_context(mock.patch.object(cycle, name, value))
            stack.enter_context(mock.patch.object(cycle.sqlite3, "connect", connect))
            stack.enter_context(mock.patch.object(cycle.fcash, "accrue", lambda *_a: {}))
            stack.enter_context(mock.patch.object(cycle.fh, "fetch_calendar", lambda *_a: {}))
            stack.enter_context(mock.patch.object(cycle.fo, "quote_source", lambda *_a, **_k: (None, "test")))
            stack.enter_context(mock.patch.object(cycle.fo, "structure_quotes", lambda *_a: {self.SPREAD: quote}))
            try:
                return cycle.run(self.NOW)
            finally:
                for c in opened:
                    c.close()

    def test_a_fund_past_its_stop_sells_its_spread_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_cycle(tmp, 11_000.0, 11_000.0, 9_300.0)  # and $9,250 now, under $9,350
            self.assertEqual(out["positions"], [])
            self.assertIn("fell 15% from its highest value", out["trades"][0]["note"])
            self.assertEqual(out["risk"]["stop"]["peak_usd"], 11_000.0)

    def test_a_fund_inside_its_stop_keeps_the_spread_to_expiry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_cycle(tmp, 10_000.0, 10_000.0, 9_300.0)
            self.assertEqual([p["instrument_id"] for p in out["positions"]], [self.SPREAD])
            self.assertIsNone(out["risk"]["stop"])


if __name__ == "__main__":
    unittest.main()
