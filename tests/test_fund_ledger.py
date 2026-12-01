from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzing_llm_rationale import fund_ledger as ledger  # noqa: E402

GOLD_MCX = {"id": "mcx:GOLDPETAL", "label": "Gold (MCX)", "venue": "mcx", "asset_class": "commodity",
            "underlying": "gold", "currency": "INR", "multiplier": 1.0, "key": "MCX_FO|1"}
GOLD_PERP = {"id": "kalshi_perp:KXGOLDPERP", "label": "Gold perp", "venue": "kalshi_perp", "asset_class": "commodity",
             "underlying": "gold", "currency": "USD", "multiplier": 1.0, "key": "KXGOLDPERP"}
EVENT = {"id": "kalshi:KXFED-26DEC", "label": "Fed cut", "venue": "kalshi", "asset_class": "event",
         "underlying": "kalshi:KXFED-26DEC", "currency": "USD", "multiplier": 1.0, "key": "KXFED-26DEC"}


class FundLedgerTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        ledger.ensure_schema(self.conn)
        ledger.open_fund(self.conn, "fund", 10_000.0)

    def test_a_long_rupee_future_is_worth_its_collateral_plus_profit_in_dollars(self):
        # 10 g of gold at Rs 12,000/g with USD/INR 100: $1,200 set aside.
        ledger.buy(self.conn, "fund", GOLD_MCX, "LONG", 10, 12_000.0, fx=100.0, attribution={"pairs_model": 1.0})
        snap = ledger.nav(self.conn, "fund", {"mcx:GOLDPETAL": {"bid": 12_300.0, "ask": 12_310.0}}, {"INR": 100.0})
        self.assertAlmostEqual(snap["cash_usd"], 8_800.0)
        # Rs 300/g x 10 g = Rs 3,000 = $30 at the long's bid.
        self.assertAlmostEqual(snap["positions"][0]["pnl_usd"], 30.0)
        self.assertAlmostEqual(snap["nav_usd"], 10_030.0)
        self.assertAlmostEqual(snap["unrealized_pnl_by_analyst"]["pairs_model"], 30.0)

    def test_a_short_hedge_offsets_the_long_and_nets_the_underlying(self):
        ledger.buy(self.conn, "fund", GOLD_MCX, "LONG", 10, 12_000.0, fx=100.0, attribution={"pairs_model": 1.0})
        ledger.buy(self.conn, "fund", GOLD_PERP, "SHORT", 300, 4.0, attribution={"orchestrator": 1.0}, purpose="hedge")
        quotes = {"mcx:GOLDPETAL": {"bid": 11_800.0, "ask": 11_810.0}, "kalshi_perp:KXGOLDPERP": {"bid": 3.92, "ask": 3.93}}
        snap = ledger.nav(self.conn, "fund", quotes, {"INR": 100.0})
        pnl = {p["instrument_id"]: p["pnl_usd"] for p in snap["positions"]}
        self.assertAlmostEqual(pnl["mcx:GOLDPETAL"], -20.0)
        # The short closes at the ask: (4.00 - 3.93) x 300 = $21.
        self.assertAlmostEqual(pnl["kalshi_perp:KXGOLDPERP"], 21.0)
        self.assertAlmostEqual(snap["net_exposure_by_underlying"]["gold"], 0.0)

    def test_selling_realizes_profit_and_returns_collateral(self):
        ledger.buy(self.conn, "fund", GOLD_PERP, "LONG", 100, 4.0, attribution={"a": 0.5, "b": 0.5})
        ledger.sell(self.conn, "fund", GOLD_PERP["id"], "LONG", 40, 4.5)
        account = self.conn.execute("SELECT cash, realized_pnl FROM fund_account").fetchone()
        self.assertAlmostEqual(account["realized_pnl"], 20.0)
        self.assertAlmostEqual(account["cash"], 10_000.0 - 400.0 + 160.0 + 20.0)
        held = ledger.positions(self.conn, "fund")[0]
        self.assertAlmostEqual(held["quantity"], 60)
        self.assertAlmostEqual(held["collateral_usd"], 240.0)
        snap = ledger.nav(self.conn, "fund", {}, {})
        self.assertEqual(snap["realized_pnl_by_analyst"], {"a": 10.0, "b": 10.0})

    def test_a_rupee_fill_without_its_rate_is_refused(self):
        with self.assertRaises(ledger.LedgerError):
            ledger.buy(self.conn, "fund", GOLD_MCX, "LONG", 10, 12_000.0)
        ledger.buy(self.conn, "fund", GOLD_MCX, "LONG", 10, 12_000.0, fx=100.0)
        with self.assertRaises(ledger.LedgerError):
            ledger.sell(self.conn, "fund", GOLD_MCX["id"], "LONG", 5, 12_500.0)
        self.assertEqual(ledger.nav(self.conn, "fund", {}, {"INR": 100.0})["positions"][0]["currency"], "INR")

    def _rupee_option_sold_at_one_rupee_per_dollar(self):
        spread = {"id": "nse_fo:BANKNIFTY:put_spread:x", "label": "Bank Nifty spread", "venue": "nse_fo",
                  "asset_class": "option", "underlying": "india_equity", "currency": "INR", "multiplier": 1.0,
                  "key": "BN", "legs": [{"kind": "PE", "strike": 59300, "qty": -1}, {"kind": "PE", "strike": 57000, "qty": 1}]}
        ledger.buy(self.conn, "fund", spread, "BULL", 19.0, 2060.68, fx=92.867, now="2026-11-16T08:00:00+00:00")
        ledger.record_nav(self.conn, ledger.nav(self.conn, "fund", {}, {"INR": 92.867}), now="2026-11-25T02:00:00+00:00")
        # The bug: a rupee sale booked at fx 1.0 (written straight to the ledger, as the old cycle did).
        held = self.conn.execute("SELECT * FROM fund_positions").fetchone()
        pnl = ledger.position_pnl_usd(held, 2155.02, 1.0, 6.75)
        coll = held["collateral_usd"] * 6.75 / held["quantity"]
        self.conn.execute("UPDATE fund_positions SET quantity = quantity - 6.75, collateral_usd = collateral_usd - ?",
                          (coll,))
        ledger._record(self.conn, "fund", {"id": spread["id"], "label": spread["label"]}, "BULL", "reduce",
                       quantity=6.75, price=2155.02, fx=1.0, notional_usd=coll + pnl, fee_usd=0.0,
                       cash_delta=coll + pnl, realized=pnl, attribution={"put_premium": 1.0}, purpose="trim",
                       pair_key=None, cycle_id="c", note="trim", note_source=None, evidence=(),
                       now="2026-11-25T04:01:11+00:00")
        snap = ledger.nav(self.conn, "fund", {}, {"INR": 92.867})
        ledger.record_nav(self.conn, snap, now="2026-11-25T04:01:11+00:00")
        return spread, pnl, coll

    def test_a_correction_rebooks_a_sale_at_its_real_rate_once(self):
        spread, wrong, coll = self._rupee_option_sold_at_one_rupee_per_dollar()
        before = self.conn.execute("SELECT cash, realized_pnl FROM fund_account").fetchone()
        fix = {"id": "fx-1", "trade_ts": "2026-11-25T04:01:11+00:00", "instrument_id": spread["id"], "fx": 92.867}
        done = ledger.reprice_trade(self.conn, "fund", fix, now="2026-11-25T12:00:00+00:00")
        right = 6.75 * 2155.02 / 92.867 - coll
        self.assertAlmostEqual(done["profit_usd"], right, places=3)
        self.assertAlmostEqual(done["delta_usd"], right - wrong, places=3)
        after = self.conn.execute("SELECT cash, realized_pnl FROM fund_account").fetchone()
        self.assertAlmostEqual(after["cash"] - before["cash"], right - wrong, places=6)
        self.assertAlmostEqual(after["realized_pnl"] - before["realized_pnl"], right - wrong, places=6)
        trade = self.conn.execute("SELECT * FROM fund_trades WHERE action = 'reduce'").fetchone()
        self.assertAlmostEqual(trade["realized_pnl_usd"], right, places=6)
        self.assertEqual(trade["fx"], 92.867)
        self.assertIn("Corrected 2026-11-25", trade["note"])
        navs = [r["nav_usd"] for r in self.conn.execute("SELECT nav_usd FROM fund_nav ORDER BY ts")]
        self.assertLess(abs(navs[1] - navs[0]), 20.0)  # the false jump is gone from the history
        self.assertIsNone(ledger.reprice_trade(self.conn, "fund", fix))
        self.assertEqual([c["id"] for c in ledger.corrections(self.conn, "fund")], ["fx-1"])

    def test_a_binary_side_is_marked_at_its_own_bid(self):
        ledger.buy(self.conn, "fund", EVENT, "NO", 100, 0.90)
        snap = ledger.nav(self.conn, "fund", {EVENT["id"]: {"yes_bid": 0.05, "no_bid": 0.93}}, {})
        self.assertAlmostEqual(snap["positions"][0]["pnl_usd"], 3.0)
        self.assertAlmostEqual(snap["nav_usd"], 10_003.0)

    def test_adding_merges_attribution_by_quantity(self):
        ledger.buy(self.conn, "fund", GOLD_PERP, "LONG", 100, 4.0, attribution={"index_model": 1.0})
        ledger.buy(self.conn, "fund", GOLD_PERP, "LONG", 300, 4.0, attribution={"finbert": 1.0})
        held = ledger.positions(self.conn, "fund")[0]
        self.assertIn('"finbert": 0.75', held["attribution_json"])
        self.assertIn('"index_model": 0.25', held["attribution_json"])

    def test_a_fill_the_cash_cannot_cover_changes_nothing(self):
        with self.assertRaises(ledger.LedgerError):
            ledger.buy(self.conn, "fund", GOLD_PERP, "LONG", 10_000, 4.0)
        self.assertEqual(ledger.positions(self.conn, "fund"), [])
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM fund_trades").fetchone()[0], 0)

    def test_an_unquoted_position_is_held_at_its_collateral(self):
        ledger.buy(self.conn, "fund", GOLD_PERP, "SHORT", 100, 4.0)
        snap = ledger.nav(self.conn, "fund", {}, {})
        self.assertAlmostEqual(snap["nav_usd"], 10_000.0)
        self.assertFalse(snap["positions"][0]["marked"])

    def test_shadow_predictions_keep_one_row_per_market_per_day(self):
        row = {"platform": "Kalshi", "ident": "KXA", "question": "A?", "model_probability": 0.4,
               "market_bid": 0.30, "market_ask": 0.32}

        class _Signal:
            instrument, side, price, edge = {"id": "kalshi:KXA"}, "YES", 0.32, 0.2

        ledger.record_predictions(self.conn, "fund", "blend_model", "shadow", [row], [], now="2026-11-09T08:00:00+00:00")
        ledger.record_predictions(self.conn, "fund", "blend_model", "shadow", [row], [_Signal()],
                                  now="2026-11-09T20:00:00+00:00")
        ledger.record_predictions(self.conn, "fund", "blend_model", "shadow", [row], [], now="2026-11-10T08:00:00+00:00")
        rows = self.conn.execute("SELECT day, side, market_probability FROM analyst_predictions ORDER BY day").fetchall()
        self.assertEqual([(r["day"], r["side"]) for r in rows], [("2026-11-09", "YES"), ("2026-11-10", None)])
        self.assertAlmostEqual(rows[0]["market_probability"], 0.31)

    def test_values_recorded_with_a_wrong_mark_are_moved_once_and_nothing_else_changes(self):
        for ts in ("2026-12-01T04:00:00+00:00", "2026-12-01T06:00:00+00:00", "2026-12-01T08:00:00+00:00", "2026-12-01T12:00:00+00:00"):
            ledger.record_nav(self.conn, ledger.nav(self.conn, "fund", {}, {}), now=ts)
        fix = {"id": "m", "kind": "mark", "instrument_id": EVENT["id"], "from_ts": "2026-12-01T05:00:00+00:00", "delta_usd": 301.12}
        # The market settled at 10:00, so the value recorded at 12:00 was already right.
        ledger.buy(self.conn, "fund", EVENT, "NO", 10, 0.9, now="2026-11-08T00:00:00+00:00")
        ledger.sell(self.conn, "fund", EVENT["id"], "NO", 10, 1.0, action="settle", now="2026-12-01T10:00:00+00:00")
        cash = ledger.account_cash(self.conn, "fund")
        done = ledger.remark_nav(self.conn, "fund", fix, now="2026-12-01T14:00:00+00:00")
        self.assertEqual(done["nav_points_moved"], 2)
        values = [r["nav_usd"] for r in self.conn.execute("SELECT nav_usd FROM fund_nav ORDER BY ts")]
        for got, want in zip(values, (10_000.0, 10_301.12, 10_301.12, 10_000.0)):
            self.assertAlmostEqual(got, want)
        self.assertEqual(ledger.account_cash(self.conn, "fund"), cash)
        self.assertIsNone(ledger.remark_nav(self.conn, "fund", fix, now="2026-12-01T16:00:00+00:00"))
        self.assertEqual([c["id"] for c in ledger.corrections(self.conn, "fund")], ["m"])

    def test_notes_and_evidence_are_kept_with_the_fill(self):
        ledger.buy(self.conn, "fund", GOLD_PERP, "LONG", 10, 4.0, note="Gold parity premium at 2.1 sd.",
                   note_source="model", evidence=[{"source": "pairs_model", "figure": "z=2.1"}])
        row = self.conn.execute("SELECT note, note_source, evidence_json, purpose FROM fund_trades").fetchone()
        self.assertEqual(row["note_source"], "model")
        self.assertIn("z=2.1", row["evidence_json"])
        self.assertEqual(row["purpose"], "view")


if __name__ == "__main__":
    unittest.main()
