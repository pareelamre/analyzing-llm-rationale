"""Interest on the fund's idle cash (docs/fund.md, 2026-11-29)."""
from __future__ import annotations

import sqlite3
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyzing_llm_rationale import fund_cash as fcash  # noqa: E402
from analyzing_llm_rationale import fund_ledger as ledger  # noqa: E402

FUND = "f"
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
TODAY = NOW.date()


def rate(pct, day=TODAY):
    return lambda: (day, pct)


class InterestTests(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        ledger.ensure_schema(self.conn)
        ledger.open_fund(self.conn, FUND, 10_000.0, cash=6_500.0)

    def test_the_first_call_only_starts_the_clock(self):
        out = fcash.accrue(self.conn, FUND, NOW, rate(4.16))
        self.assertEqual(out["earned_usd"], 0.0)
        self.assertEqual(ledger.account_cash(self.conn, FUND), 6_500.0)

    def test_idle_cash_above_the_buffer_earns_the_rate_less_the_spread_for_each_day(self):
        fcash.accrue(self.conn, FUND, NOW, rate(4.10))
        later = NOW + timedelta(days=2)
        out = fcash.accrue(self.conn, FUND, later, rate(4.10, later.date()))
        want = 6_000.0 * 0.04 * 2 / 365
        self.assertAlmostEqual(out["earned_usd"], round(want, 2))
        self.assertAlmostEqual(ledger.account_cash(self.conn, FUND), 6_500.0 + want, places=6)
        # Two runs on one day earn once, and the interest is not trading profit.
        fcash.accrue(self.conn, FUND, later + timedelta(hours=2), rate(4.10, later.date()))
        self.assertAlmostEqual(ledger.account_cash(self.conn, FUND), 6_500.0 + want, places=6)
        self.assertEqual(self.conn.execute("SELECT realized_pnl FROM fund_account").fetchone()[0], 0.0)

    def test_no_rate_uses_the_last_one_and_a_long_gap_is_capped(self):
        fcash.accrue(self.conn, FUND, NOW, rate(4.10))
        out = fcash.accrue(self.conn, FUND, NOW + timedelta(days=30), lambda: None)
        self.assertAlmostEqual(out["earned_usd"], round(6_000.0 * 0.04 * 7 / 365, 2))

    def test_a_stale_quote_or_small_cash_earns_nothing(self):
        fcash.accrue(self.conn, FUND, NOW, rate(0.0))
        stale = rate(4.1, NOW.date() - timedelta(days=30))
        self.assertEqual(fcash.accrue(self.conn, FUND, NOW + timedelta(days=3), stale)["earned_usd"], 0.0)
        self.conn.execute("UPDATE fund_account SET cash = 300 WHERE fund_id = ?", (FUND,))
        fresh = rate(4.1, (NOW + timedelta(days=5)).date())
        self.assertEqual(fcash.accrue(self.conn, FUND, NOW + timedelta(days=5), fresh)["earned_usd"], 0.0)

    def test_a_negative_amount_is_refused(self):
        with self.assertRaises(ledger.LedgerError):
            ledger.credit_interest(self.conn, FUND, -1.0, rate=4.0, days=1, base=1.0, now="x")


if __name__ == "__main__":
    unittest.main()
