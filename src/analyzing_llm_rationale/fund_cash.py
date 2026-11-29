"""What the Foresea Fund's idle cash earns.

Cash waits for proven trades, which are few, so the owner asked (2026-11-29) that money not sit
still: "retaining cash only if necessary, otherwise put our money to work". Idle cash above a small
buffer is treated as held in three-month US Treasury bills, the safest place it can wait: interest
accrues daily at FRED's bill rate (DTB3) less ``SPREAD``. This is a paper fund: no bill is bought,
nothing can lose, and the interest is credited to cash, kept in its own ledger table and shown apart
from the trading results, which it must never be mistaken for.
"""
from __future__ import annotations

import csv
import io
import sqlite3
from datetime import date, datetime
from typing import Any, Callable, Optional

import requests

from analyzing_llm_rationale import fund_ledger as ledger

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv"
SERIES = "DTB3"
USER_AGENT = "Foresea/fund-cash (+https://foresea.ink)"
#: Percentage points below the bill rate, for what it would cost to hold bills.
SPREAD = 0.10
#: Cash kept ready for trades earns nothing.
BUFFER_USD = 500.0
#: A gap in the runs (an outage) accrues at most this many days, and a rate this old is not used.
MAX_DAYS = 7


def bill_rate(*, http_get: Callable[..., Any] = requests.get) -> Optional[tuple[date, float]]:
    """(day, percent a year) of FRED's newest three-month bill rate, or None if it can't be read."""
    try:
        resp = http_get(FRED, params={"id": SERIES}, timeout=30, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
    except requests.RequestException:
        return None
    latest = None
    for row in csv.reader(io.StringIO(resp.text)):
        try:
            latest = (date.fromisoformat(row[0]), float(row[1]))
        except (IndexError, ValueError):
            continue
    return latest


def accrue(conn: sqlite3.Connection, fund_id: str, now: datetime,
           rate_fn: Callable[[], Optional[tuple[date, float]]] = bill_rate) -> dict[str, Any]:
    """Credit the interest for the whole days since the last accrual; returns the board's summary.

    The first call only starts the clock. With no readable rate, the last accrued one stands in for up
    to MAX_DAYS; after that nothing accrues until a rate can be read again."""
    last = ledger.last_interest(conn, fund_id)
    quoted = rate_fn()
    if quoted and (now.date() - quoted[0]).days > MAX_DAYS:
        quoted = None
    if last is None:
        ledger.credit_interest(conn, fund_id, 0.0, rate=quoted[1] if quoted else 0.0, days=0, base=0.0, now=now.isoformat())
        return summary(conn, fund_id)
    days = min(MAX_DAYS, (now.date() - datetime.fromisoformat(last["ts"]).date()).days)
    if days >= 1:
        rate = quoted[1] if quoted else float(last["rate"])
        base = max(0.0, ledger.account_cash(conn, fund_id) - BUFFER_USD)
        if rate > SPREAD and base > 0:
            ledger.credit_interest(conn, fund_id, base * (rate - SPREAD) / 100.0 * days / 365.0, rate=rate, days=days,
                                   base=base, now=now.isoformat())
    return summary(conn, fund_id)


def summary(conn: sqlite3.Connection, fund_id: str) -> dict[str, Any]:
    last = ledger.last_interest(conn, fund_id)
    return {"earned_usd": round(ledger.interest_total(conn, fund_id), 2), "rate": last["rate"] if last else None,
            "less": SPREAD, "buffer_usd": BUFFER_USD, "series": f"FRED {SERIES}",
            "last": last["ts"] if last else None,
            "note": "Paper interest on idle cash as if held in 3-month T-bills; not a trading result."}
