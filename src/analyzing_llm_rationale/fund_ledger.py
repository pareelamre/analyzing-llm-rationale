"""The Foresea Fund's paper ledger: one USD account holding every kind of position.

Three kinds of position, valued differently (docs/fund.md):

- binary: a Yes/No event contract (Kalshi, Polymarket). It costs price x quantity and is worth
  the side's bid x quantity, as the agent accounts have always been marked.
- linear: a future or perpetual (NSE/BSE, MCX, Kalshi perps), long or short. Opening one sets
  aside its full notional in USD as collateral, so the fund never borrows; it is worth that
  collateral plus its profit, sign x (mark - entry) x quantity x multiplier, in USD at the
  current USD/INR for rupee contracts.
- option: a defined-risk option structure (fund_options), held as one position whose side says
  what it is for: BULL, BEAR, MOVE (a straddle) or RANGE (an iron condor). It costs its price x
  quantity, the most it can lose, and is worth its bid x quantity, in USD at the current rate.
  Its legs are kept in fund_instruments so it can be marked and settled later.

Every fill records why it happened: the analysts behind it and their weights (attribution),
its purpose (a view or a hedge), the trade note and whether that note is the model's own words
or the plain fact sheet, and the evidence the note may cite. Positions carry a quantity-weighted
attribution so profit and loss can be split back to the analysts that caused it.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

#: A position at or below this size is closed (float dust from partial fills).
MIN_QUANTITY = 1e-9
LINEAR_SIDES = ("LONG", "SHORT")
BINARY_SIDES = ("YES", "NO")
OPTION_SIDES = ("BULL", "BEAR", "MOVE", "RANGE")
#: Which way a position leans on its underlying; straddles and condors lean neither way.
DIRECTION = {"SHORT": -1.0, "BEAR": -1.0, "MOVE": 0.0, "RANGE": 0.0}


def _finite(x: float) -> bool:
    return x == x and abs(x) != float("inf")


class LedgerError(ValueError):
    pass


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS fund_account (
            fund_id TEXT PRIMARY KEY,
            starting_value REAL NOT NULL,
            cash REAL NOT NULL,
            realized_pnl REAL NOT NULL DEFAULT 0,
            fees_paid REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS fund_positions (
            fund_id TEXT NOT NULL,
            instrument_id TEXT NOT NULL,
            side TEXT NOT NULL,
            kind TEXT NOT NULL,
            venue TEXT NOT NULL,
            asset_class TEXT NOT NULL,
            underlying TEXT NOT NULL,
            key TEXT NOT NULL,
            label TEXT,
            currency TEXT NOT NULL,
            multiplier REAL NOT NULL,
            quantity REAL NOT NULL,
            entry_price REAL NOT NULL,
            collateral_usd REAL NOT NULL,
            attribution_json TEXT NOT NULL DEFAULT '{}',
            pair_key TEXT,
            opened_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (fund_id, instrument_id, side)
        );
        CREATE TABLE IF NOT EXISTS fund_trades (
            id TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            fund_id TEXT NOT NULL,
            cycle_id TEXT,
            instrument_id TEXT NOT NULL,
            label TEXT,
            side TEXT NOT NULL,
            action TEXT NOT NULL,
            purpose TEXT NOT NULL DEFAULT 'view',
            pair_key TEXT,
            quantity REAL NOT NULL,
            price REAL NOT NULL,
            fx REAL NOT NULL DEFAULT 1,
            notional_usd REAL NOT NULL,
            fee_usd REAL NOT NULL DEFAULT 0,
            cash_delta_usd REAL NOT NULL,
            realized_pnl_usd REAL NOT NULL DEFAULT 0,
            attribution_json TEXT NOT NULL DEFAULT '{}',
            note TEXT,
            note_source TEXT,
            evidence_json TEXT NOT NULL DEFAULT '[]'
        );
        CREATE TABLE IF NOT EXISTS analyst_predictions (
            fund_id TEXT NOT NULL,
            analyst TEXT NOT NULL,
            day TEXT NOT NULL,
            instrument_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            mode TEXT NOT NULL,
            label TEXT,
            probability REAL NOT NULL,
            market_probability REAL,
            side TEXT,
            price REAL,
            edge REAL,
            PRIMARY KEY (fund_id, analyst, day, instrument_id)
        );
        CREATE TABLE IF NOT EXISTS fund_instruments (
            fund_id TEXT NOT NULL,
            instrument_id TEXT NOT NULL,
            spec_json TEXT NOT NULL,
            PRIMARY KEY (fund_id, instrument_id)
        );
        CREATE TABLE IF NOT EXISTS shadow_fills (
            fund_id TEXT NOT NULL,
            analyst TEXT NOT NULL,
            key TEXT NOT NULL,
            instrument_id TEXT,
            label TEXT,
            side TEXT,
            ts TEXT NOT NULL,
            shares REAL NOT NULL,
            cost_usd REAL NOT NULL,
            fee_usd REAL NOT NULL,
            detail_json TEXT NOT NULL DEFAULT '{}',
            event_id TEXT,
            outcome INTEGER,
            settled_at TEXT,
            PRIMARY KEY (fund_id, analyst, key)
        );
        CREATE TABLE IF NOT EXISTS fund_nav (
            ts TEXT NOT NULL,
            fund_id TEXT NOT NULL,
            nav_usd REAL NOT NULL,
            cash_usd REAL NOT NULL,
            detail_json TEXT NOT NULL,
            PRIMARY KEY (fund_id, ts)
        );
        CREATE TABLE IF NOT EXISTS fund_interest (
            fund_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            amount_usd REAL NOT NULL,
            rate REAL NOT NULL,
            days INTEGER NOT NULL,
            base_usd REAL NOT NULL,
            PRIMARY KEY (fund_id, ts)
        );
        CREATE TABLE IF NOT EXISTS fund_corrections (
            id TEXT NOT NULL,
            fund_id TEXT NOT NULL,
            ts TEXT NOT NULL,
            trade_id TEXT NOT NULL,
            delta_usd REAL NOT NULL,
            detail_json TEXT NOT NULL,
            PRIMARY KEY (fund_id, id)
        );
    """)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _kind(side: str) -> str:
    side = side.upper()
    if side in LINEAR_SIDES:
        return "linear"
    if side in BINARY_SIDES:
        return "binary"
    if side in OPTION_SIDES:
        return "option"
    raise LedgerError(f"unknown side {side!r}")


def _usd(amount: float, currency: str, fx: float) -> float:
    """Convert ``amount`` in ``currency`` to USD; ``fx`` is units of that currency per USD."""
    if currency == "USD":
        return amount
    if not fx or fx <= 0:
        raise LedgerError(f"no USD rate for {currency}")
    return amount / fx


def _need_rate(currency: str, fx: float, what: str) -> None:
    """A non-dollar fill needs its own exchange rate: the default 1.0 would count each rupee
    as a dollar (on 2026-11-25 a Nifty Bank trim booked a $14,393 gain that way)."""
    if currency != "USD" and (not fx or fx <= 0 or fx == 1.0):
        raise LedgerError(f"{what}: no USD rate for {currency} (got {fx!r})")


def open_fund(conn: sqlite3.Connection, fund_id: str, starting_value: float, *, cash: Optional[float] = None,
              now: Optional[str] = None) -> None:
    ensure_schema(conn)
    if conn.execute("SELECT 1 FROM fund_account WHERE fund_id = ?", (fund_id,)).fetchone():
        raise LedgerError(f"fund {fund_id!r} already exists")
    ts = now or _now()
    conn.execute("INSERT INTO fund_account (fund_id, starting_value, cash, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                 (fund_id, starting_value, starting_value if cash is None else cash, ts, ts))


def _merge_attribution(old: Mapping[str, float], old_qty: float, new: Mapping[str, float], new_qty: float) -> dict[str, float]:
    total = old_qty + new_qty
    names = set(old) | set(new)
    merged = {n: (old.get(n, 0.0) * old_qty + new.get(n, 0.0) * new_qty) / total for n in names} if total > 0 else dict(new)
    norm = sum(merged.values())
    return {n: w / norm for n, w in merged.items() if w > 0} if norm > 0 else {}


def _record(conn: sqlite3.Connection, fund_id: str, instrument: Mapping[str, Any], side: str, action: str, *,
            quantity: float, price: float, fx: float, notional_usd: float, fee_usd: float, cash_delta: float,
            realized: float, attribution: Mapping[str, float], purpose: str, pair_key: Optional[str],
            cycle_id: Optional[str], note: Optional[str], note_source: Optional[str],
            evidence: Sequence[Mapping[str, Any]], now: str) -> str:
    trade_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO fund_trades (id, ts, fund_id, cycle_id, instrument_id, label, side, action, purpose, pair_key,"
        " quantity, price, fx, notional_usd, fee_usd, cash_delta_usd, realized_pnl_usd, attribution_json, note,"
        " note_source, evidence_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (trade_id, now, fund_id, cycle_id, instrument["id"], instrument.get("label"), side, action, purpose, pair_key,
         quantity, price, fx,
         notional_usd, fee_usd, cash_delta, realized, json.dumps(dict(attribution), sort_keys=True), note,
         note_source, json.dumps(list(evidence), sort_keys=True)))
    conn.execute("UPDATE fund_account SET cash = cash + ?, realized_pnl = realized_pnl + ?, fees_paid = fees_paid + ?,"
                 " updated_at = ? WHERE fund_id = ?", (cash_delta, realized, fee_usd, now, fund_id))
    return trade_id


def buy(conn: sqlite3.Connection, fund_id: str, instrument: Mapping[str, Any], side: str, quantity: float,
        price: float, *, fx: float = 1.0, fee_usd: float = 0.0, attribution: Mapping[str, float] = (),
        purpose: str = "view", pair_key: Optional[str] = None, cycle_id: Optional[str] = None,
        note: Optional[str] = None, note_source: Optional[str] = None,
        evidence: Sequence[Mapping[str, Any]] = (), action: str = "open", now: Optional[str] = None) -> str:
    """Open or add to ``side`` of ``instrument`` (a fund_universe.describe() dict or alike).

    Binary and option sides cost price x quantity; linear sides set aside their notional as
    collateral. Fails, changing nothing, if cash would go negative.
    """
    side = side.upper()
    kind = _kind(side)
    if quantity <= MIN_QUANTITY or price <= 0:
        raise LedgerError("a fill needs a positive quantity and price")
    currency = instrument.get("currency", "USD")
    _need_rate(currency, fx, instrument["id"])
    multiplier = float(instrument.get("multiplier") or 1.0)
    notional = _usd(price * quantity * multiplier, currency, fx)
    account = conn.execute("SELECT cash FROM fund_account WHERE fund_id = ?", (fund_id,)).fetchone()
    if account is None:
        raise LedgerError(f"no fund {fund_id!r}")
    if account["cash"] < notional + fee_usd - 1e-9:
        raise LedgerError(f"{instrument['id']}: needs ${notional + fee_usd:,.2f}, cash is ${account['cash']:,.2f}")
    ts = now or _now()
    attribution = dict(attribution or {})
    held = conn.execute("SELECT * FROM fund_positions WHERE fund_id = ? AND instrument_id = ? AND side = ?",
                        (fund_id, instrument["id"], side)).fetchone()
    if kind == "option":
        if not instrument.get("legs"):
            raise LedgerError(f"{instrument['id']}: an option structure needs its legs")
        conn.execute("INSERT OR REPLACE INTO fund_instruments (fund_id, instrument_id, spec_json) VALUES (?, ?, ?)",
                     (fund_id, instrument["id"], json.dumps(dict(instrument), sort_keys=True)))
    if held is None:
        conn.execute(
            "INSERT INTO fund_positions (fund_id, instrument_id, side, kind, venue, asset_class, underlying, key, label,"
            " currency, multiplier, quantity, entry_price, collateral_usd, attribution_json, pair_key, opened_at,"
            " updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (fund_id, instrument["id"], side, kind, instrument.get("venue", ""), instrument.get("asset_class", ""),
             instrument.get("underlying", ""), instrument.get("key", instrument["id"]), instrument.get("label"),
             currency, multiplier, quantity, price, notional, json.dumps(attribution, sort_keys=True), pair_key,
             ts, ts))
    else:
        total = held["quantity"] + quantity
        merged = _merge_attribution(json.loads(held["attribution_json"]), held["quantity"], attribution, quantity)
        conn.execute(
            "UPDATE fund_positions SET quantity = ?, entry_price = ?, collateral_usd = collateral_usd + ?,"
            " attribution_json = ?, updated_at = ? WHERE fund_id = ? AND instrument_id = ? AND side = ?",
            (total, (held["entry_price"] * held["quantity"] + price * quantity) / total, notional,
             json.dumps(merged, sort_keys=True), ts, fund_id, instrument["id"], side))
        action = "add" if action == "open" else action
    return _record(conn, fund_id, instrument, side, action, quantity=quantity, price=price, fx=fx,
                   notional_usd=notional, fee_usd=fee_usd, cash_delta=-(notional + fee_usd), realized=-fee_usd,
                   attribution=attribution, purpose=purpose, pair_key=pair_key, cycle_id=cycle_id, note=note,
                   note_source=note_source, evidence=evidence, now=ts)


def position_pnl_usd(position: Mapping[str, Any], mark: float, fx: float, quantity: Optional[float] = None) -> float:
    """Profit of ``quantity`` (default all) of a position at ``mark``, in USD."""
    qty = position["quantity"] if quantity is None else quantity
    if position["kind"] == "binary":
        return qty * mark - position["collateral_usd"] * qty / position["quantity"]
    if position["kind"] == "option":
        worth = _usd(qty * mark * position["multiplier"], position["currency"], fx)
        return worth - position["collateral_usd"] * qty / position["quantity"]
    sign = 1.0 if position["side"] == "LONG" else -1.0
    gain = sign * (mark - position["entry_price"]) * qty * position["multiplier"]
    return _usd(gain, position["currency"], fx)


def sell(conn: sqlite3.Connection, fund_id: str, instrument_id: str, side: str, quantity: float, price: float, *,
         fx: float = 1.0, fee_usd: float = 0.0, purpose: str = "view", pair_key: Optional[str] = None,
         cycle_id: Optional[str] = None, note: Optional[str] = None, note_source: Optional[str] = None,
         evidence: Sequence[Mapping[str, Any]] = (), action: Optional[str] = None,
         now: Optional[str] = None) -> str:
    """Reduce or close ``side`` of a held instrument at ``price``; realizes its share of profit."""
    side = side.upper()
    held = conn.execute("SELECT * FROM fund_positions WHERE fund_id = ? AND instrument_id = ? AND side = ?",
                        (fund_id, instrument_id, side)).fetchone()
    if held is None or held["quantity"] <= MIN_QUANTITY:
        raise LedgerError(f"no {side} position in {instrument_id}")
    _need_rate(held["currency"], fx, instrument_id)
    qty = min(quantity, held["quantity"])
    share = qty / held["quantity"]
    collateral = held["collateral_usd"] * share
    pnl = position_pnl_usd(held, price, fx, qty)
    ts = now or _now()
    remaining = held["quantity"] - qty
    if remaining <= MIN_QUANTITY:
        conn.execute("DELETE FROM fund_positions WHERE fund_id = ? AND instrument_id = ? AND side = ?",
                     (fund_id, instrument_id, side))
    else:
        conn.execute("UPDATE fund_positions SET quantity = ?, collateral_usd = collateral_usd - ?, updated_at = ?"
                     " WHERE fund_id = ? AND instrument_id = ? AND side = ?",
                     (remaining, collateral, ts, fund_id, instrument_id, side))
    instrument = {"id": instrument_id, "label": held["label"]}
    return _record(conn, fund_id, instrument, side, action or ("close" if remaining <= MIN_QUANTITY else "reduce"),
                   quantity=qty, price=price, fx=fx, notional_usd=collateral + pnl, fee_usd=fee_usd,
                   cash_delta=collateral + pnl - fee_usd, realized=pnl - fee_usd,
                   attribution=json.loads(held["attribution_json"]), purpose=purpose, pair_key=pair_key,
                   cycle_id=cycle_id, note=note, note_source=note_source, evidence=evidence, now=ts)


def instrument_spec(conn: sqlite3.Connection, fund_id: str, instrument_id: str) -> Optional[dict[str, Any]]:
    """The instrument an option position was opened with: its legs, expiry and index."""
    row = conn.execute("SELECT spec_json FROM fund_instruments WHERE fund_id = ? AND instrument_id = ?",
                       (fund_id, instrument_id)).fetchone()
    return json.loads(row[0]) if row else None


def positions(conn: sqlite3.Connection, fund_id: str) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(
        "SELECT * FROM fund_positions WHERE fund_id = ? AND quantity > ? ORDER BY asset_class, instrument_id",
        (fund_id, MIN_QUANTITY))]


def mark_for(position: Mapping[str, Any], quote: Optional[Mapping[str, Any]]) -> Optional[float]:
    """The price a position would close at: the bid for anything held long (a binary side
    included), the ask for a short; the last or mid price when the book is one-sided."""
    if not quote:
        return None
    if position["kind"] == "binary":
        return quote.get("no_bid" if position["side"] == "NO" else "yes_bid", quote.get("bid"))
    if position["kind"] == "option":
        return quote.get("bid")
    near = quote.get("bid") if position["side"] == "LONG" else quote.get("ask")
    return near if near is not None else (quote.get("last") if quote.get("last") is not None else quote.get("mid"))


def nav(conn: sqlite3.Connection, fund_id: str, quotes: Mapping[str, Mapping[str, Any]],
        fx: Mapping[str, float]) -> dict[str, Any]:
    """Account value at ``quotes`` (by instrument id), with exposure and P&L split by asset
    class, underlying and analyst. An unquoted position is held at its collateral."""
    account = conn.execute("SELECT * FROM fund_account WHERE fund_id = ?", (fund_id,)).fetchone()
    if account is None:
        raise LedgerError(f"no fund {fund_id!r}")
    rows, value, by_class, exposure, by_analyst = [], account["cash"], {}, {}, {}
    for pos in positions(conn, fund_id):
        rate = fx.get(pos["currency"], 1.0)
        mark = mark_for(pos, quotes.get(pos["instrument_id"]))
        pnl = position_pnl_usd(pos, mark, rate) if mark is not None else 0.0
        worth = pos["collateral_usd"] + pnl
        value += worth
        by_class[pos["asset_class"]] = by_class.get(pos["asset_class"], 0.0) + worth
        sign = DIRECTION.get(pos["side"], 1.0)
        exposure[pos["underlying"]] = exposure.get(pos["underlying"], 0.0) + sign * pos["collateral_usd"]
        for analyst, weight in json.loads(pos["attribution_json"]).items():
            by_analyst[analyst] = by_analyst.get(analyst, 0.0) + weight * pnl
        rows.append({**{k: pos[k] for k in ("instrument_id", "label", "side", "kind", "venue", "asset_class",
                                            "underlying", "quantity", "entry_price", "collateral_usd", "pair_key",
                                            "opened_at", "currency", "multiplier")},
                     "mark": mark, "value_usd": round(worth, 4), "pnl_usd": round(pnl, 4), "marked": mark is not None,
                     "awaiting_result": bool((quotes.get(pos["instrument_id"]) or {}).get("awaiting_result")),
                     "attribution": json.loads(pos["attribution_json"])})
    realized_by_analyst = {}
    for trade in conn.execute("SELECT attribution_json, realized_pnl_usd FROM fund_trades WHERE fund_id = ?"
                              " AND realized_pnl_usd != 0", (fund_id,)):
        for analyst, weight in json.loads(trade["attribution_json"]).items():
            realized_by_analyst[analyst] = realized_by_analyst.get(analyst, 0.0) + weight * trade["realized_pnl_usd"]
    return {
        "fund_id": fund_id, "nav_usd": round(value, 4), "cash_usd": round(account["cash"], 4),
        "starting_value": account["starting_value"], "realized_pnl_usd": round(account["realized_pnl"], 4),
        "positions": rows, "by_asset_class": {k: round(v, 4) for k, v in by_class.items()},
        "net_exposure_by_underlying": {k: round(v, 4) for k, v in exposure.items()},
        "unrealized_pnl_by_analyst": {k: round(v, 4) for k, v in by_analyst.items()},
        "realized_pnl_by_analyst": {k: round(v, 4) for k, v in realized_by_analyst.items()},
    }



def reprice_trade(conn: sqlite3.Connection, fund_id: str, correction: Mapping[str, Any], *,
                  now: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Re-book a sale that was recorded at the wrong exchange rate, once per correction id.

    ``correction`` names the trade (``trade_ts`` and ``instrument_id``, a sale) and the rate it
    should have used (``fx``, units of its currency per USD). The trade's profit, the cash it
    returned, the account's realized profit and every fund value recorded since are moved by
    the difference; the trade's note says so. Returns what changed, or None when the
    correction was applied before or names no trade.
    """
    cid = str(correction["id"])
    if conn.execute("SELECT 1 FROM fund_corrections WHERE fund_id = ? AND id = ?", (fund_id, cid)).fetchone():
        return None
    trade = conn.execute("SELECT * FROM fund_trades WHERE fund_id = ? AND ts = ? AND instrument_id = ?"
                         " AND action IN ('reduce', 'close')",
                         (fund_id, correction["trade_ts"], correction["instrument_id"])).fetchone()
    if trade is None:
        return None
    spec = conn.execute("SELECT kind, currency FROM fund_positions WHERE fund_id = ? AND instrument_id = ?",
                        (fund_id, trade["instrument_id"])).fetchone()
    kind = spec["kind"] if spec else _kind(trade["side"])
    fx_old, fx_new = float(trade["fx"] or 1.0), float(correction["fx"])
    if fx_new <= 0:
        raise LedgerError(f"correction {cid}: the rate must be positive")
    pnl_old = trade["realized_pnl_usd"] + trade["fee_usd"]
    collateral = trade["notional_usd"] - pnl_old
    if kind == "option":
        pnl_new = trade["notional_usd"] * fx_old / fx_new - collateral
    elif kind == "linear":
        pnl_new = pnl_old * fx_old / fx_new
    else:
        raise LedgerError(f"correction {cid}: {kind} sides are priced in dollars")
    delta = pnl_new - pnl_old
    ts = now or _now()
    note = (trade["note"] or "") + (f" [Corrected {ts[:10]}: first booked without its exchange rate (profit"
                                    f" ${pnl_old:,.2f}); re-booked at {fx_new:g} per USD: ${pnl_new:,.2f}.]")
    conn.execute("UPDATE fund_trades SET fx = ?, notional_usd = notional_usd + ?, cash_delta_usd = cash_delta_usd + ?,"
                 " realized_pnl_usd = realized_pnl_usd + ?, note = ? WHERE id = ?",
                 (fx_new, delta, delta, delta, note.strip(), trade["id"]))
    conn.execute("UPDATE fund_account SET cash = cash + ?, realized_pnl = realized_pnl + ?, updated_at = ?"
                 " WHERE fund_id = ?", (delta, delta, ts, fund_id))
    moved = conn.execute("UPDATE fund_nav SET nav_usd = nav_usd + ?, cash_usd = cash_usd + ? WHERE fund_id = ?"
                         " AND ts >= ?", (delta, delta, fund_id, trade["ts"])).rowcount
    detail = {"id": cid, "trade_ts": trade["ts"], "instrument_id": trade["instrument_id"], "fx_was": fx_old,
              "fx": fx_new, "profit_was_usd": round(pnl_old, 4), "profit_usd": round(pnl_new, 4),
              "delta_usd": round(delta, 4), "nav_points_moved": moved, "reason": correction.get("reason")}
    conn.execute("INSERT INTO fund_corrections (id, fund_id, ts, trade_id, delta_usd, detail_json) VALUES (?, ?, ?, ?, ?, ?)",
                 (cid, fund_id, ts, trade["id"], delta, json.dumps(detail, sort_keys=True)))
    return detail


def remark_nav(conn: sqlite3.Connection, fund_id: str, correction: Mapping[str, Any], *,
               now: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Move the fund values recorded while a position carried a wrong mark, once per correction id.

    ``correction`` names the position (``instrument_id``), when the wrong mark began (``from_ts``) and
    by how much the fund was off (``delta_usd``). Every value recorded from then until the market
    settled, or until now, is moved; no trade, cash or profit changes. Returns what changed, or
    None when it was applied before or no value was recorded."""
    cid, ts = str(correction["id"]), now or _now()
    if conn.execute("SELECT 1 FROM fund_corrections WHERE fund_id = ? AND id = ?", (fund_id, cid)).fetchone():
        return None
    delta = float(correction["delta_usd"])
    if not _finite(delta):
        raise LedgerError(f"correction {cid}: the amount must be finite")
    row = conn.execute("SELECT MIN(ts) AS t FROM fund_trades WHERE fund_id = ? AND instrument_id = ? AND action = 'settle'"
                       " AND ts >= ?", (fund_id, correction["instrument_id"], correction["from_ts"])).fetchone()
    until = min(ts, row["t"]) if row["t"] else ts
    moved = conn.execute("UPDATE fund_nav SET nav_usd = nav_usd + ? WHERE fund_id = ? AND ts >= ? AND ts < ?",
                         (delta, fund_id, correction["from_ts"], until)).rowcount
    if not moved:
        return None
    detail = {"id": cid, "instrument_id": correction["instrument_id"], "from_ts": correction["from_ts"], "until_ts": until,
              "delta_usd": round(delta, 4), "nav_points_moved": moved, "reason": correction.get("reason")}
    conn.execute("INSERT INTO fund_corrections (id, fund_id, ts, trade_id, delta_usd, detail_json) VALUES (?, ?, ?, ?, ?, ?)",
                 (cid, fund_id, ts, "", delta, json.dumps(detail, sort_keys=True)))
    return detail


def corrections(conn: sqlite3.Connection, fund_id: str) -> list[dict[str, Any]]:
    """Every correction applied to the ledger, oldest first."""
    return [{**json.loads(r["detail_json"]), "applied": r["ts"]} for r in conn.execute(
        "SELECT ts, detail_json FROM fund_corrections WHERE fund_id = ? ORDER BY ts", (fund_id,))]


def account_cash(conn: sqlite3.Connection, fund_id: str) -> float:
    row = conn.execute("SELECT cash FROM fund_account WHERE fund_id = ?", (fund_id,)).fetchone()
    return float(row["cash"]) if row else 0.0


def credit_interest(conn: sqlite3.Connection, fund_id: str, amount: float, *, rate: float, days: int, base: float,
                    now: str) -> None:
    """Add interest on idle cash (fund_cash) to the account's cash, and record it on its own.

    It is not a trade: it never touches realized profit, positions or any analyst's attribution."""
    if amount < 0 or not _finite(amount):
        raise LedgerError(f"interest must be zero or more (got {amount!r})")
    conn.execute("INSERT INTO fund_interest (fund_id, ts, amount_usd, rate, days, base_usd) VALUES (?, ?, ?, ?, ?, ?)",
                 (fund_id, now, amount, rate, days, base))
    conn.execute("UPDATE fund_account SET cash = cash + ?, updated_at = ? WHERE fund_id = ?", (amount, now, fund_id))


def last_interest(conn: sqlite3.Connection, fund_id: str) -> Optional[dict[str, Any]]:
    row = conn.execute("SELECT * FROM fund_interest WHERE fund_id = ? ORDER BY ts DESC LIMIT 1", (fund_id,)).fetchone()
    return dict(row) if row else None


def interest_total(conn: sqlite3.Connection, fund_id: str) -> float:
    row = conn.execute("SELECT COALESCE(SUM(amount_usd), 0) AS t FROM fund_interest WHERE fund_id = ?", (fund_id,)).fetchone()
    return float(row["t"])


def record_predictions(conn: sqlite3.Connection, fund_id: str, analyst: str, mode: str,
                       rows: Sequence[Mapping[str, Any]], signals: Sequence[Any], *, now: Optional[str] = None) -> int:
    """Keep an analyst's probability for each market, one per market per day (the latest), with
    the trade it would have made, so shadow analysts build a gradable record."""
    ts = now or _now()
    would = {s.instrument["id"]: s for s in signals}
    n = 0
    for row in rows:
        iid = f"{str(row.get('platform') or 'kalshi').lower()}:{row.get('ident')}"
        bid, ask = row.get("market_bid"), row.get("market_ask")
        mid = (float(bid) + float(ask)) / 2 if bid is not None and ask is not None else row.get("market_probability")
        s = would.get(iid)
        conn.execute(
            "INSERT OR REPLACE INTO analyst_predictions (fund_id, analyst, day, instrument_id, ts, mode, label,"
            " probability, market_probability, side, price, edge) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (fund_id, analyst, ts[:10], iid, ts, mode, row.get("question"), float(row["model_probability"]), mid,
             s.side if s else None, s.price if s else None, s.edge if s else None))
        n += 1
    return n


def record_nav(conn: sqlite3.Connection, snapshot: Mapping[str, Any], *, now: Optional[str] = None) -> None:
    conn.execute("INSERT OR REPLACE INTO fund_nav (ts, fund_id, nav_usd, cash_usd, detail_json) VALUES (?, ?, ?, ?, ?)",
                 (now or _now(), snapshot["fund_id"], snapshot["nav_usd"], snapshot["cash_usd"],
                  json.dumps(dict(snapshot), sort_keys=True, default=str)))
