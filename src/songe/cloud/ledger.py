"""Every cloud call, in Songe's store: what was sent, what it cost.

One row per call (or per call refused before sending), so a Dream record
can list what left the machine and the night's spending can be capped. A
night runs from noon to noon in local time, so a Dream that crosses
midnight stays in one night.
"""

from __future__ import annotations

import sqlite3
import time

SCHEMA = """CREATE TABLE IF NOT EXISTS cloud_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    night TEXT NOT NULL,
    dream TEXT,
    purpose TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    sent INTEGER NOT NULL,
    ok INTEGER NOT NULL,
    error TEXT,
    sent_chars INTEGER NOT NULL DEFAULT 0,
    preview TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    cost_usd REAL,
    cost_source TEXT NOT NULL DEFAULT 'unknown'
)"""

PREVIEW_CHARS = 240


def night_key(at: float | None = None) -> str:
    """Noon to noon, local time: the night a call belongs to."""
    at = time.time() if at is None else at
    # Not below 0: Windows' localtime refuses negative times (a test clock).
    return time.strftime("%Y-%m-%d", time.localtime(max(at - 12 * 3600, 0)))


def _exists(db) -> bool:
    return bool(
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cloud_calls'"
        ).fetchone()
    )


def record(store, **row) -> int:
    row.setdefault("at", time.time())
    row.setdefault("night", night_key(row["at"]))
    row["preview"] = (row.get("preview") or "")[:PREVIEW_CHARS]
    columns = ",".join(row)
    with store.connect() as db:
        db.execute(SCHEMA)
        cursor = db.execute(
            f"INSERT INTO cloud_calls ({columns}) VALUES ({','.join('?' * len(row))})",
            tuple(row.values()),
        )
        return cursor.lastrowid


def reserve(
    store,
    *,
    row: dict,
    estimated_cost: float | None = None,
    budget_usd: float | None = None,
    budget_calls: int | None = None,
    check_budget: bool = True,
    money_fmt=None,
) -> tuple[int | None, str | None]:
    """Atomically check budget and reserve a cloud_calls row in BEGIN IMMEDIATE."""
    at = row.get("at")
    if at is None:
        at = time.time()
    night = row.get("night") or night_key(at)
    base = {
        "at": at,
        "night": night,
        "dream": row.get("dream"),
        "purpose": row["purpose"],
        "provider": row["provider"],
        "model": row["model"],
        "sent_chars": row.get("sent_chars", 0),
        "preview": (row.get("preview") or "")[:PREVIEW_CHARS],
    }

    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(SCHEMA)

        if check_budget and budget_usd is not None:
            spent_usd = db.execute(
                "SELECT COALESCE(SUM(COALESCE(cost_usd, 0.0)), 0.0) FROM cloud_calls WHERE night=? AND sent=1",
                (night,),
            ).fetchone()[0]
            left = max(0.0, float(budget_usd) - float(spent_usd or 0.0))
            est = float(estimated_cost or 0.0)
            if est > left:
                fmt = money_fmt or (lambda v: f"${v:.2f}")
                reason = (
                    f"tonight's budget of {fmt(budget_usd)} would be passed"
                    f" ({fmt(left)} left)"
                )
                refused = {
                    **base,
                    "sent": 0,
                    "ok": 0,
                    "error": f"not sent: {reason}",
                    "cost_usd": None,
                    "cost_source": "unknown",
                }
                cols = ",".join(refused)
                db.execute(
                    f"INSERT INTO cloud_calls ({cols}) VALUES ({','.join('?' * len(refused))})",
                    tuple(refused.values()),
                )
                return None, reason

        if check_budget and budget_calls is not None:
            counted_calls = db.execute(
                "SELECT COUNT(*) FROM cloud_calls WHERE night=? AND sent=1 AND purpose!='test'",
                (night,),
            ).fetchone()[0]
            if int(counted_calls) >= int(budget_calls):
                reason = f"tonight's {budget_calls} calls are used up"
                refused = {
                    **base,
                    "sent": 0,
                    "ok": 0,
                    "error": f"not sent: {reason}",
                    "cost_usd": None,
                    "cost_source": "unknown",
                }
                cols = ",".join(refused)
                db.execute(
                    f"INSERT INTO cloud_calls ({cols}) VALUES ({','.join('?' * len(refused))})",
                    tuple(refused.values()),
                )
                return None, reason

        reserved = {
            **base,
            "sent": 1,
            "ok": 0,
            "error": None,
            "cost_usd": float(estimated_cost or 0.0) if budget_usd is not None else 0.0,
            "cost_source": "estimate" if budget_usd is not None else "subscription",
        }
        cols = ",".join(reserved)
        cursor = db.execute(
            f"INSERT INTO cloud_calls ({cols}) VALUES ({','.join('?' * len(reserved))})",
            tuple(reserved.values()),
        )
        return cursor.lastrowid, None


def finalize(store, row_id: int | None, **fields) -> None:
    """Update a reserved cloud_calls row with final outcome and accounting fields."""
    if row_id is None or not fields:
        return
    allowed = {
        "sent",
        "ok",
        "error",
        "prompt_tokens",
        "completion_tokens",
        "cost_usd",
        "cost_source",
        "model",
    }
    updates = {k: v for k, v in fields.items() if k in allowed}
    if not updates:
        return
    assignments = ", ".join(f"{k}=?" for k in updates)
    with store.connect() as db:
        if not _exists(db):
            return
        db.execute(
            f"UPDATE cloud_calls SET {assignments} WHERE id=?",
            (*updates.values(), row_id),
        )


def calls(store, *, night=None, dream=None, since=None, until=None, limit=200):
    """Calls, oldest first, filtered by night, Dream id or time window."""
    where, args = [], []
    if night is not None:
        where.append("night=?")
        args.append(night)
    if dream is not None and since is not None:
        # A Dream's own calls, and untagged ones made while it ran.
        where.append("(dream=? OR (dream IS NULL AND at>=? AND at<=?))")
        args += [dream, since, until if until is not None else time.time()]
    elif dream is not None:
        where.append("dream=?")
        args.append(dream)
    elif since is not None:
        where.append("at>=? AND at<=?")
        args += [since, until if until is not None else time.time()]
    query = "SELECT * FROM cloud_calls"
    if where:
        query += " WHERE " + " AND ".join(where)
    query += " ORDER BY id DESC LIMIT ?"
    try:
        with store.connect() as db:
            if not _exists(db):
                return []
            found = [dict(r) for r in db.execute(query, (*args, limit))]
    except sqlite3.Error:
        return []
    for row in found:
        row["sent"], row["ok"] = bool(row["sent"]), bool(row["ok"])
    return list(reversed(found))


def spent(store, night=None) -> dict:
    """The night's calls and cost. cost_known is False when some sent call's
    cost is unknown (rows from before every call was priced); estimated when
    some cost is a list price or Songe's cautious estimate, not the provider's."""
    night = night or night_key()
    sent = [c for c in calls(store, night=night, limit=100000) if c["sent"]]
    unknown = [c for c in sent if c["ok"] and c["cost_usd"] is None]
    return {
        "estimated": any(c["cost_source"] in ("list", "estimate") for c in sent),
        "unknown_tokens": {"prompt": sum(c["prompt_tokens"] or 0 for c in unknown),
                           "completion": sum(c["completion_tokens"] or 0 for c in unknown)},
        "night": night,
        "calls": len(sent),
        # What a calls-per-night budget counts: sent calls but the probe's.
        "calls_counted": sum(1 for c in sent if c["purpose"] != "test"),
        "usd": round(sum(c["cost_usd"] or 0.0 for c in sent), 6),
        "cost_known": all(c["cost_usd"] is not None for c in sent if c["ok"]),
        "tokens": sum((c["prompt_tokens"] or 0) + (c["completion_tokens"] or 0) for c in sent),
    }


def counted(store, night=None) -> int:
    """What a calls-per-night budget counts: the night's sent calls but the probe's."""
    try:
        with store.connect() as db:
            if not _exists(db):
                return 0
            return db.execute("SELECT COUNT(*) FROM cloud_calls WHERE night=? AND sent=1 AND purpose!='test'",
                              (night or night_key(),)).fetchone()[0]
    except sqlite3.Error:
        return 0


def timed_out_twice(store, provider) -> bool:
    """The provider's last two calls tonight both timed out."""
    try:
        with store.connect() as db:
            if not _exists(db):
                return False
            last = db.execute("SELECT error FROM cloud_calls WHERE night=? AND provider=? AND sent=1"
                              " ORDER BY id DESC LIMIT 2", (night_key(), provider)).fetchall()
    except sqlite3.Error:
        return False
    return len(last) == 2 and all("did not answer in" in (e or "") for (e,) in last)


def latest_night(store):
    """The most recent night with any call, or None."""
    try:
        with store.connect() as db:
            if not _exists(db):
                return None
            row = db.execute("SELECT night FROM cloud_calls ORDER BY id DESC LIMIT 1").fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def forget_previews(db) -> None:
    """`songe forget`: what was sent goes; the night's spending stays."""
    if _exists(db):
        db.execute("UPDATE cloud_calls SET preview='', error=NULL")
