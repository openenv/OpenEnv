"""Reference migration and grading for the SQL Dedupe environment.

The reference result is computed from a pristine copy of the episode's database that
the agent never touches, so the agent cannot read or edit what it is graded against.
"""

import sqlite3

USERS = "SELECT id, email, name, created_at FROM users ORDER BY id"
ORDERS = "SELECT id, user_id, total_cents, placed_at FROM orders ORDER BY id"
ADDRESSES = "SELECT id, user_id, line FROM addresses ORDER BY id"


def reference_migrate(db: sqlite3.Connection) -> None:
    rows = db.execute(
        "SELECT id, email, name, created_at FROM users WHERE email IS NOT NULL ORDER BY id"
    ).fetchall()
    groups: dict[str, list[tuple]] = {}
    for row in rows:
        groups.setdefault(row[1].strip().lower(), []).append(row)
    for email, members in groups.items():
        keep = members[0]
        name = next((m[2] for m in members if m[2]), keep[2])
        created = min((m[3] for m in members if m[3] is not None), default=None)
        for dup in (m[0] for m in members[1:]):
            db.execute(
                "UPDATE orders SET user_id = ? WHERE user_id = ?", (keep[0], dup)
            )
            db.execute(
                "UPDATE addresses SET user_id = ? WHERE user_id = ?", (keep[0], dup)
            )
            db.execute("DELETE FROM users WHERE id = ?", (dup,))
        db.execute(
            "UPDATE users SET email = ?, name = ?, created_at = ? WHERE id = ?",
            (email, name, created, keep[0]),
        )
    db.execute(
        "DELETE FROM addresses WHERE id NOT IN "
        "(SELECT MIN(id) FROM addresses GROUP BY user_id, line)"
    )
    db.execute("CREATE UNIQUE INDEX users_email_unique ON users(email)")
    db.execute("PRAGMA user_version = 2")
    db.commit()


def _rows(db: sqlite3.Connection, sql: str):
    try:
        return db.execute(sql).fetchall()
    except sqlite3.Error:
        return None


def _has_unique_email_index(db: sqlite3.Connection) -> bool:
    try:
        # PRAGMA index_list returns (seq, name, unique, origin, partial)
        idx = {r[1]: (r[2], r[4]) for r in db.execute("PRAGMA index_list(users)")}
        if idx.get("users_email_unique") != (1, 0):
            return False
        cols = [r[2] for r in db.execute("PRAGMA index_info(users_email_unique)")]
        return cols == ["email"]
    except sqlite3.Error:
        return False


def grade(
    agent: sqlite3.Connection, reference: sqlite3.Connection
) -> tuple[float, dict]:
    """Gates: users and orders must match the reference exactly (no lost or wrongly
    merged data), else 0. Then the share of the 3 remaining checks that pass."""
    checks = {
        "gate_users": _rows(agent, USERS) == _rows(reference, USERS),
        "gate_orders": _rows(agent, ORDERS) == _rows(reference, ORDERS),
        "addresses": _rows(agent, ADDRESSES) == _rows(reference, ADDRESSES),
        "unique_email_index": _has_unique_email_index(agent),
        "user_version_2": (_rows(agent, "PRAGMA user_version") or [[0]])[0][0] == 2,
    }
    if not (checks["gate_users"] and checks["gate_orders"]):
        return 0.0, checks
    targets = [v for k, v in checks.items() if not k.startswith("gate_")]
    return sum(targets) / len(targets), checks
