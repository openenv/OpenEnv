# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SQL Dedupe environment.

Each episode generates a fresh SQLite shop database from the reset seed. The agent
explores and fixes it with SQL, then submits. The grader compares the result with a
reference migration run on a pristine copy that the agent cannot reach.
"""

import os
import shutil
import sqlite3
import tempfile
from typing import Any
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import SqlDedupeAction, SqlDedupeObservation
    from .data_gen import generate
    from .grader import grade, reference_migrate
except ImportError:
    from models import SqlDedupeAction, SqlDedupeObservation
    from server.data_gen import generate
    from server.grader import grade, reference_migrate

MAX_STEPS = int(os.environ.get("SQL_DEDUPE_MAX_STEPS", "40"))
MAX_ROWS = 50

TASK = """Our shop database (SQLite) has duplicate customer accounts: the signup form never
normalised emails, so one person can exist as 'Asha.3@gmail.com', ' asha.3@gmail.com' and
'ASHA.3@GMAIL.COM'. Clean it up with SQL so we can add a unique email index, then submit.

Tables: users(id, email, name, created_at), orders(id, user_id, total_cents, placed_at),
addresses(id, user_id, line). email and created_at may be NULL; created_at is ISO-8601 UTC.

Rules:
1. Normalised email = email with leading/trailing whitespace (spaces, tabs, newlines) removed,
   then lower-cased. Equal normalised emails are the same person. Users with NULL email are
   never merged and stay exactly as they are.
2. In each group keep the user with the smallest id. Set its email to the normalised email,
   its name to the first non-empty name in the group by ascending id (keep its own if none),
   and its created_at to the earliest non-NULL created_at in the group (NULL if all NULL).
   Users alone in their group still get their email normalised.
3. Move every order and address of the other users to the kept user, then delete the
   other users. Change no other order data; orders whose user_id matches no user stay as is.
4. After merging, if a user has several addresses with exactly the same line, keep only
   the one with the smallest id.
5. Create a unique index named users_email_unique on users(email) and set
   PRAGMA user_version = 2.

Actions: {"command": "sql", "sql": "..."} runs SQL and shows up to 50 result rows;
{"command": "submit"} ends the episode and grades the database. ATTACH and extensions
are not allowed."""

_DENIED = {sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH}


def _authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
    if action in _DENIED:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and arg2 in (
        "load_extension",
        "readfile",
        "writefile",
    ):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class SqlDedupeEnvironment(Environment):
    """Clean up duplicate customer accounts in a generated SQLite database."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self) -> None:
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._dir: str | None = None
        self._db: sqlite3.Connection | None = None
        self._reference: sqlite3.Connection | None = None
        self._done = True

    # ---- lifecycle -------------------------------------------------------
    def _cleanup(self) -> None:
        for conn in (self._db, self._reference):
            if conn is not None:
                conn.close()
        self._db = self._reference = None
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def close(self) -> None:
        self._cleanup()

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: Any,
    ) -> SqlDedupeObservation:
        self._cleanup()
        if seed is None:
            seed = int.from_bytes(os.urandom(4), "little")
        self._state = State(
            episode_id=episode_id or str(uuid4()), step_count=0, seed=seed
        )
        self._dir = tempfile.mkdtemp(prefix="sql_dedupe_")
        agent_path = os.path.join(self._dir, "shop.db")
        reference_path = os.path.join(self._dir, "reference.db")
        generate(agent_path, seed)
        shutil.copy(agent_path, reference_path)
        self._reference = sqlite3.connect(reference_path)
        reference_migrate(self._reference)
        self._db = sqlite3.connect(
            agent_path, isolation_level=None, check_same_thread=False
        )
        self._db.set_authorizer(_authorizer)
        self._done = False
        counts = {
            t: self._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ("users", "orders", "addresses")
        }
        return SqlDedupeObservation(
            task=TASK,
            output=f"Database ready. Row counts: {counts}",
            steps_left=MAX_STEPS,
            done=False,
            reward=0.0,
        )

    # ---- steps -----------------------------------------------------------
    def _submit(self, note: str = "") -> SqlDedupeObservation:
        assert self._db is not None and self._reference is not None
        if self._db.in_transaction:
            self._db.execute("ROLLBACK")
        self._db.set_authorizer(None)
        reward, checks = grade(self._db, self._reference)
        self._done = True
        passed = ", ".join(f"{k}={'pass' if v else 'fail'}" for k, v in checks.items())
        return SqlDedupeObservation(
            output=f"{note}Submitted. Reward {reward:.3f}. {passed}",
            steps_left=0,
            done=True,
            reward=reward,
            metadata={"checks": checks},
        )

    def step(self, action: SqlDedupeAction, **kwargs: Any) -> SqlDedupeObservation:  # type: ignore[override]
        if self._done or self._db is None:
            return SqlDedupeObservation(
                error="Episode is over; call reset().", done=True, reward=0.0
            )
        self._state.step_count += 1
        if action.command == "submit":
            return self._submit()
        steps_left = MAX_STEPS - self._state.step_count
        columns: list[str] = []
        rows: list[list[Any]] = []
        error = ""
        try:
            cursor = self._db.execute(action.sql) if _single(action.sql) else None
            if cursor is None:
                self._db.executescript(action.sql)
                output = "OK (script ran)"
            elif cursor.description:
                columns = [d[0] for d in cursor.description]
                rows = [list(r) for r in cursor.fetchmany(MAX_ROWS)]
                output = f"{len(rows)} row(s) shown"
            else:
                output = f"OK, {cursor.rowcount} row(s) changed"
        except sqlite3.Error as exc:
            error = f"{type(exc).__name__}: {exc}"
            output = "SQL failed"
        if steps_left <= 0:
            return self._submit(note="Step budget used up. ")
        return SqlDedupeObservation(
            output=output,
            columns=columns,
            rows=rows,
            error=error,
            steps_left=steps_left,
            done=False,
            reward=0.0,
        )

    @property
    def state(self) -> State:
        return self._state


def _single(sql: str) -> bool:
    """True when the text holds at most one SQL statement (results can be shown)."""
    text = sql.strip()
    i, n = 0, len(text)
    seen_stmt_end = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch in ("'", '"', "`"):
            i += 1
            while i < n:
                if text[i] == ch:
                    if i + 1 < n and text[i + 1] == ch:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue
        if ch == "[":
            end = text.find("]", i + 1)
            i = n if end == -1 else end + 1
            continue
        if ch == "-" and nxt == "-":
            end = text.find("\n", i + 2)
            i = n if end == -1 else end + 1
            continue
        if ch == "/" and nxt == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch == ";":
            if seen_stmt_end:
                return False
            seen_stmt_end = True
            i += 1
            continue
        if seen_stmt_end and not ch.isspace():
            return False
        i += 1
    return True
