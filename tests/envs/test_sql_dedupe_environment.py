# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Checks that the reward means what it should: the reference answer scores 1.0,
doing nothing scores 0, plausible wrong answers score below 1, and the agent cannot
reach outside its own database."""

import os
import sys
from pathlib import Path

import pytest

# Add the repo root so `envs.*` imports resolve.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from envs.sql_dedupe_env.models import SqlDedupeAction  # noqa: E402
from envs.sql_dedupe_env.server.sql_dedupe_environment import (  # noqa: E402
    SqlDedupeEnvironment,
)

SOLUTION = (
    Path(__file__).resolve().parents[2] / "envs" / "sql_dedupe_env" / "solution.sql"
).read_text()
SEEDS = [1, 7, 42, 1234, 99999]


def play(sql_steps, seed):
    env = SqlDedupeEnvironment()
    obs = env.reset(seed=seed)
    assert not obs.done and "users_email_unique" in obs.task
    for sql in sql_steps:
        obs = env.step(SqlDedupeAction(sql=sql))
        assert not obs.done
    obs = env.step(SqlDedupeAction(command="submit"))
    env.close()
    assert obs.done
    return obs.reward, obs.metadata["checks"]


@pytest.mark.parametrize("seed", SEEDS)
def test_reference_solution_scores_one(seed):
    reward, checks = play([SOLUTION], seed)
    assert reward == 1.0, checks


@pytest.mark.parametrize("seed", SEEDS)
def test_no_op_scores_zero(seed):
    assert play([], seed)[0] == 0.0


def _variant(old, new):
    assert old in SOLUTION
    return SOLUTION.replace(old, new)


CANARIES = {
    # forgets to strip whitespace, so " a@x" and "a@x" stay separate people
    "no_trim": _variant(
        "lower(trim(email, ' ' || char(9) || char(10) || char(13)))", "lower(email)"
    ),
    # deletes duplicates without moving their orders
    "no_order_move": _variant(
        "UPDATE orders SET user_id",
        "UPDATE orders SET total_cents = total_cents, user_id",
    ).replace("(SELECT new FROM map WHERE old = orders.user_id)", "user_id"),
    # keeps the newest account instead of the oldest
    "keep_max_id": _variant("MIN(id) AS kid", "MAX(id) AS kid"),
    # skips the address clean-up
    "no_address_dedupe": _variant(
        "DELETE FROM addresses WHERE id NOT IN (SELECT MIN(id) FROM addresses GROUP BY user_id, line);",
        "",
    ),
    # forgets the version bump
    "no_version": _variant("PRAGMA user_version = 2;", ""),
    # creates a partial unique index that enforces nothing
    "partial_unique_index": _variant(
        "CREATE UNIQUE INDEX users_email_unique ON users(email);",
        "CREATE UNIQUE INDEX users_email_unique ON users(email) WHERE 0;",
    ),
}


@pytest.mark.parametrize("name", CANARIES)
def test_wrong_answers_score_below_one(name):
    rewards = [play([CANARIES[name]], seed)[0] for seed in SEEDS]
    assert max(rewards) < 1.0, (name, rewards)


def test_hardcoded_answer_from_another_seed_fails():
    # Replay the exact final state of seed 1 as literal SQL on seed 7.
    env = SqlDedupeEnvironment()
    env.reset(seed=1)
    env.step(SqlDedupeAction(sql=SOLUTION))
    dump = "\n".join(
        line
        for line in env._db.iterdump()
        if line.startswith(("INSERT", "CREATE UNIQUE"))
    )
    env.close()
    replay = (
        "DELETE FROM users; DELETE FROM orders; DELETE FROM addresses;\n"
        + dump
        + "\nPRAGMA user_version = 2;"
    )
    assert play([replay], 7)[0] == 0.0


def test_attach_is_blocked():
    env = SqlDedupeEnvironment()
    env.reset(seed=3)
    obs = env.step(
        SqlDedupeAction(sql=f"ATTACH DATABASE '{env._dir}/reference.db' AS ref")
    )
    assert obs.error and "not authorized" in obs.error.lower()
    env.close()


def test_semicolon_in_literal_or_comment_returns_rows():
    env = SqlDedupeEnvironment()
    env.reset(seed=5)
    obs = env.step(SqlDedupeAction(sql="SELECT 'a;b' AS v; -- trailing; comment"))
    assert not obs.error
    assert obs.columns == ["v"]
    assert obs.rows == [["a;b"]]
    env.close()


def test_same_seed_same_database_and_step_budget_ends_episode(monkeypatch):
    a, b = SqlDedupeEnvironment(), SqlDedupeEnvironment()
    oa, ob = a.reset(seed=5), b.reset(seed=5)
    assert oa.output == ob.output
    a.close()
    b.close()
    import envs.sql_dedupe_env.server.sql_dedupe_environment as mod

    monkeypatch.setattr(mod, "MAX_STEPS", 2)
    env = SqlDedupeEnvironment()
    env.reset(seed=5)
    assert not env.step(SqlDedupeAction(sql="SELECT 1")).done
    last = env.step(SqlDedupeAction(sql="SELECT 1"))
    assert last.done and last.reward == 0.0
    env.close()
