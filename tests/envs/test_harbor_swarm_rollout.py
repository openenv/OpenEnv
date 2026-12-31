# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A whole team rollout: capture proxy, Harbor Trial on Docker, one verifier run, per-member traces.

The engine is scripted (vLLM-shaped token responses), so this needs Docker but no GPU. It checks the
properties training depends on: one grade for the team, one capture session per member, each
member's turns prefix-linked, frozen members never in the trace, turns emitted member by member.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("harbor")

from openenv.harbor.swarm.rollout import run_team_rollout  # noqa: E402
from openenv.harbor.swarm.testing import (  # noqa: E402
    ENGINE_MODEL,
    ENGINE_URL,
    scripted_capture,
    ScriptedEngine,
    steps_policy,
)
from openenv.harbor.swarm.trl import to_trl_rollout  # noqa: E402

TASK = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "harbor_swarm"
    / "tasks"
    / "squares"
)


def _docker() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not _docker(), reason="needs a running Docker daemon")


def writes(ns):
    return [
        ("write_file", {"path": f"/app/out/{n}.txt", "content": str(n * n)}) for n in ns
    ]


def rollout(plan, **kw):
    engine = ScriptedEngine(steps_policy(plan))
    cap = scripted_capture(engine)
    try:
        return asyncio.run(
            run_team_rollout(
                TASK,
                capture=cap,
                llm_url=ENGINE_URL,
                model=ENGINE_MODEL,
                sandbox="docker",
                purpose="train",
                sampling={"temperature": 1.0},
                **kw,
            )
        )
    finally:
        cap.stop()


def test_team_splits_the_task_and_is_graded_once():
    plan = {
        "agent1": [
            ("", [("post", {"message": "I take 1-3"})]),
            ("", writes([1, 2, 3])),
            ("", [("finish", {})]),
        ],
        "agent2": [
            ("", [("read_board", {})]),
            ("", writes([4, 5, 6])),
            ("", [("finish", {})]),
        ],
    }
    r = rollout(plan, team="team", agents=2)
    assert r.ok, r.error
    assert (
        r.reward == 1.0
        and r.rewards["files_correct"] == 6.0
        and r.rollout_type == "train"
    )
    assert [m.name for m in r.members] == ["agent1", "agent2"]
    assert len({m.session_id for m in r.members}) == 2
    for m in r.members:
        ts = [t for t in m.turns if t.trainable]
        assert len(ts) == 3
        for a, b in zip(ts, ts[1:]):
            assert (
                b.prompt_token_ids[
                    : len(a.prompt_token_ids) + len(a.completion_token_ids)
                ]
                == a.prompt_token_ids + a.completion_token_ids
            )
    sample = to_trl_rollout(r)
    assert (
        sample.member_turns == {"agent1": 3, "agent2": 3}
        and sample.rollout.reward == 1.0
    )
    first_of_agent2 = sample.rollout.turns[3]
    assert sample.member_of_row(first_of_agent2.prompt_ids) == "agent2"


def test_frozen_member_is_captured_as_eval_and_left_out_of_training():
    plan = {
        "lead": [("", writes([1, 2, 3, 4, 5, 6])), ("", [("finish", {})])],
        "worker": [("", [("finish", {})])],
    }
    r = rollout(
        plan,
        team="lead-workers",
        overrides=["roles.worker.count=1", "roles.worker.train=false"],
    )
    assert r.ok, r.error
    assert r.reward == 1.0
    kinds = {m.name: m.rollout_type for m in r.members}
    assert kinds == {"lead": "train", "worker": "eval"}
    assert to_trl_rollout(r).member_turns == {"lead": 2}


def test_an_ungraded_team_is_not_a_zero(tmp_path):
    broken = tmp_path / "broken"
    shutil.copytree(TASK, broken)
    (broken / "tests" / "test.sh").write_text("#!/bin/bash\nexit 1\n")
    r = rollout({"*": [("", [("finish", {})])]}, team="solo")
    assert r.ok  # control: the real task grades
    r = asyncio.run(_broken(broken))
    assert not r.ok and r.reward is None
    assert to_trl_rollout(r).rollout.reward is None


async def _broken(task):
    engine = ScriptedEngine(steps_policy({"*": [("", [("finish", {})])]}))
    cap = scripted_capture(engine)
    try:
        return await run_team_rollout(
            task,
            team="solo",
            capture=cap,
            llm_url=ENGINE_URL,
            model=ENGINE_MODEL,
            sandbox="docker",
            purpose="train",
            sampling={"temperature": 1.0},
        )
    finally:
        cap.stop()


def test_team_session_factory_serves_the_stock_trl_harness_contract():
    from openenv.core.harness.rollout import TrainableSession
    from openenv.harbor.swarm.session import TeamSessionFactory

    plan = {
        "agent1": [("", writes([1, 2, 3])), ("", [("finish", {})])],
        "agent2": [("", writes([4, 5, 6])), ("", [("finish", {})])],
    }
    cap = scripted_capture(ScriptedEngine(steps_policy(plan)))
    try:
        factory = TeamSessionFactory(
            tasks=TASK.parent,
            team="team",
            overrides=["roles.agent.count=2"],
            llm_url=ENGINE_URL,
            model=ENGINE_MODEL,
            sampling={"temperature": 1.0},
            capture_server=cap,
        )
        session = factory.create(
            [{"role": "user", "content": (TASK / "instruction.md").read_text()}]
        )
        assert isinstance(session, TrainableSession)
        assert session.wait_for_completion() == 0
        trace = session.fetch_training_trace()
        assert session.verify([]).env_reward == 1.0
    finally:
        cap.stop()
    members = [t.metadata["member"] for t in trace.turns]
    assert members == ["agent1", "agent1", "agent2", "agent2"]  # member by member
    assert len({t.node_id for t in trace.turns}) == 4


def test_own_sandboxes_grade_each_copy_and_share_the_board():
    """`sandbox: own` (Legion's swarm): one Trial per member, each graded on its own copy; the board is
    shared; the team reward is the mean and each member's credit its own grade."""
    plan = {
        "agent1": [
            ("", [("post", {"message": "squares: write all six, one per call"})]),
            ("", writes([1, 2, 3, 4, 5, 6])),
            ("", [("finish", {})]),
        ],
        "agent2": [
            ("", [("read_board", {})]),
            ("", writes([1, 2, 3])),
            ("", [("finish", {})]),
        ],
    }
    r = rollout(
        plan,
        team="team",
        agents=2,
        overrides={"roles.agent.sandbox": "own", "outcome.credit": "own"},
    )
    assert r.ok, r.error
    assert r.rewards["agent1/reward"] == 1.0 and r.rewards["agent2/reward"] == 0.5
    assert r.reward == 0.75 and r.credit == {"agent1": 1.0, "agent2": 0.5}
    assert (
        r.rewards["agent2/files_correct"] == 3.0 and r.rewards["files_correct"] == 4.5
    )
    assert {m.name for m in r.members} == {"agent1", "agent2"} and all(
        m.turns for m in r.members
    )


def test_a_crashed_member_leaves_the_team_ungraded():
    """A member whose model calls fail is an infrastructure failure: reward None, never 0."""

    class Broken:
        resumable = True

        async def run(self, member, prompt):
            raise RuntimeError("model call failed (400): no provider")

        async def close(self):
            return None

    r = rollout({}, team="team", agents=2, runtime_factory=lambda m, url, key: Broken())
    assert not r.ok and r.reward is None and r.credit == {}  # never the verifier's 0
    assert "member run failed" in (r.error or "") and "no provider" in r.error
