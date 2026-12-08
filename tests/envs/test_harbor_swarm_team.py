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

"""The team runtime with scripted members: programs, spawn limits, channels, barrier, deadline, budgets.

No model and no sandbox: these are the rules a program cannot break, checked in milliseconds.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("harbor")

from openenv.harbor.swarm import (  # noqa: E402
    Done,
    load_team,
    Role,
    Spawn,
    SpawnConfig,
    team,
    tool,
    World,
)
from openenv.harbor.swarm.outcome import compute_outcome  # noqa: E402
from openenv.harbor.swarm.runtime import run_team, RunResult, Team  # noqa: E402
from openenv.harbor.swarm.runtimes import ScriptedRuntime  # noqa: E402


def play(cfg, script=None, instruction="task", **kw):
    team = Team(
        cfg, instruction, runtime_factory=lambda m: ScriptedRuntime(m, script), **kw
    )
    asyncio.run(run_team(team))
    return team


def stops(team):
    return {n: [r.stop for r in m.runs] for n, m in team.members.items()}


def test_concurrent_team_shares_a_board_and_finishes():
    cfg = load_team("team", agents=2)
    team = play(
        cfg,
        {
            "agent1": [[("post", {"message": "I take A"}), ("finish", {})]],
            "agent2": [[("finish", {})]],
        },
    )
    assert stops(team) == {"agent1": ["done"], "agent2": ["done"]}
    assert [m.text for m in team.world("board").messages] == ["I take A"]


def test_board_visibility_star():
    cfg = load_team(
        "lead-workers",
        overrides={
            "channels": {
                "board": {"visibility": {"lead": ["worker"], "worker": ["lead"]}}
            }
        },
    )
    team = play(
        cfg,
        {
            "worker1": [[("post", {"message": "w1 done"})]],
            "lead": [[("post", {"message": "go"})]],
        },
    )
    board = team.world("board")
    assert [m.text for m in board.visible("lead")] == ["go", "w1 done"]
    assert [m.text for m in board.visible("worker2")] == [
        "go"
    ]  # workers do not see each other


def test_spawn_limits_are_enforced_by_the_runtime():
    cfg = load_team("spawn", overrides=["spawn.max_agents=2", "spawn.max_depth=1"])
    team = play(
        cfg,
        {
            "agent1": [
                [
                    ("spawn", {"brief": "part B"}),
                    ("spawn", {"brief": "part C"}),
                    ("finish", {}),
                ]
            ],
            "agent2": [[("finish", {})]],
        },
    )
    assert list(team.members) == ["agent1", "agent2"]
    assert (
        team.members["agent2"].parent == "agent1" and team.members["agent2"].depth == 1
    )
    refused = [
        e
        for e in team.events
        if e.member == "agent1" and e.kind == "tool" and "error" in e.detail
    ]
    assert len(refused) == 1  # the second spawn hit max_agents
    assert stops(team)["agent2"] == [
        "done"
    ]  # the barrier waited for the spawned member


def test_pipeline_hands_each_step_the_previous_text():
    cfg = load_team("pipeline")
    seen = {}

    class Recorder(ScriptedRuntime):
        async def run(self, member, prompt):
            seen[member.name] = prompt
            return RunResult(text=f"{member.name} output", stop="done")

    team = Team(cfg, "build it", runtime_factory=lambda m: Recorder(m))
    asyncio.run(run_team(team))
    assert seen["planner"] == "build it"
    assert "planner output" in seen["builder"] and "builder output" in seen["reviewer"]


def test_rounds_prompt_members_again_with_teammates_answers():
    cfg = load_team("debate", overrides=["params.rounds=2", "roles.agent.count=2"])
    prompts = []

    class Echo(ScriptedRuntime):
        async def run(self, member, prompt):
            prompts.append((member.name, prompt))
            return RunResult(text=f"answer of {member.name}")

    team = Team(cfg, "q", runtime_factory=lambda m: Echo(m))
    asyncio.run(run_team(team))
    second = [p for n, p in prompts if n == "agent1"][1]
    assert "answer of agent2" in second and "answer of agent1" not in second


def test_deadline_cancels_members_and_marks_timeout():
    cfg = load_team("team", agents=2, overrides=["deadline_s=0.2"])

    class Slow(ScriptedRuntime):
        async def run(self, member, prompt):
            await asyncio.sleep(10)

    team = Team(cfg, "t", runtime_factory=lambda m: Slow(m))
    asyncio.run(run_team(team))
    assert team.timed_out and all(r == ["cancelled"] for r in stops(team).values())


def test_first_done_barrier_stops_the_rest():
    cfg = load_team("team", agents=2, overrides=["barrier=first_done"])

    class Mixed(ScriptedRuntime):
        async def run(self, member, prompt):
            if member.name == "agent2":
                await asyncio.sleep(10)
            return RunResult(stop="done")

    team = Team(cfg, "t", runtime_factory=lambda m: Mixed(m))
    asyncio.run(run_team(team))
    assert (
        stops(team) == {"agent1": ["done"], "agent2": ["cancelled"]}
        and not team.timed_out
    )


def test_tool_budget_and_role_tool_filter():
    cfg = load_team(
        "team",
        agents=1,
        overrides={
            "roles": {
                "agent": {
                    "count": 1,
                    "tools": ["post", "finish"],
                    "budget": {"tool_calls": 2},
                }
            }
        },
    )
    team = play(
        cfg,
        {
            "agent1": [
                [
                    ("post", {"message": "1"}),
                    ("read_board", {}),
                    ("post", {"message": "2"}),
                    ("post", {"message": "3"}),
                ]
            ]
        },
    )
    assert [t["function"]["name"] for t in team.tools_for(team.members["agent1"])] == [
        "finish",
        "post",
    ]
    assert [m.text for m in team.world("board").messages] == [
        "1",
        "2",
    ]  # read_board refused, 3rd over budget


class Counter(World):
    """A task world: shared counter, a custom submit, malformed-call accounting, task-owned prompts."""

    name = "counter"

    def __init__(self, context=None):
        self.n, self.by, self.malformed = 0, {}, 0

    @tool
    def bump(self, agent, by: int = 1) -> str:
        """Add to the counter.

        Args:
            by: amount
        """
        self.n += by
        self.by[agent.name] = self.by.get(agent.name, 0) + by
        return str(self.n)

    @tool
    def submit(self) -> Done:
        """Hand in."""
        return Done("Submitted.")

    @tool
    def fork(self, agent, what: str) -> Spawn:
        """Start a copy."""
        return Spawn(
            role="agent", prompt=what, name=f"{agent.name}-copy", text="Started {name}."
        )

    def on_malformed(self, agent, tool_name, raw):
        self.malformed += 1

    def prompts(self, agent):
        return {"system": f"You are {agent.name}, counting."}

    def snapshot(self):
        return {"n": self.n, "by": self.by, "malformed": self.malformed}


def test_python_team_with_custom_world_program_and_credit():
    """A team built from Python objects only: a world class, a program function, a credit lambda."""

    async def program(t):
        lead = await t.member("agent1")
        await lead.run()
        t.post("round two")
        await lead.run("again")

    cfg = team(
        Role("agent"),
        program=program,
        board=True,
        worlds=[Counter],
        sandbox_tools=False,
        spawn=SpawnConfig(roles=["agent"], max_agents=3),
        credit=lambda rewards, members, reward: {
            m: reward / len(members) for m in members
        },
    )
    assert sorted(cfg.worlds) == ["board", "counter", "finish", "spawn"]
    t = play(
        cfg,
        {
            "agent1": [
                [
                    ("bump", {"by": 2}),
                    ("bump", "{not json"),
                    ("fork", {"what": "count too"}),
                ],
                [("read_board", {}), ("submit", {})],
            ],
            "agent1-copy": [[("bump", {}), ("submit", {})]],
        },
    )
    snap = t.hosts.snapshots()["counter"]
    assert snap == {"n": 3, "by": {"agent1": 2, "agent1-copy": 1}, "malformed": 1}
    assert stops(t) == {"agent1": ["no_tool", "done"], "agent1-copy": ["done"]}
    assert t.system_for(t.members["agent1"]) == "You are agent1, counting."
    out = compute_outcome(cfg, {"reward": 0.5}, list(t.members))
    assert out.credit == {"agent1": 0.25, "agent1-copy": 0.25}
    assert (
        "test_harbor_swarm_team:" in cfg.to_yaml()
    )  # objects print as module:qualname


def test_team_from_a_python_file(tmp_path):
    f = tmp_path / "my_team.py"
    f.write_text(
        "from openenv.harbor.swarm import Role, team\n"
        "def make_team(n=2):\n"
        "    return team(Role('agent', count=n), board=True)\n"
    )
    cfg = load_team(f"{f}:make_team", overrides=["roles.agent.count=4"])
    assert len(cfg.initial_members()) == 4 and "board" in cfg.worlds


class _FakeHTTP:
    """Answers chat completions from a list of (content, tool_calls, total_tokens); records the requests."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    async def post(self, url, json, headers):
        self.requests.append(json)
        content, calls, used = self.replies.pop(0)
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = [
                {
                    "id": f"c{i}",
                    "type": "function",
                    "function": {"name": n, "arguments": __import__("json").dumps(a)},
                }
                for i, (n, a) in enumerate(calls)
            ]

        class R:
            status_code = 200
            text = ""

            def json(self_inner):
                return {
                    "choices": [{"message": msg}],
                    "usage": {"prompt_tokens": used - 10, "completion_tokens": 10},
                }

        return R()


def test_tool_loop_parses_text_tool_calls_guards_context_and_counts_malformed():
    from openenv.harbor.swarm.runtimes import ToolLoopRuntime

    cfg = team(
        Role(
            "agent",
            tool_parser="qwen",
            context=2000,
            warn_at=0.5,
            context_note="[{left} left]",
            on_stall="submit",
            nudge=None,
        ),
        worlds=[Counter],
        sandbox_tools=False,
        finish_tool=False,
    )
    http = _FakeHTTP(
        [
            (
                '<tool_call>{"name": "bump", "arguments": {"by": 2}}</tool_call>',
                None,
                900,
            ),
            (
                "<tool_call>not json at all",
                None,
                1200,
            ),  # past warn_at: the note follows this reply
            ("", [("bump", {"by": 1})], 1800),  # fewer than 256 tokens left after this
        ]
    )
    t = Team(
        cfg,
        "count",
        runtime_factory=lambda m: ToolLoopRuntime(
            m, base_url="http://x", api_key="k", model="m", http=http
        ),
    )
    asyncio.run(run_team(t))
    snap = t.hosts.snapshots()["counter"]
    assert snap["n"] == 3 and snap["malformed"] == 1
    assert stops(t) == {"agent1": ["done"]}  # context full -> on_stall (submit) -> done
    sent = http.requests[2]["messages"]
    assert sent[-1] == {"role": "user", "content": "[800 left]"}
    assert (
        http.requests[2]["max_tokens"] == 800
    )  # never asks for more than the room left


# --- review fixes -----------------------------------------------------------------------------


def test_role_prompts_keep_json_braces():
    """Prompts may hold JSON (Legion's escape-room team text does); only known fields are filled."""
    from openenv.harbor.swarm.runtime import fill_prompt

    text = 'You are {name}. Post with --json \'{"channel":"general","after":0}\' and {unknown}.'
    out = fill_prompt(text, name="agent1", role="agent")
    assert (
        out
        == 'You are agent1. Post with --json \'{"channel":"general","after":0}\' and {unknown}.'
    )
    cfg = team(Role("agent", count=1, prompt=text))
    t = Team(cfg, "task", runtime_factory=lambda m: _Stop("done"))
    member = asyncio.run(t.member("agent1", "agent"))
    assert t.system_for(member) == out


class _Stop:
    """Stops with `stop` after `delay` seconds."""

    resumable = True

    def __init__(self, stop, delay=0.0):
        self.stop, self.delay = stop, delay

    async def run(self, member, prompt):
        await asyncio.sleep(self.delay)
        return RunResult(stop=self.stop)

    async def close(self):
        return None


def test_first_done_waits_for_a_finish_not_any_stop():
    """`barrier="first_done"`: a member that stops without finishing (no_tool) must not end the
    episode; the first member to finish does."""
    cfg = team(Role("a", count=1), Role("b", count=1), barrier="first_done")
    plans = {"a": _Stop("no_tool", 0.01), "b": _Stop("done", 0.1)}
    t = Team(cfg, "task", runtime_factory=lambda m: plans[m.name])

    async def program(team_):
        for m in await team_.initial():
            m.start()

    asyncio.run(run_team(t, program))
    assert t.members["b"].done, "b was cancelled before it finished"
    assert t.members["a"].last.stop == "no_tool"


def _fake_copies(monkeypatch, tmp_path, attach, program=None, finished=None):
    """Run `_run_copies` with Harbor's Trial faked: each copy attaches (or not), waits for the
    episode to end, then is "graded" 0. Returns (per-member results, the run spec, the fakes)."""
    from types import SimpleNamespace

    from openenv.harbor.swarm import rollout as R
    from openenv.harbor.swarm.agent import RUNS, TeamRun

    (tmp_path / "instruction.md").write_text("task")
    monkeypatch.setattr(R, "COPY_STARTUP_S", 0.2)
    finished = [] if finished is None else finished

    async def fake_trial(task_dir, sandbox, run_id, cfg, name, *a, member=None, **k):
        spec = RUNS[run_id]
        if attach(member):
            spec.team.environments[member] = object()
            if spec.copies <= set(spec.team.environments):
                spec.attached.set()
        await spec.ended.wait()
        await asyncio.sleep(
            0.05
        )  # grading takes a while: a Trial nobody awaits is cut off here
        finished.append(member)
        return SimpleNamespace(
            verifier_result=SimpleNamespace(rewards={"reward": 0.0}),
            exception_info=None,
        )

    monkeypatch.setattr(R, "_run_trial", fake_trial)
    cfg = team(Role("agent", count=2, sandbox="own"), reward="mean", credit="own")
    RUNS["t"] = TeamRun(
        config=cfg,
        team_id="t",
        runtime_factory=lambda m: _Stop("done"),
        program=program,
    )
    try:
        out = asyncio.run(
            R._run_copies(
                tmp_path, "docker", "t", cfg, "x", tmp_path, False, False, None
            )
        )
        return out, RUNS["t"], finished
    finally:
        RUNS.pop("t", None)


def test_copies_that_never_all_start_leave_the_team_ungraded(monkeypatch, tmp_path):
    """A copy that never comes up means the program never ran: untouched copies graded 0 must not
    become a team reward of 0."""
    from openenv.harbor.swarm import rollout as R
    from openenv.harbor.swarm.models import TeamRolloutResult

    out, spec, finished = _fake_copies(
        monkeypatch, tmp_path, attach=lambda m: m == "agent1"
    )
    assert sorted(finished) == ["agent1", "agent2"] and not spec.copies_started
    result = TeamRolloutResult(team_id="t", task_id="x", task_name="x")
    R._apply_copies(result, out, spec.config, spec)
    assert not result.ok and "never ran" in result.error and result.reward is None


def test_copy_trials_are_awaited_when_the_program_raises(monkeypatch, tmp_path):
    async def boom(team_):
        await team_.initial()
        raise RuntimeError("program bug")

    finished = []
    with pytest.raises(RuntimeError, match="program bug"):
        _fake_copies(
            monkeypatch,
            tmp_path,
            attach=lambda m: True,
            program=boom,
            finished=finished,
        )
    assert sorted(finished) == ["agent1", "agent2"], (
        "copy Trials left running after the error"
    )


def test_an_ungraded_team_session_reports_no_reward():
    """verify() follows `ok`: an infrastructure failure is reported as no reward, never a score."""
    from pathlib import Path

    from openenv.harbor.swarm.models import TeamRolloutResult
    from openenv.harbor.swarm.session import TeamSession

    s = TeamSession(None, Path("."), "task", None)
    s.result = TeamRolloutResult(
        team_id="t",
        task_id="x",
        task_name="x",
        ok=False,
        reward=0.0,
        error="member run failed",
    )
    assert s.verify([]).env_reward is None
    s.result.ok, s.result.reward = True, 0.25
    assert s.verify([]).env_reward == 0.25
