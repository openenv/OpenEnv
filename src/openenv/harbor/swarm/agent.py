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

"""`TeamAgent`: a whole team as one Harbor agent.

Harbor runs a Trial as setup -> agent phase -> verifier. Making the team the agent phase is what
gives "graded once, after everyone is done" with no change to Harbor: `run()` returns only after
the program and the barrier (or the deadline), and the verifier then runs once on the shared
sandbox.

The agent runs host-side, in the process that called `run_team_rollout`. Harbor instantiates it
from an import path and kwargs, so the live objects (config, capture registry, runtime factory)
are handed over through a process-local table keyed by `run_id`.

When the agent phase ends, each world's `snapshot()` and a team summary are written to
`/logs/agent/team/` in the sandbox, where the task's verifier can read them.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import config as C
from .runtime import run_team, Team

TEAM_LOG_DIR = "/logs/agent/team"


@dataclass
class TeamRun:
    """Everything one rollout's `TeamAgent` needs, registered before the Trial starts."""

    config: C.TeamConfig
    team_id: str
    runtime_factory: Callable[..., Any]
    on_member_created: Callable[..., Any] | None = None
    program: Any = None
    inputs: list[str] = field(default_factory=list)
    task: dict[str, Any] = field(default_factory=dict)
    team: Team | None = None
    # sandbox: own (one Trial per member): the members whose copies must attach before the program starts
    copies: set[str] = field(default_factory=set)
    attached: asyncio.Event | None = None
    ended: asyncio.Event | None = None
    copies_started: bool = False


RUNS: dict[str, TeamRun] = {}


class TeamAgent(BaseAgent):
    """Harbor agent whose `run()` is a team episode. Not meant to be named by users directly."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        run_id: str = "",
        **kwargs: Any,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.run_id = run_id

    @staticmethod
    def name() -> str:
        return "openenv-team"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        spec = RUNS.get(self.run_id)
        if spec is None:
            raise RuntimeError(
                f"no team registered for run {self.run_id!r}; use run_team_rollout"
            )
        team = Team(
            spec.config,
            instruction,
            runtime_factory=spec.runtime_factory,
            team_id=spec.team_id,
            environment=environment,
            task=spec.task,
            inputs=spec.inputs,
            on_member_created=spec.on_member_created,
        )
        spec.team = team
        try:
            await run_team(team, spec.program)
        finally:
            await team.close()
            await write_team_logs(team, environment)
            context.metadata = {**(context.metadata or {}), "team": team_summary(team)}


class MemberAgent(BaseAgent):
    """Harbor agent for one member's own copy of the task (`sandbox: own`). It lends the Trial's sandbox to
    the shared team, waits for the team episode to end, writes the team logs into this copy, and returns;
    Harbor then grades this copy. Not meant to be named by users directly."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        run_id: str = "",
        member: str = "",
        **kwargs: Any,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.run_id, self.member = run_id, member

    @staticmethod
    def name() -> str:
        return "openenv-team-member"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        spec = RUNS.get(self.run_id)
        if (
            spec is None
            or spec.team is None
            or spec.attached is None
            or spec.ended is None
        ):
            raise RuntimeError(
                f"no team registered for run {self.run_id!r}; use run_team_rollout"
            )
        team = spec.team
        team.environments[self.member] = environment
        if spec.copies <= set(team.environments):
            spec.attached.set()
        await spec.ended.wait()
        await write_team_logs(team, environment, member=self.member)
        context.metadata = {
            **(context.metadata or {}),
            "team": team_summary(team),
            "member": self.member,
        }


def team_summary(team: Team) -> dict[str, Any]:
    return {
        "team_id": team.team_id,
        "name": team.config.name,
        "timed_out": team.timed_out,
        "members": [
            {
                "name": m.name,
                "role": m.role,
                "parent": m.parent,
                "depth": m.depth,
                "train": m.spec.train,
                "runs": [r.stop for r in m.runs],
            }
            for m in team.members.values()
        ],
    }


async def write_team_logs(
    team: Team, environment: BaseEnvironment, member: str | None = None
) -> None:
    """Team summary and world snapshots into the sandbox, for the verifier (`member.json` names whose copy
    this is, with `sandbox: own`)."""
    files: dict[str, Any] = {"team.json": team_summary(team)}
    if member is not None:
        files["member.json"] = {"name": member}
    for name, snap in team.hosts.snapshots().items():
        if snap is not None:
            files[f"world-{name}.json"] = snap
    await environment.exec(f"mkdir -p {TEAM_LOG_DIR}")
    with tempfile.TemporaryDirectory() as tmp:
        for fname, data in files.items():
            path = Path(tmp) / fname
            path.write_text(json.dumps(data, default=str))
            await environment.upload_file(path, f"{TEAM_LOG_DIR}/{fname}")
