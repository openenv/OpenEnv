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

"""`openenv harbor team check`: run a team's program with no model and no sandbox.

Every member is a `ScriptedRuntime`. By default each one calls `finish` (when a finish world is
mounted) so the program's flow, spawn limits, barrier and deadline are exercised in milliseconds.
A script file plays specific tool calls per member or role, e.g. to check that a spawn is refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import config as C
from .runtime import run_team, Team
from .runtimes import ScriptedRuntime


@dataclass
class CheckReport:
    team: Team
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        cfg = self.team.config
        lines = [
            f"team {cfg.name}: program {C.ref_name(cfg.program)}, barrier {C.ref_name(cfg.barrier)}, "
            f"deadline {cfg.deadline_s:g}s"
        ]
        for notice in cfg.notices:
            lines.append(f"  note: {notice}")
        lines.append("roles:")
        for role, spec in cfg.roles.items():
            members = [m for m in self.team.members.values() if m.role == role]
            probe = members[0] if members else None
            tools = (
                [t["function"]["name"] for t in self.team.tools_for(probe)]
                if probe
                else []
            )
            lines.append(
                f"  {role:<12} count {spec.count}  train {str(spec.train).lower():<5} harness {spec.harness}"
                f"  tools: {', '.join(tools) or '-'}"
            )
        lines.append(
            f"members: {', '.join(self.team.members)}"
            + (" (timed out)" if self.team.timed_out else "")
        )
        for w in self.warnings:
            lines.append(f"  warning: {w}")
        lines.append("timeline:")
        lines.append(self.team.timeline())
        return "\n".join(lines)


async def check_team(
    cfg: C.TeamConfig,
    *,
    instruction: str = "(task instruction)",
    script: dict[str, list[Any]] | None = None,
) -> CheckReport:
    default = (
        [("finish", {})] if "finish" in cfg.worlds else ["(stops without a tool call)"]
    )
    team = Team(
        cfg,
        instruction,
        runtime_factory=lambda m: ScriptedRuntime(m, script, default),
        team_id="check",
    )
    warnings = []
    all_tools = {t["function"]["name"] for t in team.hosts.tools_for(None)}
    for role, spec in cfg.roles.items():
        for pattern in spec.tools or []:
            if not any(_match(pattern, name, team) for name in all_tools):
                warnings.append(
                    f"roles.{role}.tools: '{pattern}' matches no tool ({', '.join(sorted(all_tools))})"
                )
    await run_team(team)
    await team.close()
    return CheckReport(team, warnings)


def _match(pattern: str, tool_name: str, team: Team) -> bool:
    from .world import allowed

    world = team.hosts.by_tool[tool_name].name
    return allowed([pattern], world, tool_name)
