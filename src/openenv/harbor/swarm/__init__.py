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

"""Swarm (multi-agent) episodes on Harbor tasks, for evaluation and RL training. See RFC 016.

from openenv.harbor.swarm import load_team, run_team_rollout

team = load_team("lead-workers", agents=1, overrides=["roles.worker.count=3"])
result = await run_team_rollout(task_dir, team=team, llm_url=VLLM, sandbox="docker", purpose="train")
result.reward, result.credit, [m.name for m in result.members]
"""

from . import presets
from .build import Board, team, W
from .config import (
    Budget,
    Channel,
    load_team,
    Outcome,
    Role,
    Spawn as SpawnConfig,
    TeamConfig,
    TeamConfigError,
)
from .runtime import Member, run_team, RunResult, Team
from .world import Agent, Done, Spawn, tool, ToolError, World

__all__ = [
    "Agent",
    "Board",
    "Budget",
    "Channel",
    "Done",
    "Member",
    "Outcome",
    "Role",
    "RunResult",
    "Spawn",
    "SpawnConfig",
    "Team",
    "TeamConfig",
    "TeamConfigError",
    "ToolError",
    "World",
    "load_team",
    "presets",
    "run_team",
    "run_team_rollout",
    "swarm",
    "team",
    "tool",
    "W",
]


def swarm(fn):
    """Mark an `async def program(team)`; reference it from YAML as `program: module:fn`."""
    fn.__swarm_program__ = True
    return fn


def __getattr__(name):  # Harbor-dependent entry points load lazily
    if name == "run_team_rollout":
        from .rollout import run_team_rollout

        return run_team_rollout
    raise AttributeError(name)
