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

"""Teams in Python. Everything is an object or a function; nothing needs a string reference.

    from openenv.harbor.swarm import Role, Board, SpawnConfig, team

    async def review_loop(t):                      # any program: plain async Python
        lead, *workers = await t.initial()
        await t.gather(w.run() for w in workers)
        await lead.run("Check the workers' files and fix what is wrong.")

    my_team = team(
        Role("lead", prompt="You are {name}, the lead."),
        Role("worker", count=3, train=False, engine="small", tools=["bash", "read_board", "post", "finish"]),
        board=Board(visibility={"lead": ["worker"], "worker": ["lead"]}),
        worlds=[MyTaskWorld],                       # a class (instantiated per team) or a factory
        spawn=SpawnConfig(roles=["worker"], max_agents=8),
        program=review_loop,
        credit=lambda rewards, members, reward: {m: rewards.get(f"found/{m}", 0.0) for m in members},
    )

`team(...)` returns a validated `TeamConfig`: the same object YAML, presets and the CLI produce, so a
team can be printed (`cfg.to_yaml()`), overridden (`load_team(cfg, overrides=[...])`) or handed to
`run_team_rollout(team=my_team)`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from . import config as C
from .config import (
    Budget,
    Channel,
    Engine,
    Outcome,
    Role,
    Spawn,
    TeamConfig,
    Term,
    WorldRef,
)


@dataclass
class Board:
    """The message board: who can reach whom (`all`, `role`, or `{role: [roles]}`), or a `router` object."""

    visibility: str | dict[str, list[str]] = "all"
    router: Any = None
    name: str = "board"
    prefix: str = ""


@dataclass
class W:
    """A world with options: `W(MyWorld, name="table", prefix="", kwargs={...})`."""

    factory: Any
    name: str | None = None
    prefix: str = ""
    kwargs: dict[str, Any] = field(default_factory=dict)


def _world_name(factory: Any) -> str:
    raw = getattr(factory, "name", None)
    if not isinstance(raw, str) or raw in ("world", ""):
        raw = getattr(factory, "__name__", "world")
    raw = re.sub(r"(?<!^)(?=[A-Z])", "_", raw).lower()
    raw = re.sub(r"_?world$", "", raw) or "world"
    return re.sub(r"[^a-z0-9_-]", "_", raw)[:32]


def team(
    *roles: Role,
    name: str = "team",
    program: Any = "concurrent",
    board: bool | Board = False,
    worlds: Iterable[Any] | dict[str, Any] = (),
    sandbox_tools: bool = True,
    finish_tool: bool = True,
    spawn: Spawn | None = None,
    spawn_tool: bool = True,
    budgets: dict[str, Budget] | None = None,
    hooks: dict[str, Callable | list[Callable]] | None = None,
    barrier: Any = "all",
    reward: Any = "verifier",
    reward_key: str = "",
    credit: Any = "equal",
    terms: dict[str, float | Term] | None = None,
    deadline_s: float = 1800.0,
    engines: dict[str, Engine | dict[str, Any]] | None = None,
    params: dict[str, Any] | None = None,
    instruction_to: str | list[str] = "all",
) -> TeamConfig:
    """Build and validate a team. Roles are positional and named; worlds are classes, factories or `W(...)`.

    `sandbox_tools` mounts shell and file tools on the task sandbox (members with `sandbox="none"` don't
    see them); `finish_tool` mounts `finish`; with `spawn`, `spawn_tool` mounts the generic `spawn` tool.
    A tool-API task with its own world (and its own spawn rules) usually turns all three off.
    """
    role_map: dict[str, Role] = {}
    for r in roles:
        if not r.name:
            raise C.TeamConfigError(
                [
                    "team(): every positional Role needs a name, e.g. Role('worker', count=3)"
                ]
            )
        if r.name in role_map:
            raise C.TeamConfigError([f"team(): two roles named '{r.name}'"])
        role_map[r.name] = r
    world_map: dict[str, WorldRef] = {}
    channels: dict[str, Channel] = {}
    if sandbox_tools:
        world_map["sandbox"] = WorldRef(factory="sandbox")
    if finish_tool:
        world_map["finish"] = WorldRef(factory="finish")
    if board:
        b = board if isinstance(board, Board) else Board()
        channels[b.name] = Channel(visibility=b.visibility, router=b.router)
        world_map[b.name] = WorldRef(factory="board", prefix=b.prefix)
    if spawn is not None and spawn_tool:
        world_map["spawn"] = WorldRef(factory="spawn")
    items = worlds.items() if isinstance(worlds, dict) else [(None, w) for w in worlds]
    for wname, w in items:
        if isinstance(w, WorldRef):
            ref = w
        elif isinstance(w, W):
            wname = wname or w.name
            ref = WorldRef(factory=w.factory, prefix=w.prefix, kwargs=w.kwargs)
        else:
            ref = WorldRef(factory=w)
        wname = wname or (
            ref.factory if isinstance(ref.factory, str) else _world_name(ref.factory)
        )
        world_map[wname] = ref
    hook_map = {
        event: (fns if isinstance(fns, list) else [fns])
        for event, fns in (hooks or {}).items()
    }
    cfg = TeamConfig(
        name=name,
        program=program,
        roles=role_map,
        instruction_to=instruction_to,
        channels=channels,
        worlds=world_map,
        spawn=spawn,
        budgets=dict(budgets or {}),
        hooks=hook_map,
        barrier=barrier,
        outcome=Outcome(
            reward=reward,
            reward_key=reward_key,
            credit=credit,
            terms={
                k: (v if isinstance(v, Term) else Term(weight=float(v)))
                for k, v in (terms or {}).items()
            },
        ),
        deadline_s=deadline_s,
        engines={
            k: (v if isinstance(v, Engine) else Engine(**v))
            for k, v in (engines or {}).items()
        },
        params=dict(params or {}),
    )
    return cfg.check()


__all__ = ["Board", "Budget", "Engine", "Role", "Spawn", "Term", "W", "team"]
