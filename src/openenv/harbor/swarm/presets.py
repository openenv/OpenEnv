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

"""Preset teams, as Python functions with keyword arguments. Read one, copy it, change it.

    from openenv.harbor.swarm import presets
    cfg = presets.lead_workers(workers=5, train_workers=False)

Every preset mounts shell and file tools on the shared task sandbox plus `finish`, so it runs on an
ordinary Harbor task. On the CLI a preset is named with dashes (`--team lead-workers`).
"""

from __future__ import annotations

from . import (  # noqa: F401  registers preset programs  # noqa: F401  registers built-in worlds
    programs,
    worlds,
)
from .build import team
from .config import Role, Spawn, TeamConfig

COPIES_NOTE = (
    "You are {name}, one of {team_size} agents ({members}). Each of you has your own copy of the task: share "
    "discoveries on the board (post, read_board), but do the work in your own copy; a teammate's success does "
    "not solve yours."
)
TEAM_NOTE = (
    "You are {name}, one of several agents working on the same task in the same sandbox. "
    "Coordinate on the board (post, read_board): split the work, avoid duplicating it, share what helps. "
    "Call finish when your part is done; the team is graded once, after everyone has finished."
)


def solo() -> TeamConfig:
    """One agent: the single-agent baseline, with the same tools as the teams."""
    return team(Role("agent"), name="solo")


def team_of(agents: int = 3) -> TeamConfig:
    """Leaderless team sharing one sandbox and a board."""
    return team(Role("agent", count=agents, prompt=TEAM_NOTE), name="team", board=True)


def lead_workers(workers: int = 3, train_workers: bool = True) -> TeamConfig:
    """A lead splits the task on the board; workers do their parts."""
    return team(
        Role(
            "lead",
            prompt="You are {name}, the lead of a team ({members}). Split the task, post each worker's "
            "assignment on the board, then check and integrate their work. Call finish when done.",
        ),
        Role(
            "worker",
            count=workers,
            train=train_workers,
            prompt="You are {name}, a worker in a team ({members}); the lead posts your assignment on the board. "
            "Read the board first, do your part, post when done or blocked, then call finish.",
        ),
        name="lead-workers",
        board=True,
    )


def checker(workers: int = 2) -> TeamConfig:
    """Workers do the task; a checker verifies and fixes."""
    return team(
        Role("worker", count=workers, prompt=TEAM_NOTE),
        Role(
            "checker",
            prompt="You are {name}, the checker. The workers do the task; you verify their work in the "
            "sandbox, fix mistakes, and post what you fixed. Finish only after the workers have.",
        ),
        name="checker",
        board=True,
    )


def spawn(max_agents: int = 8, max_depth: int = 2) -> TeamConfig:
    """One agent that can start copies of itself, each with a fresh context and a brief."""
    return team(
        Role(
            "agent",
            prompt="You are {name}. You can work alone or start teammates with spawn (each gets a fresh "
            "context and your brief). Split large tasks, never give the same part to two agents, and "
            "finish when your part is done; the team is graded after everyone has finished.",
        ),
        name="spawn",
        board=True,
        spawn=Spawn(roles=["agent"], max_agents=max_agents, max_depth=max_depth),
    )


def orchestrator(max_workers: int = 5, train_workers: bool = False) -> TeamConfig:
    """An orchestrator delegates with spawn; workers are frozen by default (only the orchestrator trains)."""
    return team(
        Role(
            "orchestrator",
            prompt="You are {name}, the orchestrator. Delegate parts of the task with spawn (each "
            "worker gets your brief and a fresh context), read their reports on the board, "
            "and integrate. Finish when done.",
        ),
        Role(
            "worker",
            count=0,
            train=train_workers,
            prompt="You are {name}, a worker started by {parent}. Do the brief, post a short report on the board, "
            "then finish.",
        ),
        name="orchestrator",
        board=True,
        spawn=Spawn(roles=["worker"], max_agents=max_workers + 1, max_depth=1),
    )


def pipeline() -> TeamConfig:
    """Planner, then builder, then reviewer, each handed the previous step's final text."""
    return team(
        Role(
            "planner",
            prompt="You are the planner. Write a short numbered plan; do not implement it.",
        ),
        Role(
            "builder", prompt="You are the builder. Implement the plan in the sandbox."
        ),
        Role(
            "reviewer",
            prompt="You are the reviewer. Check the work in the sandbox and fix what is wrong.",
        ),
        name="pipeline",
        program="pipeline",
    )


def debate(agents: int = 3, rounds: int = 3) -> TeamConfig:
    """Everyone answers, then revises after reading the others' answers, `rounds` times."""
    return team(
        Role("agent", count=agents),
        name="debate",
        program="rounds",
        params={"rounds": rounds},
    )


def rounds(
    agents: int = 4,
    rounds: int = 2,
    final: str = "The discussion is over. Write your final answer now.",
) -> TeamConfig:
    """s3-style: each member gets its own input, a talking phase on the board, then a final answer."""
    return team(
        Role("agent", count=agents, inputs="per_member"),
        name="rounds",
        program="rounds",
        board=True,
        params={"rounds": rounds, "final": final},
    )


def plan_build_review(builders: int = 2, train_reviewer: bool = False) -> TeamConfig:
    """A planner, builders sharing the board, and a (frozen by default) reviewer, in that order."""
    return team(
        Role(
            "planner",
            prompt="You are the planner. Inspect the sandbox and write a plan.",
        ),
        Role(
            "builder", count=builders, prompt=TEAM_NOTE + " The plan is in your prompt."
        ),
        Role(
            "reviewer",
            train=train_reviewer,
            prompt="You are the reviewer. Verify and fix the work.",
        ),
        name="plan-build-review",
        program="pipeline",
        board=True,
    )


def copies(agents: int = 4, reward: str = "mean") -> TeamConfig:
    """Legion's swarm: every agent works on its own copy of the task (its own sandbox and grade) and they
    share findings on a board. Team reward = `reward` over the copies; each member's credit is its own grade."""
    return team(
        Role("agent", count=agents, sandbox="own", prompt=COPIES_NOTE),
        name="copies",
        board=True,
        reward=reward,
        credit="own",
    )


def organisation(
    max_specialists: int = 8,
    plan_mode: bool = True,
    exit_reviews: bool = True,
    train_specialists: bool = True,
    underhire_weight: float = 0.0,
    max_turns: int = 200,
    deadline_s: float = 3600.0,
) -> TeamConfig:
    """Avalon-M1's agent organisation: a CEO plans, hires up to `max_specialists` live specialists (a role,
    a description, a tool set), fires and retools them; channels with subscription levels, direct
    messages, an archive, readable traces; one collective reward. `underhire_weight` adds Avalon's
    underhire penalty (per unused payroll slot at the peak) as an outcome term."""
    from .build import W
    from .config import Term
    from .org import CEO_PROMPT, organisation as program, OrgWorld

    return team(
        Role(
            "ceo",
            prompt=CEO_PROMPT.format(max_specialists=max_specialists),
            nudge=None,
            max_turns=max_turns,
        ),
        Role(
            "specialist",
            count=0,
            train=train_specialists,
            nudge=None,
            max_turns=max_turns,
        ),
        name="organisation",
        program=program,
        finish_tool=False,
        spawn_tool=False,
        barrier="program",
        worlds=[
            W(
                OrgWorld,
                name="org",
                kwargs={"max_specialists": max_specialists, "plan_mode": plan_mode},
            )
        ],
        spawn=Spawn(
            roles=["specialist"], max_agents=1 + 4 * max_specialists, max_depth=1
        ),
        params={"exit_reviews": exit_reviews},
        deadline_s=deadline_s,
        terms={"org/underhire": Term(weight=-underhire_weight)}
        if underhire_weight
        else None,
    )


PRESETS = {
    "solo": solo,
    "team": team_of,
    "lead-workers": lead_workers,
    "checker": checker,
    "spawn": spawn,
    "orchestrator": orchestrator,
    "pipeline": pipeline,
    "debate": debate,
    "rounds": rounds,
    "plan-build-review": plan_build_review,
    "copies": copies,
    "organisation": organisation,
}
