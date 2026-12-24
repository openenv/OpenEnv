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

"""Legion's escape-room swarm as a Python team: N agents, each in its own AgentEscapeBench room, one board.

Legion's experiment (experiments/escape-room) runs four agents on one difficulty-20 room: every agent has
its own copy of the room (three containers: the agent's shell, the puzzle server, an execution worker),
they share findings on a board, and each copy is won only by a correct `escape submit-answer` within
500 puzzle actions. Here that is `sandbox="own"` (one Harbor Trial per agent, graded on its own copy)
plus a board; the team reward is the mean of the copies' grades and each agent's credit is its own.

    from escape_room.team import escape_team
    await run_team_rollout(room_dir, team=escape_team(agents=4), llm_url=..., model=..., sandbox="docker")
"""

from openenv.harbor.swarm import Role, team

PROMPT = """You are {name}, one of {team_size} agents ({members}) solving the same escape-room puzzle. Each of \
you has an independent copy of the room: share what you discover on the board, but reproduce the prerequisite \
actions in your own room. You must escape your own copy even if a teammate already has.

Work with the `escape` command through bash (start with `escape observe`). Introduce yourself on the board with \
post, then claim an unclaimed branch or node in a short message. Use read_board after every three puzzle actions \
to pick up teammates' findings and avoid repeating their failed attempts.

Post only verified findings, useful failed inputs or a specific request for help, each under 500 characters: \
the node, the exact arguments, the output and what the puzzle confirmed. Keep exact values and newlines. When \
you use a teammate's result, credit them. Never post the victory string before it is verified, and never post \
private verifier files.

Investigate each entity to learn its exact interface before calling it; carry outputs into later calls and do \
not guess intermediate values; supply all required parameters together. If feedback flags one wrong parameter, \
keep the others. The victory node id is public; the victory string is what its prerequisites produce. Only a \
successful `escape submit-answer` (is_win: true) counts: post a short verified-success message, then stop. After \
a failed attempt, revise and continue until you escape or your budget ends."""


def escape_team(agents: int = 4, max_turns: int = 200, deadline_s: float = 1200.0, max_tokens: int | None = None,
                thinking: bool | None = None):
    """Legion's escape-room swarm. `max_turns` is Legion's `agent_max_turns`; `deadline_s` the task's
    20-minute agent timeout."""
    request = {} if thinking is None else {"chat_template_kwargs": {"enable_thinking": thinking}}
    return team(
        Role("agent", count=agents, sandbox="own", prompt=PROMPT, tools=["bash", "post", "read_board"],
             max_turns=max_turns, max_tokens=max_tokens, nudge=None, request=request),
        name="escape-room", board=True, finish_tool=False, reward="mean", credit="own", deadline_s=deadline_s,
    )
