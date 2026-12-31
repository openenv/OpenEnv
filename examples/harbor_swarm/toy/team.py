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

"""The toy team: three agents, a board, 6 tool calls each, file and board tools only."""

from openenv.harbor.swarm import Board, Budget, Role, team

PROMPT = (
    "You are {name}, one of three agents ({members}) sharing one sandbox. Each of you has only 6 tool calls, so "
    "nobody can do the whole task alone: agree on the board who writes which files (post, read_board), write your "
    "share with write_file (one file per call), and call finish when your share is done."
)


def split_team(agents: int = 3, calls: int = 6, thinking: bool = False):
    return team(
        Role("agent", count=agents, prompt=PROMPT, tools=["write_file", "post", "read_board", "finish"],
             budget=Budget(tool_calls=calls), max_turns=calls + 2, max_tokens=1024,
             nudge="Use a tool call. When your share is done, call finish.",
             request={"chat_template_kwargs": {"enable_thinking": thinking}}),
        name="split-files", board=True, deadline_s=600,
    )
