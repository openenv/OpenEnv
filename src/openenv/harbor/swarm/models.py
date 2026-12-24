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

"""What one team rollout returns. The schema every trainer reads, whatever the team looked like."""

from __future__ import annotations

from typing import Any

from openenv.harbor.models import HarborConversation, HarborTurn
from pydantic import BaseModel, Field


class MemberRun(BaseModel):
    stop: str
    turns: int = 0
    tool_calls: int = 0
    error: str | None = None


class MemberResult(BaseModel):
    """One member: who it was, what it did, and its captured model calls."""

    name: str
    role: str
    parent: str | None = None
    depth: int = 0
    train: bool = True
    session_id: str | None = None
    rollout_type: str = "eval"
    turns: list[HarborTurn] = Field(default_factory=list)
    conversations: list[HarborConversation] = Field(default_factory=list)
    n_turns: int = 0
    n_trainable_tokens: int = 0
    runs: list[MemberRun] = Field(default_factory=list)
    tool_calls: int = 0
    credit: float | None = None
    findings: list[str] = Field(default_factory=list)


class TeamRolloutResult(BaseModel):
    """One team episode, graded once.

    `reward` is the training signal: the verifier's headline reward (or the config's reward function)
    plus any configured terms. `None` means ungraded (an infrastructure failure), never a 0.
    `credit` is per member, from the verifier's `credit/<member>` keys or the config's credit rule.
    """

    team_id: str
    team: str = ""
    task_id: str = ""
    task_name: str = ""
    dataset: str = ""
    sandbox: str = ""
    trial_name: str = ""
    reward: float | None = None
    verifier_reward: float | None = None
    reward_key: str = ""
    rewards: dict[str, float] = Field(default_factory=dict)
    terms: dict[str, float] = Field(default_factory=dict)
    credit: dict[str, float] = Field(default_factory=dict)
    members: list[MemberResult] = Field(default_factory=list)
    rollout_type: str = "eval"
    timed_out: bool = False
    wall_s: float = 0.0
    events: list[dict[str, Any]] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    error: str | None = None
    findings: list[str] = Field(default_factory=list)

    def member(self, name: str) -> MemberResult:
        return next(m for m in self.members if m.name == name)

    @property
    def trainable_members(self) -> list[MemberResult]:
        return [m for m in self.members if m.train and m.rollout_type == "train"]

    def summary(self) -> str:
        r = "ungraded" if self.reward is None else f"reward={self.reward:.3f}"
        own = (
            any(k.startswith("credit/") for k in self.rewards)
            and len(set(self.credit.values())) > 1
        )
        names = ", ".join(
            f"{m.name}({m.n_turns}t"
            + (f", {self.credit[m.name]:.2f}" if own and m.name in self.credit else "")
            + ")"
            for m in self.members
        )
        flag = " TIMED OUT" if self.timed_out else ""
        err = f"  error: {self.error}" if self.error else ""
        return f"{'ok' if self.ok else 'FAIL'}  {r}  members: {names}  {self.wall_s:.0f}s{flag}{err}"
