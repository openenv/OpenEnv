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

"""A team rollout as one TRL AsyncGRPO `Rollout`.

AsyncGRPO turns a rollout's `turns` into training rows: a turn whose prompt extends the current row
continues it, any other turn starts a new row. It compares a turn with the last row only, so turns
are emitted member by member (interleaving members would start a row at every switch). Each member
therefore becomes its own row (more if its context was rewritten), and the team reward reaches every
row of the team: s3's team learner.

Only trained members' calls are emitted; frozen members (`train: false`) were captured as `eval`.
Per-member credit is returned beside the rollout for an advantage hook that wants it
(`member_of_row` says which member a row belongs to).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import MemberResult, TeamRolloutResult


@dataclass(frozen=True)
class TurnRecordLike:
    prompt_ids: list[int]
    output_ids: list[int]
    output_log_probs: list[float]
    output_mask: list[int] | None = None


@dataclass
class TeamSample:
    """What a trainer needs from one team: the rollout, plus who produced which turns."""

    rollout: Any
    reward: float | None
    credit: dict[str, float] = field(default_factory=dict)
    member_turns: dict[str, int] = field(
        default_factory=dict
    )  # member -> number of turns emitted
    member_prompts: dict[str, list[int]] = field(
        default_factory=dict
    )  # member -> first prompt ids

    def member_of_row(self, input_ids: list[int]) -> str | None:
        """The member whose first prompt a training row starts with."""
        for name, prompt in self.member_prompts.items():
            if prompt and list(input_ids[: len(prompt)]) == prompt:
                return name
        return None


def member_turns(member: MemberResult) -> list[TurnRecordLike]:
    out = []
    for t in member.turns:
        if (
            t.role != "agent"
            or t.discarded
            or not t.trainable
            or not t.completion_token_ids
        ):
            continue
        mask = None
        if t.loss_mask is not None:
            mask = list(t.loss_mask[len(t.prompt_token_ids) :])
        out.append(
            TurnRecordLike(
                list(t.prompt_token_ids),
                list(t.completion_token_ids),
                list(t.per_token_logps),
                mask,
            )
        )
    return out


def to_trl_rollout(
    result: TeamRolloutResult, *, rollout_id: str | None = None
) -> TeamSample:
    """`TeamRolloutResult` -> `TeamSample` whose `.rollout` is a TRL `Rollout` (or a plain stand-in
    with the same fields when TRL is not installed). An ungraded team gives `reward=None` and no turns,
    which TRL treats as a failed rollout."""
    try:
        from trl.trainer.async_grpo_trainer import Rollout, TurnRecord
    except ImportError:  # usable without TRL (tests, inspection)
        Rollout, TurnRecord = _PlainRollout, TurnRecordLike

    turns: list[Any] = []
    counts: dict[str, int] = {}
    prompts: dict[str, list[int]] = {}
    if result.ok and result.reward is not None:
        for m in result.trainable_members:
            records = member_turns(m)
            counts[m.name] = len(records)
            if records:
                prompts[m.name] = records[0].prompt_ids
            for r in records:
                kwargs = {
                    "prompt_ids": r.prompt_ids,
                    "output_ids": r.output_ids,
                    "output_log_probs": r.output_log_probs,
                }
                if r.output_mask is not None:
                    kwargs["output_mask"] = r.output_mask
                turns.append(TurnRecord(**kwargs))
    summary = f"{result.task_id} team={result.team} reward={result.reward} members={len(result.members)}"
    kwargs = {
        "completion": [{"role": "assistant", "content": summary}],
        "completion_ids": [x for t in turns for x in t.output_ids],
        "turns": turns,
        "reward": result.reward if turns else None,
    }
    if rollout_id is not None:
        kwargs["rollout_id"] = rollout_id
    return TeamSample(
        Rollout(**kwargs), result.reward, dict(result.credit), counts, prompts
    )


@dataclass
class _PlainRollout:
    completion: list[dict[str, Any]]
    completion_ids: list[int]
    turns: list[Any]
    reward: float | None = None
    rollout_id: str = ""
