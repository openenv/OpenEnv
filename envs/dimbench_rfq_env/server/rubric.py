# SPDX-License-Identifier: BSD-3-Clause

"""The reward for a DimBench-RFQ answer: its partial-credit score."""

from __future__ import annotations

from typing import Any

from openenv.core.rubrics import Rubric

try:
    from .scoring import score
except ImportError:
    from server.scoring import score


class DimBenchRfqRubric(Rubric):
    """Scores `action.response` against `observation.answer_key`.

    The reward is the partial-credit score alone, in [0, 1]. A reply with no
    parseable JSON scores 0. The observation's `answered` flag is left to the
    trainer, which can add a small format reward on top if it wants one.
    """

    def forward(self, action: Any, observation: Any) -> float:
        if observation.answer_key is None:
            return 0.0
        return score(action.response, observation.answer_key, observation.scorer)
