# SPDX-License-Identifier: BSD-3-Clause

"""Wire types for the DimBench-RFQ environment.

One episode is one machining drawing and one question about it. `reset()` returns
the drawing and the question; `step()` takes the model's reply, scores the JSON in
its `<answer></answer>` block against the exact answer key, and ends the episode.
"""

from __future__ import annotations

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class DimBenchRfqAction(Action):
    """The model's reply to the question.

    Attributes:
        response (`str`):
            The full reply. Only the JSON inside the last `<answer></answer>`
            block is scored, so reasoning before it is allowed.
    """

    response: str = Field(
        ..., description="Model reply with JSON inside <answer></answer>"
    )


class DimBenchRfqObservation(Observation):
    """A drawing and its question, and after `step()`, the score.

    Attributes:
        question (`str`):
            The question, which says what JSON to return.
        image_png_base64 (`str` or `None`):
            The drawing as a base64 PNG. `None` when the environment was built
            with `return_image=False`, and on the observation `step()` returns.
        item_id (`int`):
            Row id within the split, stable across releases of a config.
        kind (`str`):
            Task kind: `read_title`, `read_dims`, `read_callouts`,
            `extract_holes`, `extract_envelope` or `extract_profile`.
        split (`str`):
            Dataset split the item came from.
        config (`str`):
            Dataset config (`rfq2` by default).
        family (`str`):
            Part family, for example `prismatic`, `turned` or `flange`.
        scorer (`str`):
            How the answer is scored: `fields`, `records`, `multiset` or
            `envelope`.
        score (`float`):
            Partial-credit score in [0, 1]. Zero before `step()`.
        exact (`bool`):
            Whether the answer was fully correct.
        answered (`bool`):
            Whether the reply contained parseable JSON inside `<answer></answer>`.
            Useful as a separate format reward.
        answer_key (`str` or `None`):
            The exact answer, as JSON. Revealed only once the episode is over.
        feedback (`str`):
            One line explaining the score.
    """

    question: str = ""
    image_png_base64: str | None = None
    item_id: int = -1
    kind: str = ""
    split: str = ""
    config: str = ""
    family: str = ""
    scorer: str = ""
    score: float = 0.0
    exact: bool = False
    answered: bool = False
    answer_key: str | None = None
    feedback: str = ""


class DimBenchRfqState(State):
    """Internal state of an episode.

    Attributes:
        item_id (`int`):
            The item served this episode, or -1 before the first reset.
        split (`str`):
            Its split.
        config (`str`):
            Its dataset config.
        submitted (`bool`):
            Whether the single allowed answer has been scored.
    """

    item_id: int = -1
    split: str = ""
    config: str = ""
    submitted: bool = False
