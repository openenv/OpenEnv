# SPDX-License-Identifier: BSD-3-Clause

"""The DimBench-RFQ environment.

Reading machining drawings the way a quotation engineer does. Each episode serves
one drawing and one question: the title block, every printed dimension, the hole
and thread callouts, the hole table, the stock envelope or a shaft's turned
profile. The model answers with JSON inside `<answer></answer>`; the reward is a
partial-credit score against an exact answer key, because the drawings are
generated from CAD solids.

Episodes are a single exchange. The task is reading, and a second attempt after
seeing the score would leak the answer.
"""

from __future__ import annotations

import base64
import html
import os
import random
from typing import Any, Optional

from openenv.core.env_server.interfaces import Environment

try:
    from ..models import DimBenchRfqAction, DimBenchRfqObservation, DimBenchRfqState
    from .data import DEFAULT_CONFIG, DEFAULT_SOURCE, Item, KINDS, load_table
    from .rubric import DimBenchRfqRubric
    from .scoring import parse_answer
except ImportError:
    from models import DimBenchRfqAction, DimBenchRfqObservation, DimBenchRfqState
    from server.data import DEFAULT_CONFIG, DEFAULT_SOURCE, Item, KINDS, load_table
    from server.rubric import DimBenchRfqRubric
    from server.scoring import parse_answer


class DimBenchRfqEnvironment(
    Environment[DimBenchRfqAction, DimBenchRfqObservation, DimBenchRfqState]
):
    """Serves DimBench-RFQ items and scores the answers.

    Args:
        source (`str`, *optional*):
            Hugging Face dataset id or a local directory. Defaults to the
            `DIMBENCH_RFQ_SOURCE` variable, else `deep1024/dimbench-rfq`.
        config (`str`, *optional*):
            Dataset config. Defaults to `DIMBENCH_RFQ_CONFIG`, else `rfq2`.
        split (`str`, *optional*):
            Default split: `train` for training, `test` or `hard` for
            evaluation. Defaults to `DIMBENCH_RFQ_SPLIT`, else `train`. A reset
            can override it.
        return_image (`bool`, *optional*, defaults to `True`):
            Include the drawing in the reset observation. Turn off only when the
            harness fetches images itself.

    Examples:

    ```python
    env = DimBenchRfqEnvironment(split="test")
    observation = env.reset(seed=0)
    print(observation.question)
    result = env.step(DimBenchRfqAction(response="<answer>{}</answer>"))
    print(result.reward, result.feedback)
    ```
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(
        self,
        source: str | None = None,
        config: str | None = None,
        split: str | None = None,
        return_image: bool = True,
    ):
        super().__init__(rubric=DimBenchRfqRubric())
        self._source = source or os.environ.get("DIMBENCH_RFQ_SOURCE", DEFAULT_SOURCE)
        self._config = config or os.environ.get("DIMBENCH_RFQ_CONFIG", DEFAULT_CONFIG)
        self._split = split or os.environ.get("DIMBENCH_RFQ_SPLIT", "train")
        self._return_image = return_image
        self._state = DimBenchRfqState()
        self._item: Item | None = None
        self._image = b""

    @property
    def state(self) -> DimBenchRfqState:
        """[`DimBenchRfqState`]: The current episode state."""
        return self._state

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> DimBenchRfqObservation:
        """Pick an item and return its drawing and question.

        Args:
            seed (`int`, *optional*):
                Makes the item choice reproducible.
            episode_id (`str`, *optional*):
                Identifier recorded on the state.
            index (`int`, *optional*):
                Serve the item at this row of the split. Takes precedence over
                `seed` and `kind`; an evaluation loop walks `index` from 0 to
                the split's length.
            kind (`str`, *optional*):
                Only sample items of this task kind.
            split (`str`, *optional*):
                Override the environment's default split for this episode.

        Returns:
            [`DimBenchRfqObservation`]: With the question and drawing, `done`
                false and no reward.

        Raises:
            ValueError: If `kind` or `split` is unknown, or no item matches.
            IndexError: If `index` is outside the split.
        """
        split = kwargs.get("split") or self._split
        table = load_table(self._source, self._config, split)
        index = kwargs.get("index")
        kind = kwargs.get("kind")
        if index is not None:
            index = int(index)
            if not 0 <= index < len(table):
                raise IndexError(
                    f"index {index} is outside the {split} split (0..{len(table) - 1})"
                )
        else:
            if kind is not None and kind not in KINDS:
                raise ValueError(f"unknown kind {kind!r}, expected one of {KINDS}")
            candidates = [
                i for i, k in enumerate(table.kinds()) if kind is None or k == kind
            ]
            if not candidates:
                raise ValueError(f"no {kind} items in the {split} split")
            index = random.Random(seed).choice(candidates)

        self._item = table.item(index)
        self._image = table.image_png(index)
        self._state = DimBenchRfqState(
            episode_id=episode_id,
            step_count=0,
            item_id=self._item.item_id,
            split=split,
            config=self._config,
            submitted=False,
        )
        return self._apply_transform(
            DimBenchRfqObservation(
                question=self._item.question,
                image_png_base64=base64.b64encode(self._image).decode()
                if self._return_image
                else None,
                item_id=self._item.item_id,
                kind=self._item.kind,
                split=split,
                config=self._config,
                family=self._item.family,
                scorer=self._item.scorer,
                done=False,
                reward=None,
            )
        )

    def step(
        self,
        action: DimBenchRfqAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> DimBenchRfqObservation:
        """Score the reply and end the episode.

        Args:
            action ([`DimBenchRfqAction`]):
                The model's reply.
            timeout_s (`float`, *optional*):
                Unused; scoring is pure Python and fast.

        Returns:
            [`DimBenchRfqObservation`]: With `done` true, the reward, and the
                answer key.

        Raises:
            RuntimeError: If called before `reset()` or after the answer was
                already scored.
        """
        if self._item is None:
            raise RuntimeError("reset() must be called before step()")
        if self._state.submitted:
            raise RuntimeError("this episode is over; call reset() for the next item")

        item = self._item
        self._state.step_count += 1
        self._state.submitted = True
        answered = parse_answer(action.response) is not None
        observation = DimBenchRfqObservation(
            question=item.question,
            item_id=item.item_id,
            kind=item.kind,
            split=self._state.split,
            config=self._config,
            family=item.family,
            scorer=item.scorer,
            answered=answered,
            answer_key=item.answer,
            done=True,
        )
        reward = float(self._apply_rubric(action, observation))
        observation.reward = reward
        observation.score = reward
        observation.exact = reward >= 0.999
        if not answered:
            observation.feedback = (
                "No parseable JSON inside <answer></answer>; scored 0."
            )
        elif observation.exact:
            observation.feedback = "Fully correct."
        else:
            observation.feedback = (
                f"Partial credit {reward:.3f} ({item.scorer} scorer); see answer_key."
            )
        return self._apply_transform(observation)

    def render_web(self, observation: dict[str, Any]) -> Optional[str]:
        """Show the drawing and question on reset, then the score and answer key."""
        if "question" not in observation:
            return None
        parts = []
        if self._image:
            parts.append(
                '<img alt="Machining drawing" style="max-width:100%;background:white;border-radius:6px" '
                f'src="data:image/png;base64,{base64.b64encode(self._image).decode()}">'
            )
        parts.append(f"<p>{html.escape(observation['question'])}</p>")
        if observation.get("answer_key") is not None:
            parts.append(
                f"<p><b>reward {observation.get('score', 0.0):.3f}</b> · {html.escape(observation.get('feedback', ''))}</p>"
            )
            parts.append(
                f"<pre style='white-space:pre-wrap'>{html.escape(observation['answer_key'])}</pre>"
            )
        return (
            '<div style="max-width:720px;color:var(--body-text-color)">'
            + "".join(parts)
            + "</div>"
        )
