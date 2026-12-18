# SPDX-License-Identifier: BSD-3-Clause

"""Task sources for the structural review environment.

- ``expert``: fixed tasks written by a structural engineer, each with an
  answer key and notes on the wrong answers models tend to give. They are
  bundled in ``data/expert_tasks.jsonl``.
- ``generated``: punching shear reviews drawn by ``punching_shear``, as
  many as needed, each with a computed key.
- ``mixed``: either source with equal probability.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from .punching_shear import generate_task
except ImportError as exc:
    if "relative import" not in str(exc) and "no known parent package" not in str(exc):
        raise
    from server.punching_shear import generate_task

SOURCES = ("expert", "generated", "mixed")
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "expert_tasks.jsonl"


def answer_instructions(answer_format: Dict[str, str]) -> str:
    """
    Closing instruction of a task, naming the keys of the JSON answer.

    Args:
        answer_format (`dict[str, str]`):
            Each key of the answer and a short description of its value.

    Returns:
        `str`: Text to append to the task prompt.
    """
    lines = "\n".join(
        f'  "{key}": {description}' for key, description in answer_format.items()
    )
    return (
        "\n\nYou can use the calculate tool for arithmetic. When you are done, call "
        "submit_review once with a JSON object that has exactly these keys:\n{\n"
        + lines
        + "\n}"
    )


class TaskBank:
    """
    Hands out review tasks: the bundled expert tasks, and generated ones.

    Attributes:
        expert (`list[dict]`):
            The expert tasks, in file order.
    """

    def __init__(self):
        with DATA_FILE.open(encoding="utf-8") as handle:
            self.expert = [json.loads(line) for line in handle if line.strip()]
        self._by_id = {task["id"]: task for task in self.expert}

    def get(self, task_id: str) -> Dict[str, Any]:
        """
        Return one expert task.

        Args:
            task_id (`str`):
                The task's `id`, for example `str-ld-llr-column`.

        Returns:
            `dict`: The task.
        """
        if task_id not in self._by_id:
            raise KeyError(f"unknown task_id {task_id!r}")
        return dict(self._by_id[task_id])

    def sample(
        self, rng: random.Random, source: str = "mixed", flaw: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Draw a task.

        Args:
            rng (`random.Random`):
                Random number generator; the same state gives the same task.
            source (`str`, *optional*, defaults to `"mixed"`):
                `expert`, `generated` or `mixed`.
            flaw (`str`, *optional*):
                For generated tasks, the error planted in the submittal.

        Returns:
            `dict`: The task.
        """
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if source == "mixed":
            source = rng.choice(["expert", "generated"])
        if source == "expert":
            return dict(rng.choice(self.expert))
        return generate_task(rng, flaw=flaw)
