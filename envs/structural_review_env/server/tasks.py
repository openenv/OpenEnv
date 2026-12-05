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
from typing import Any, Dict, List, Optional

try:
    from .punching_shear import generate_task
except ImportError as exc:
    if "relative import" not in str(exc) and "no known parent package" not in str(exc):
        raise
    from server.punching_shear import generate_task

SOURCES = ("expert", "generated", "mixed")
DEFAULT_DATA_FILE = (
    Path(__file__).resolve().parent.parent / "data" / "expert_tasks.jsonl"
)


def answer_instructions(answer_format: Dict[str, str]) -> str:
    """Closing instruction that names the keys of the JSON answer."""
    lines = "\n".join(
        f'  "{key}": {description}' for key, description in answer_format.items()
    )
    return (
        "\n\nYou can use the calculate tool for arithmetic. When you are done, call "
        "submit_review once with a JSON object that has exactly these keys:\n{\n"
        + lines
        + "\n}"
    )


def load_expert_tasks(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Read the bundled expert tasks, one JSON object per line."""
    path = Path(path) if path else DEFAULT_DATA_FILE
    tasks = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                tasks.append(json.loads(line))
    return tasks


class TaskBank:
    """Hands out review tasks from the expert set and the generator."""

    def __init__(self, data_file: Optional[Path] = None):
        self.expert = load_expert_tasks(data_file)
        self._by_id = {task["id"]: task for task in self.expert}

    def expert_ids(self) -> List[str]:
        return sorted(self._by_id)

    def get(self, task_id: str) -> Dict[str, Any]:
        if task_id not in self._by_id:
            raise KeyError(f"unknown task_id {task_id!r}")
        return dict(self._by_id[task_id])

    def sample(
        self, rng: random.Random, source: str = "mixed", flaw: Optional[str] = None
    ) -> Dict[str, Any]:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if source == "mixed":
            source = rng.choice(["expert", "generated"])
        if source == "expert":
            return dict(rng.choice(self.expert))
        return generate_task(rng, flaw=flaw)
