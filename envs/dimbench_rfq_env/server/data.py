# SPDX-License-Identifier: BSD-3-Clause

"""Where DimBench-RFQ items come from.

Two sources share one interface:

- A Hugging Face dataset id, `deep1024/dimbench-rfq` by default. Splits are loaded
  on first use and cached for the life of the process, shared by every session.
- A local directory holding `items.jsonl` and the PNGs it names, for offline use
  and for the tests in this repository.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_SOURCE = "deep1024/dimbench-rfq"
DEFAULT_CONFIG = "rfq2"
SPLITS = ("train", "test", "hard")
KINDS = (
    "read_title",
    "read_dims",
    "read_callouts",
    "extract_holes",
    "extract_envelope",
    "extract_profile",
)


@dataclass(frozen=True)
class Item:
    """One drawing, one question and its exact answer."""

    item_id: int
    question: str
    answer: str
    kind: str
    scorer: str
    family: str


class ItemTable(Protocol):
    """The read-only view of one split that the environment needs."""

    def __len__(self) -> int: ...

    def kinds(self) -> list[str]: ...

    def item(self, index: int) -> Item: ...

    def image_png(self, index: int) -> bytes: ...


class HubTable:
    """One split of a Hugging Face dataset, with images left undecoded."""

    def __init__(self, repo_id: str, config: str, split: str):
        from datasets import Image, load_dataset

        dataset = load_dataset(repo_id, config, split=split)
        self._data = dataset.cast_column("image", Image(decode=False))
        self._kinds = list(self._data["kind"])

    def __len__(self) -> int:
        return len(self._data)

    def kinds(self) -> list[str]:
        return self._kinds

    def item(self, index: int) -> Item:
        row = self._data[index]
        return Item(
            item_id=int(row["id"]),
            question=row["question"],
            answer=row["answer"],
            kind=row["kind"],
            scorer=row["scorer"],
            family=row.get("family") or "",
        )

    def image_png(self, index: int) -> bytes:
        image = self._data[index]["image"]
        if image.get("bytes"):
            return image["bytes"]
        with open(image["path"], "rb") as handle:
            return handle.read()


class LocalTable:
    """Items read from `<directory>/<split>.jsonl`, with PNG paths relative to it.

    Each line holds the dataset's fields (`id`, `question`, `answer`, `kind`,
    `scorer`, `family`) plus `image`, the PNG's file name.
    """

    def __init__(self, directory: str, split: str):
        self._directory = directory
        path = os.path.join(directory, f"{split}.jsonl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"no {split}.jsonl in {directory}")
        with open(path, encoding="utf-8") as handle:
            self._rows = [json.loads(line) for line in handle if line.strip()]

    def __len__(self) -> int:
        return len(self._rows)

    def kinds(self) -> list[str]:
        return [row["kind"] for row in self._rows]

    def item(self, index: int) -> Item:
        row = self._rows[index]
        return Item(
            item_id=int(row["id"]),
            question=row["question"],
            answer=row["answer"],
            kind=row["kind"],
            scorer=row["scorer"],
            family=row.get("family") or "",
        )

    def image_png(self, index: int) -> bytes:
        with open(
            os.path.join(self._directory, self._rows[index]["image"]), "rb"
        ) as handle:
            return handle.read()


_TABLES: dict[tuple[str, str, str], ItemTable] = {}
_LOCK = threading.Lock()  # guards the two dicts below, held only briefly
_KEY_LOCKS: dict[tuple[str, str, str], threading.Lock] = {}


def load_table(source: str, config: str, split: str) -> ItemTable:
    """Return the table for a split, loading it once per process.

    Args:
        source (`str`):
            A local directory, or a Hugging Face dataset id.
        config (`str`):
            Dataset config. Ignored for a local directory.
        split (`str`):
            `train`, `test` or `hard`.

    Raises:
        ValueError: If `split` is not one of the three above.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
    key = (source, config, split)
    with _LOCK:
        table = _TABLES.get(key)
        if table is not None:
            return table
        key_lock = _KEY_LOCKS.setdefault(key, threading.Lock())
    # Load outside the global lock, so a slow download of one split does not hold
    # up sessions that want a split already loaded; one lock per split still makes
    # concurrent first requests for the same split load it once.
    with key_lock:
        with _LOCK:
            table = _TABLES.get(key)
        if table is None:
            table = (
                LocalTable(source, split)
                if os.path.isdir(source)
                else HubTable(source, config, split)
            )
            with _LOCK:
                _TABLES[key] = table
        return table


def describe(table: ItemTable) -> dict[str, Any]:
    """Item counts by kind, for logging and the README."""
    counts: dict[str, int] = {}
    for kind in table.kinds():
        counts[kind] = counts.get(kind, 0) + 1
    return {"items": len(table), "kinds": counts}
