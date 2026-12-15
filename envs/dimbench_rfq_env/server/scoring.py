# SPDX-License-Identifier: BSD-3-Clause

"""Partial-credit scoring for DimBench-RFQ answers.

A reply is scored on the JSON inside its last `<answer></answer>` block. Each item
names one of four scorers:

- `fields`: the fraction of answer-key leaves matched, with every extra predicted
  leaf counted against the answer (title block, turned profile).
- `records`: records matched one to one, greedily by field score; missing and
  extra records score zero (hole table).
- `multiset`: F1 between printed strings, counting repeats (dimension and callout
  lists, where copying the text exactly is the task).
- `envelope`: `fields`, with length and width accepted in either order. The
  reference repository uses it for its hand-labelled real drawings. The dataset's
  generated drawings use `fields` for `extract_envelope`, because their answer
  key fixes the length as the part's horizontal extent as drawn; the env keeps the
  scorer each item names, so rewards stay equal to the published scores.

Numbers match within 0.0051. Strings compare after case folding, removing
whitespace and unifying common spellings (`⌀`/`Ø`, `THROUGH`/`THRU`, `×`/`X`).

This is the reference scorer from https://github.com/Deepesh1024/DimBench-RL
(`scoring.py`), unchanged in behaviour, so rewards here equal the scores reported
for the dataset's baselines. (Both copies count non-object entries in a hole list
as extra records; no published reply contains one, so no published score moved.)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

SCORERS_AVAILABLE = ("fields", "records", "multiset", "envelope")

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.I | re.S)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
_NULLS = ("", "null", "n/a", "-", "none", "—")
_SPELLINGS = (
    ("⌀", "Ø"),
    ("∅", "Ø"),
    ("Φ", "Ø"),
    ("φ", "Ø"),
    ("⌵", ""),
    ("⌴", ""),
    ("↧", ""),
    ("▼", ""),
    ("▽", ""),
    ("⊥", ""),
    ("▷", ""),
    ("⏷", ""),
    ("DIA", "Ø"),
    ("×", "X"),
    ("+/-", "±"),
    ("+-", "±"),
    ("Μ", "µ"),
    ("THROUGH", "THRU"),
    ("−", "-"),
    ("–", "-"),
    (",", "."),
)
# Wording a single field value may carry on the sheet, stripped before comparing.
_WRAPPERS = [
    (re.compile(pattern), repl)
    for pattern, repl in (
        (r"^(SURFACEROUGHNESS|GENERALTOLERANCES?|TOLERANCES?PER|PER)", ""),
        (r"(UNLESS(OTHERWISE)?STATED|UNLESS(OTHERWISE)?SPECIFIED)\.?$", ""),
        (r"^(RA\d+(\.\d+)?)(µM|UM)$", r"\1"),
        (r"^(M\d+(\.\d+)?)X\.(\d)", r"\1X0.\3"),
        (r"^(M\d+(\.\d+)?(X\d+(\.\d+)?)?)-\d[GH]$", r"\1"),
    )
]


def parse_answer(text: str) -> Any:
    """Return the JSON inside the last `<answer></answer>` block, or `None`.

    Tolerates a ```json fence and stray text around the JSON.
    """
    blocks = _ANSWER.findall(text or "")
    if not blocks:
        return None
    body = re.sub(r"^```(?:json)?|```$", "", blocks[-1].strip(), flags=re.I).strip()
    try:
        return json.loads(body)
    except ValueError:
        for open_char, close_char in (("[", "]"), ("{", "}")):
            start, end = body.find(open_char), body.rfind(close_char)
            if 0 <= start < end:
                try:
                    return json.loads(body[start : end + 1])
                except ValueError:
                    pass
    return None


def norm(value: Any) -> str:
    """Case-fold, unify common spellings and drop whitespace."""
    text = str(value).upper()
    for old, new in _SPELLINGS:
        text = text.replace(old, new)
    return re.sub(r"\s+", "", text)


def canon(value: Any) -> str:
    """`norm()` plus removal of wording around a single field value."""
    text = norm(value)
    for pattern, repl in _WRAPPERS:
        text = pattern.sub(repl, text)
    return text


def _is_null(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in _NULLS)


def match(pred: Any, gold: Any) -> bool:
    """Whether one predicted leaf matches one answer-key leaf."""
    if gold is None:
        return _is_null(pred)
    if isinstance(gold, bool) or isinstance(pred, bool):
        return pred == gold
    if isinstance(gold, (int, float)):
        if isinstance(pred, (int, float)):
            value = float(pred)
        else:
            numbers = _NUMBER.findall(str(pred)) if pred is not None else []
            if len(numbers) != 1:
                return False
            value = float(numbers[0])
        return abs(value - gold) < 0.0051
    return (
        pred is not None
        and not isinstance(pred, (dict, list))
        and canon(pred) == canon(gold)
    )


def flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested JSON to `{"a.0.b": leaf}`, with lower-cased keys."""
    if isinstance(obj, dict) and obj:
        out: dict[str, Any] = {}
        for key, value in obj.items():
            out.update(flatten(value, f"{prefix}{str(key).strip().lower()}."))
        return out
    if isinstance(obj, list) and obj:
        out = {}
        for index, value in enumerate(obj):
            out.update(flatten(value, f"{prefix}{index}."))
        return out
    return {prefix[:-1]: (None if obj in ({}, []) else obj)}


def score_fields(pred: Any, gold: Any) -> float:
    """Fraction of answer-key leaves matched; every extra predicted leaf counts against."""
    if not isinstance(pred, (dict, list)):
        return 0.0
    gold_leaves, pred_leaves = flatten(gold), flatten(pred)
    hits = sum(match(pred_leaves.get(key), value) for key, value in gold_leaves.items())
    extra = sum(
        1
        for key, value in pred_leaves.items()
        if key not in gold_leaves and not _is_null(value)
    )
    return hits / (len(gold_leaves) + extra)


def score_records(pred: Any, gold: Any) -> float:
    """Records matched one to one, greedily by field score; missing and extra records score 0.

    Entries that are not objects can never match, but they still count as extra
    records, so they lower the score instead of being ignored.
    """
    if not isinstance(pred, list):
        return 0.0
    if not gold and not pred:
        return 1.0
    predicted = len(pred)
    pred = [record for record in pred if isinstance(record, dict)]
    pairs = sorted(
        (
            (score_fields(p, g), i, j)
            for i, g in enumerate(gold)
            for j, p in enumerate(pred)
        ),
        reverse=True,
    )
    used_gold, used_pred, total = set(), set(), 0.0
    for value, i, j in pairs:
        if i not in used_gold and j not in used_pred:
            used_gold.add(i)
            used_pred.add(j)
            total += value
    return total / max(len(gold), predicted)


def score_multiset(pred: Any, gold: Any) -> float:
    """F1 between the printed strings, counting repeats.

    Entries that are objects or lists can never match, but they still count as
    predictions, so they lower precision instead of being ignored.
    """
    if not isinstance(pred, list):
        return 0.0
    if not gold and not pred:
        return 1.0
    predicted = Counter(norm(x) for x in pred if not isinstance(x, (dict, list)))
    expected = Counter(norm(x) for x in gold)
    common = sum((predicted & expected).values())
    total = len(pred) + sum(expected.values())
    return 2 * common / total if total else 0.0


def score_envelope(pred: Any, gold: Any) -> float:
    """Stock envelope, with length and width accepted in either order."""
    if not isinstance(gold, dict) or "width" not in gold:
        return score_fields(pred, gold)
    swapped = dict(gold, length=gold["width"], width=gold["length"])
    return max(score_fields(pred, gold), score_fields(pred, swapped))


_SCORERS = {
    "fields": score_fields,
    "records": score_records,
    "multiset": score_multiset,
    "envelope": score_envelope,
}


def score(text: str, answer: Any, scorer: str) -> float:
    """Score one reply against its answer key, in [0, 1].

    Args:
        text (`str`):
            The model's full reply.
        answer (`str` or JSON value):
            The answer key, as a JSON string or already parsed.
        scorer (`str`):
            One of `fields`, `records`, `multiset` or `envelope`.

    Raises:
        ValueError: If `scorer` is not one of the four above.
    """
    if scorer not in _SCORERS:
        raise ValueError(
            f"unknown scorer {scorer!r}, expected one of {SCORERS_AVAILABLE}"
        )
    pred = parse_answer(text)
    if pred is None:
        return 0.0
    gold = json.loads(answer) if isinstance(answer, str) else answer
    return float(_SCORERS[scorer](pred, gold))
