# SPDX-License-Identifier: BSD-3-Clause

"""Answer-key rubric for structural review tasks.

Every task carries deterministic checks on fields of the submitted JSON
answer: numbers with a tolerance, true/false findings, and choices. The
check logic follows expert-eval-harness (MIT), where the tasks bundled with
this environment come from.

The episode reward is 0 if a check marked ``critical`` fails, otherwise the
fraction of checks that pass. A critical check is the reviewer's verdict on
safety, such as whether a slab is adequate: a review that gets the numbers
nearly right and the verdict wrong earns nothing.

See RFC 004 for rubric design: rfcs/004-rubrics.md
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from openenv.core.rubrics.base import Rubric

_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def parse_answer(value: Any) -> Optional[Dict[str, Any]]:
    """Return the submitted answer as a dict, or None if it cannot be read.

    Accepts a dict, a JSON object as a string, or text that ends with a
    fenced JSON block.
    """
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    candidates = [text] + list(reversed(_FENCED_JSON.findall(text)))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _check_value(
    check: Mapping[str, Any], answer: Optional[Mapping[str, Any]]
) -> Tuple[bool, str]:
    field = check["field"]
    if answer is None or field not in answer:
        return False, f"{field}: missing"
    got = answer[field]
    kind = check.get("type", "number")
    expected = check["expected"]
    if kind == "number":
        try:
            value = float(str(got).replace(",", ""))
        except ValueError:
            return False, f"{field}: not a number ({got!r})"
        tolerance = max(
            check.get("tol_abs", 0.0), abs(expected) * check.get("tol_rel", 0.0)
        )
        ok = abs(value - expected) <= tolerance
        return ok, f"{field}: got {value:g}, expected {expected:g} ± {tolerance:g}"
    if kind == "bool":
        value = (
            got
            if isinstance(got, bool)
            else str(got).strip().lower() in ("true", "yes", "1")
        )
        return value == expected, f"{field}: got {value}, expected {expected}"
    if kind == "choice":
        ok = str(got).strip().lower() == str(expected).strip().lower()
        return ok, f"{field}: got {got!r}, expected {expected!r}"
    return False, f"{field}: unknown check type {kind!r}"


def check_one(
    check: Mapping[str, Any], answer: Optional[Mapping[str, Any]]
) -> Tuple[bool, str]:
    """Run one check. ``also`` lists other accepted values for the same field."""
    ok, detail = _check_value(check, answer)
    for alternative in [] if ok else check.get("also", []):
        ok_alt, detail_alt = _check_value(dict(check, **alternative), answer)
        if ok_alt:
            return True, detail_alt + " (accepted alternative)"
    return ok, detail


def _submitted_answer(action: Any) -> Optional[Dict[str, Any]]:
    arguments = getattr(action, "arguments", None)
    if isinstance(arguments, Mapping):
        return parse_answer(arguments.get("answer"))
    return parse_answer(action)


class CheckRubric(Rubric):
    """1.0 if the submitted answer passes one check, else 0.0."""

    def __init__(self, check: Mapping[str, Any]):
        super().__init__()
        self.check = dict(check)
        self.critical = bool(check.get("critical", False))
        self.detail = ""

    def forward(self, action: Any, observation: Any) -> float:
        ok, self.detail = check_one(self.check, _submitted_answer(action))
        return 1.0 if ok else 0.0


class ReviewRubric(Rubric):
    """Gate on critical checks, then the fraction of checks passed."""

    def __init__(self, checks: Sequence[Mapping[str, Any]]):
        super().__init__()
        if not checks:
            raise ValueError("a review task needs at least one check")
        self._checks: List[CheckRubric] = []
        for index, check in enumerate(checks):
            rubric = CheckRubric(check)
            setattr(self, f"check_{index}", rubric)
            self._checks.append(rubric)

    def forward(self, action: Any, observation: Any) -> float:
        scores = [rubric(action, observation) for rubric in self._checks]
        if any(
            rubric.critical and score == 0.0
            for rubric, score in zip(self._checks, scores)
        ):
            return 0.0
        return sum(scores) / len(scores)

    def results(self) -> List[Dict[str, Any]]:
        """Outcome of each check from the last evaluation."""
        return [
            {
                "field": rubric.check["field"],
                "passed": rubric.last_score == 1.0,
                "critical": rubric.critical,
                "detail": rubric.detail,
            }
            for rubric in self._checks
        ]
