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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.rubrics.base import Rubric


def parse_answer(value: Any) -> Optional[Dict[str, Any]]:
    """
    Read a submitted answer.

    Args:
        value (`dict` or `str`):
            The answer as a dict or as a JSON object in a string.

    Returns:
        `dict` or `None`: The answer, or `None` if it is not a JSON object.
    """
    if isinstance(value, Mapping):
        return dict(value)
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def check_one(
    check: Mapping[str, Any], answer: Optional[Mapping[str, Any]]
) -> Tuple[bool, str]:
    """
    Run one check of an answer key.

    Args:
        check (`dict`):
            The check: `field`, `type` (`number`, `bool` or `choice`),
            `expected`, and for numbers `tol_abs` and/or `tol_rel`.
        answer (`dict`, *optional*):
            The submitted answer.

    Returns:
        `tuple[bool, str]`: Whether the check passes, and a one-line detail.
    """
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
        if isinstance(got, bool):
            value = got
        else:
            text = str(got).strip().lower()
            if text not in ("true", "false", "yes", "no"):
                return False, f"{field}: not true or false ({got!r})"
            value = text in ("true", "yes")
        return value == expected, f"{field}: got {value}, expected {expected}"
    if kind == "choice":
        ok = str(got).strip().lower() == str(expected).strip().lower()
        return ok, f"{field}: got {got!r}, expected {expected!r}"
    return False, f"{field}: unknown check type {kind!r}"


class CheckRubric(Rubric):
    """
    Score one check of the answer key: 1.0 if the submitted answer passes it,
    else 0.0.

    Args:
        check (`dict`):
            The check, as in [`check_one`]. `critical` marks a verdict check.
    """

    def __init__(self, check: Mapping[str, Any]):
        super().__init__()
        self.check = dict(check)
        self.critical = bool(check.get("critical", False))
        self.detail = ""

    def forward(self, action: CallToolAction, observation: Any) -> float:
        answer = parse_answer(action.arguments.get("answer"))
        ok, self.detail = check_one(self.check, answer)
        return 1.0 if ok else 0.0


class ReviewRubric(Rubric):
    """
    Score a submitted review: 0.0 if a critical check fails, otherwise the
    fraction of checks that pass. Each check is a child [`CheckRubric`].

    Args:
        checks (`list[dict]`):
            The checks of the task's answer key.
    """

    def __init__(self, checks: Sequence[Mapping[str, Any]]):
        super().__init__()
        self._checks: List[CheckRubric] = []
        for index, check in enumerate(checks):
            rubric = CheckRubric(check)
            setattr(self, f"check_{index}", rubric)
            self._checks.append(rubric)

    def forward(self, action: CallToolAction, observation: Any) -> float:
        scores = [rubric(action, observation) for rubric in self._checks]
        if any(
            rubric.critical and score == 0.0
            for rubric, score in zip(self._checks, scores)
        ):
            return 0.0
        return sum(scores) / len(scores)

    def results(self) -> List[Dict[str, Any]]:
        """
        Outcome of each check from the last evaluation.

        Returns:
            `list[dict]` with keys `field`, `passed`, `critical` and `detail`.
        """
        return [
            {
                "field": rubric.check["field"],
                "passed": rubric.last_score == 1.0,
                "critical": rubric.critical,
                "detail": rubric.detail,
            }
            for rubric in self._checks
        ]
