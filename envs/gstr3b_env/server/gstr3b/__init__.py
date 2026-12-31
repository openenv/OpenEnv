"""GSTR-3B task generator, solver and grader.

Vendored from https://github.com/akshit9162/gst-env-core by its
author (formatted with ruff). The solver computes the correct return from the invoices, so the
grader scores the filed fields, not the steps taken to reach them.
"""

from .generator import generate_task, Invoice, Task
from .grader import grade
from .rules import (
    BLOCKED_CATEGORIES,
    ELIGIBLE_CATEGORIES,
    HOME_STATE,
    RCM_CATEGORIES,
    STATES,
)
from .solver import solve

__all__ = [
    "BLOCKED_CATEGORIES",
    "ELIGIBLE_CATEGORIES",
    "HOME_STATE",
    "Invoice",
    "RCM_CATEGORIES",
    "STATES",
    "Task",
    "generate_task",
    "grade",
    "solve",
]
