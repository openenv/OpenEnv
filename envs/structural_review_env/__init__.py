# SPDX-License-Identifier: BSD-3-Clause

"""Structural review environment for OpenEnv.

An agent checks structural engineering calculations, as an engineer does
before signing them, and is scored against an answer key.

Example:
    >>> from structural_review_env import StructuralReviewEnv
    >>>
    >>> async with StructuralReviewEnv(base_url="http://localhost:8000") as env:
    ...     await env.reset(source="expert", task_id="str-ld-llr-column")
    ...     await env.call_tool("submit_review", answer={"reduction_factor": 0.4})
"""

from openenv.core.env_server.mcp_types import CallToolAction, ListToolsAction

from .client import StructuralReviewEnv
from .models import AVAILABLE_TOOLS, StructuralReviewState

__all__ = [
    "AVAILABLE_TOOLS",
    "CallToolAction",
    "ListToolsAction",
    "StructuralReviewEnv",
    "StructuralReviewState",
]
