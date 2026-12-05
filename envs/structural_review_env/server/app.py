# SPDX-License-Identifier: BSD-3-Clause

"""FastAPI server for the structural review environment.

Environment variables:
    STRUCTURAL_REVIEW_DATA_FILE: JSONL file of expert tasks (default: bundled set)
    STRUCTURAL_REVIEW_MAX_STEPS: tool calls allowed per episode (default: 20)
    STRUCTURAL_REVIEW_SOURCE: expert, generated or mixed (default: mixed)
"""

import json
import os
from typing import Any, Dict

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Observation
from pydantic import field_validator

try:
    from ..models import StructuralReviewState
    from .structural_review_environment import StructuralReviewEnvironment
except ImportError as exc:
    if "relative import" not in str(exc) and "no known parent package" not in str(exc):
        raise
    from models import StructuralReviewState
    from server.structural_review_environment import StructuralReviewEnvironment

DATA_FILE = os.environ.get("STRUCTURAL_REVIEW_DATA_FILE") or None
MAX_STEPS = int(os.environ.get("STRUCTURAL_REVIEW_MAX_STEPS", "20"))
SOURCE = os.environ.get("STRUCTURAL_REVIEW_SOURCE", "mixed")


def _env_factory() -> StructuralReviewEnvironment:
    """Create one environment per session."""
    return StructuralReviewEnvironment(
        data_file=DATA_FILE, max_steps=MAX_STEPS, source=SOURCE
    )


class StructuralReviewCallToolAction(CallToolAction):
    """CallToolAction that accepts arguments as a JSON string (the web UI sends strings)."""

    @field_validator("arguments", mode="before")
    @classmethod
    def parse_arguments(cls, value: Any) -> Dict[str, Any]:
        if isinstance(value, str):
            return json.loads(value)
        return value


app = create_app(
    _env_factory,
    StructuralReviewCallToolAction,
    CallToolObservation,
    env_name="structural_review_env",
    state_cls=StructuralReviewState,
    reset_observation_cls=Observation,
)


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
