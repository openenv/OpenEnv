# envs/gstr3b_env/server/app.py
"""
FastAPI server for the GSTR-3B environment.

Environment Variables:
    GSTR3B_DIFFICULTY: Default difficulty for resets that don't name one (default: medium)
    GSTR3B_MAX_STEPS: Tool calls allowed per episode (default: 100)
"""

import json
import os
from typing import Any, Dict

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Observation
from pydantic import field_validator

from ..models import GSTR3BState
from .gstr3b_environment import GSTR3BEnvironment

DIFFICULTY = os.environ.get("GSTR3B_DIFFICULTY", "medium")
MAX_STEPS = int(os.environ.get("GSTR3B_MAX_STEPS", "100"))


def _env_factory():
    """A fresh environment per session."""
    return GSTR3BEnvironment(difficulty=DIFFICULTY, max_steps=MAX_STEPS)


class GSTR3BCallToolAction(CallToolAction):
    """CallToolAction that accepts JSON strings for arguments (web UI sends strings)."""

    @field_validator("arguments", mode="before")
    @classmethod
    def parse_arguments(cls, v: Any) -> Dict[str, Any]:
        if isinstance(v, str):
            return json.loads(v)
        return v


app = create_app(
    _env_factory,
    GSTR3BCallToolAction,
    CallToolObservation,
    reset_observation_cls=Observation,
    state_cls=GSTR3BState,
    env_name="gstr3b_env",
)


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
