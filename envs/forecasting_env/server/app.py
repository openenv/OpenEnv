"""Standalone OpenEnv HTTP/WebSocket and MCP server."""

import os

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Observation

from .forecasting_environment import ForecastingEnvironment


app = create_app(
    ForecastingEnvironment,
    CallToolAction,
    CallToolObservation,
    reset_observation_cls=Observation,
    env_name="forecasting_env",
    max_concurrent_envs=int(os.getenv("MAX_CONCURRENT_ENVS", "8")),
)


def main():
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
