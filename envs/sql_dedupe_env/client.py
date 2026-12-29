# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""SQL Dedupe Environment Client."""

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import SqlDedupeAction, SqlDedupeObservation


class SqlDedupeEnv(EnvClient[SqlDedupeAction, SqlDedupeObservation, State]):
    """
    Client for the Sql Dedupe Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with SqlDedupeEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset(seed=7)
        ...     print(result.observation.task)
        ...     result = client.step(SqlDedupeAction(sql="SELECT COUNT(*) FROM users"))
        ...     print(result.observation.rows)
        ...     result = client.step(SqlDedupeAction(command="submit"))
        ...     print(result.reward)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = SqlDedupeEnv.from_docker_image("sql_dedupe_env-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(SqlDedupeAction(sql="SELECT 1"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: SqlDedupeAction) -> dict:
        """
        Convert SqlDedupeAction to JSON payload for step message.

        Args:
            action: SqlDedupeAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {"command": action.command, "sql": action.sql}

    def _parse_result(self, payload: dict) -> StepResult[SqlDedupeObservation]:
        """
        Parse server response into StepResult[SqlDedupeObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with SqlDedupeObservation
        """
        obs_data = payload.get("observation", {})
        observation = SqlDedupeObservation(
            task=obs_data.get("task", ""),
            output=obs_data.get("output", ""),
            columns=obs_data.get("columns", []),
            rows=obs_data.get("rows", []),
            error=obs_data.get("error", ""),
            steps_left=obs_data.get("steps_left", 0),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
