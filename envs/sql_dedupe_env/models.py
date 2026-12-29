# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Data models for the SQL Dedupe environment.

The agent cleans up duplicate customer accounts in a messy SQLite shop database by
running SQL, then submits. The episode ends on submit or when the step budget runs out.
"""

from typing import Any, Literal

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class SqlDedupeAction(Action):
    """Run SQL against the episode's database, or submit it for grading."""

    command: Literal["sql", "submit"] = Field(
        default="sql",
        description="'sql' runs `sql`; 'submit' ends the episode and grades it",
    )
    sql: str = Field(default="", description="SQL to run (one or more statements)")


class SqlDedupeObservation(Observation):
    """What the agent sees after reset or a step."""

    task: str = Field(default="", description="The task, shown on reset")
    output: str = Field(default="", description="Result rows (first 50) or a message")
    columns: list[str] = Field(
        default_factory=list, description="Column names of the result"
    )
    rows: list[list[Any]] = Field(
        default_factory=list, description="Result rows (first 50)"
    )
    error: str = Field(default="", description="SQLite error, if the SQL failed")
    steps_left: int = Field(default=0, description="Steps left before the episode ends")
