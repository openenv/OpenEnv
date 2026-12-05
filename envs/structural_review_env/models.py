# SPDX-License-Identifier: BSD-3-Clause

"""State type for the structural review environment.

The agent works through MCP tools. Use ``CallToolAction`` and
``ListToolsAction`` from ``openenv.core.env_server.mcp_types`` to call them.
"""

from openenv.core.env_server import State

# Tool names, defined statically so clients can import them without the server.
AVAILABLE_TOOLS = ["calculate", "submit_review"]


class StructuralReviewState(State):
    """
    Episode state, kept on the server, in addition to `episode_id` and
    `step_count`.

    Attributes:
        task_id (`str`):
            Identifier of the current review task.
        family (`str`):
            `expert` for a bundled task, or the generator family name.
        title (`str`):
            Short title of the task.
        submitted (`bool`):
            Whether the agent has submitted its review.
    """

    task_id: str = ""
    family: str = ""
    title: str = ""
    submitted: bool = False
