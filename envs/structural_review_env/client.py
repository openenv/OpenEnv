# SPDX-License-Identifier: BSD-3-Clause

"""Client for the structural review environment.

Example:
    >>> from structural_review_env import StructuralReviewEnv
    >>>
    >>> async with StructuralReviewEnv(base_url="http://localhost:8000") as env:
    ...     result = await env.reset(source="generated", seed=1)
    ...     print(result.observation.metadata["task"])
    ...     await env.call_tool("calculate", expression="0.33 * sqrt(30)")
    ...     await env.call_tool("submit_review", answer={"adequate": False})
"""

from openenv.core.mcp_client import MCPToolClient


class StructuralReviewEnv(MCPToolClient):
    """Client for the structural review environment.

    Inherits from MCPToolClient: list_tools(), call_tool(name, **kwargs),
    reset(**kwargs) and step(action).
    """

    pass
