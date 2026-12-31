# envs/gstr3b_env/models.py
"""
State types for the GSTR-3B environment.

The agent files India's monthly GST return for a generated business. It reads
the month's invoices through MCP tools and submits the return once. Use
``CallToolAction`` and ``ListToolsAction`` from
``openenv.core.env_server.mcp_types`` to interact with the environment.
"""

from openenv.core.env_server import State

# Tool names, listed statically to avoid circular imports.
AVAILABLE_TOOLS = [
    "list_invoices",
    "get_invoice",
    "get_credit_ledger",
    "describe_category",
    "submit_return",
]

DIFFICULTIES = ("easy", "medium", "hard")


class GSTR3BState(State):
    """
    Internal state for one filing.

    Attributes:
        task_id: Identifies the generated month, for example ``gstr3b-hard-00042``
        difficulty: ``easy``, ``medium`` or ``hard``
        seed: The seed the month was generated from
        # Inherited from State: episode_id, step_count
    """

    task_id: str = ""
    difficulty: str = ""
    seed: int = 0
