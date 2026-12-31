# envs/gstr3b_env/client.py
"""
Client for the GSTR-3B environment.

Example:
    >>> from envs.gstr3b_env import GSTR3BEnv
    >>>
    >>> async with GSTR3BEnv(base_url="http://localhost:8000") as env:
    ...     await env.reset(seed=7, difficulty="hard")
    ...     ids = await env.call_tool("list_invoices", kind="sale")
    ...     inv = await env.call_tool("get_invoice", invoice_id=ids["invoice_ids"][0])
"""

from openenv.core.mcp_client import MCPToolClient


class GSTR3BEnv(MCPToolClient):
    """MCPToolClient provides list_tools, call_tool, reset and step."""

    pass
