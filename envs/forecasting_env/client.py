"""Remote MCP client. This module never imports the server."""

from openenv.core.mcp_client import MCPToolClient


class ForecastingEnv(MCPToolClient):
    """OpenEnv client for the probabilistic forecasting tools.

    Infrastructure may call reset/step; an agent should receive only
    get_task, analyze_history and submit_forecast via MCP.
    """
