"""Lightweight standalone client, CLI (`ccs`), and local stdio MCP server (`ccs-mcp`) for Colab GPU Studio."""

from __future__ import annotations

from .canvas import api_graph_to_canvas
from .client import StudioClient, StudioClientError
from .mcp_server import create_mcp_server, run_stdio_server
from .payload_guard import enforce_response_budget

__version__ = "0.5.1"
__all__ = [
    "StudioClient",
    "StudioClientError",
    "__version__",
    "api_graph_to_canvas",
    "create_mcp_server",
    "enforce_response_budget",
    "run_stdio_server",
]
