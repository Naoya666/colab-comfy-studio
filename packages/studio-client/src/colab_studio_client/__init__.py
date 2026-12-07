"""Lightweight standalone client, CLI (`ccs`), and local stdio MCP server (`ccs-mcp`) for Colab GPU Studio."""

from __future__ import annotations

from .client import StudioClient, StudioClientError
from .mcp_server import create_mcp_server, run_stdio_server

__version__ = "0.4.3"
__all__ = [
    "StudioClient",
    "StudioClientError",
    "__version__",
    "create_mcp_server",
    "run_stdio_server",
]
