"""Importing this package registers every built-in tool (Hermes's model_tools.py does the same).

To add a tool: write a module that calls ``registry.tool(...)`` and import it here.
"""

from hermes_lite.tools import (  # noqa: F401
    delegate_tool,
    files,
    knowledge_tool,
    memory_tool,
    repo_map_tool,
    session_search_tool,
    skills_tool,
    sql_tool,
    terminal,
)
from hermes_lite.tools.registry import ToolContext, registry

__all__ = ["ToolContext", "registry"]
