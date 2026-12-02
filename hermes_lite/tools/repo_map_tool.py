"""repo_map (lesson 29): let the agent orient itself in a codebase before reading files one by one."""

from __future__ import annotations

from hermes_lite.devtools.repo_map import build_repo_map
from hermes_lite.tools.files import resolve
from hermes_lite.tools.registry import ToolContext, registry

MAX_CHARS = 15_000


@registry.tool(
    "repo_map",
    "file",
    "Summarise a codebase's structure: languages, entry points, contributor docs, the most-imported "
    "core modules, and (with symbols=true) every module's classes and function signatures. Use it first "
    "in an unfamiliar repository, then read the specific files it points to.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Repository root (default: working directory)"},
            "symbols": {"type": "boolean", "description": "Include per-module classes/functions (default false)"},
        },
        "required": [],
    },
)
def repo_map(ctx: ToolContext, path: str = ".", symbols: bool = False) -> str:
    text = build_repo_map(resolve(path, ctx)).render(symbols=bool(symbols))
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "\n…[truncated: map a subdirectory for more detail]"
    return text
