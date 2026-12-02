"""The tool registry (lesson 4).

Hermes keeps every tool in one central registry. Each tool file registers its
tools when it is imported, so adding a tool means writing one file; the agent
loop never changes. Tools are grouped into *toolsets* ("terminal", "file",
"memory", ...) so different agents can get different tools: the background
reviewer in lesson 9 only gets memory and skills, for example.

A tool handler takes the model's arguments as keyword arguments plus a
``ctx`` (ToolContext) holding shared state, and returns a string or a
JSON-serialisable value. Whatever it returns is what the model reads next.
"""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from hermes_lite.config import Config
    from hermes_lite.memory import MemoryStore
    from hermes_lite.rag.knowledge import KnowledgeBase
    from hermes_lite.sessions import SessionDB
    from hermes_lite.skills import SkillStore


@dataclass
class ToolContext:
    """Shared state handed to every tool call."""

    cwd: Path = field(default_factory=Path.cwd)
    config: Config | None = None
    memory: MemoryStore | None = None
    skills: SkillStore | None = None
    sessions: SessionDB | None = None
    session_id: str | None = None
    knowledge: KnowledgeBase | None = None
    # Asked before running a dangerous terminal command. Return True to allow.
    approve: Callable[[str, str], bool] = lambda command, reason: False
    # Lets tools such as delegate_task build new agents. Set by AIAgent.
    agent_factory: Callable[..., Any] | None = None


Handler = Callable[..., Any]


@dataclass
class ToolEntry:
    name: str
    toolset: str
    description: str
    parameters: dict  # JSON Schema for the arguments
    handler: Handler

    def definition(self) -> dict:
        """The tool as the model sees it, in OpenAI "function" format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolEntry] = {}

    def register(self, name: str, toolset: str, description: str, parameters: dict, handler: Handler) -> None:
        if name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered")
        self._tools[name] = ToolEntry(name, toolset, description, parameters, handler)

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def tool(self, name: str, toolset: str, description: str, parameters: dict) -> Callable[[Handler], Handler]:
        """Decorator form: @registry.tool("read_file", "file", "...", {...})."""

        def wrap(fn: Handler) -> Handler:
            self.register(name, toolset, description, parameters, fn)
            return fn

        return wrap

    def names(self, toolsets: list[str] | None = None) -> list[str]:
        return [t.name for t in self._tools.values() if toolsets is None or t.toolset in toolsets]

    def toolsets(self) -> list[str]:
        return sorted({t.toolset for t in self._tools.values()})

    def definitions(self, toolsets: list[str] | None = None) -> list[dict]:
        """Schemas for the enabled toolsets, in a stable order (stable order keeps prompt caches warm)."""
        return [self._tools[n].definition() for n in sorted(self.names(toolsets))]

    def dispatch(self, name: str, arguments: str | dict, ctx: ToolContext, allowed: list[str] | None = None) -> str:
        """Run one tool call and ALWAYS return a string for the model.

        Every failure (unknown tool, bad JSON, a crash inside the tool) becomes
        an error message instead of an exception. The model reads the error
        and fixes its next call; the loop keeps going.
        """
        entry = self._tools.get(name)
        if entry is None or (allowed is not None and name not in allowed):
            available = ", ".join(sorted(allowed if allowed is not None else self._tools))
            return _error(f"Unknown tool {name!r}. Available tools: {available}")

        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return _error(f"Arguments were not valid JSON ({exc}). Send a JSON object.")
        else:
            args = arguments
        if not isinstance(args, dict):
            return _error("Arguments must be a JSON object.")
        # Smaller models often send {"offset": null} for optional arguments; treat null as "not given".
        args = {k: v for k, v in args.items() if v is not None}

        properties = entry.parameters.get("properties", {})
        missing = [k for k in entry.parameters.get("required", []) if k not in args]
        if missing:
            return _error(f"Missing required argument(s): {', '.join(missing)}")
        unknown = [k for k in args if k not in properties]
        if unknown:
            return _error(f"Unknown argument(s): {', '.join(unknown)}. Valid arguments: {', '.join(properties)}")

        try:
            result = entry.handler(**args, ctx=ctx)
        except Exception as exc:  # noqa: BLE001 - tools must never crash the loop
            tb = traceback.format_exc(limit=2)
            return _error(f"{type(exc).__name__}: {exc}\n{tb}")

        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, indent=2, default=str)


def _error(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


# The one global registry. Tool modules import this and register into it.
registry = ToolRegistry()
