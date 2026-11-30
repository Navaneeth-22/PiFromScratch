"""The memory tool (lesson 6): how the agent edits its own long-term memory."""

from __future__ import annotations

from hermes_lite.memory import MemoryWriteError
from hermes_lite.tools.registry import ToolContext, registry


@registry.tool(
    "memory",
    "memory",
    "Save durable knowledge across sessions. target='memory' is your own notes (environment facts, "
    "project conventions, lessons learned, tool quirks). target='user' is the user's profile "
    "(name, preferences, communication style). Actions: add (new entry), patch (replace the span "
    "old_text inside an entry with content), remove (delete the entry containing old_text). "
    "Saved entries appear in your system prompt from the next session on. Keep entries short and "
    "information-dense; don't save trivia, secrets, or things easy to rediscover.",
    {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["add", "patch", "remove"]},
            "target": {"type": "string", "enum": ["memory", "user"]},
            "content": {"type": "string", "description": "New entry text (add) or replacement text (patch)"},
            "old_text": {"type": "string", "description": "Unique substring identifying the entry (patch/remove)"},
        },
        "required": ["action", "target"],
    },
)
def memory(action: str, target: str, ctx: ToolContext, content: str = "", old_text: str = "") -> dict:
    store = ctx.memory
    if store is None:
        return {"success": False, "error": "Memory is disabled."}
    try:
        if action == "add":
            msg = store.add(target, content)
        elif action == "patch":
            if not old_text:
                raise MemoryWriteError("patch needs old_text (the span to replace) and content")
            msg = store.patch(target, old_text, content)
        elif action == "remove":
            if not old_text:
                raise MemoryWriteError("remove needs old_text (a unique substring of the entry)")
            msg = store.remove(target, old_text)
        else:
            raise MemoryWriteError(f"Unknown action {action!r}; use add, patch or remove")
    except MemoryWriteError as exc:
        used, limit = store.usage(target) if target in ("memory", "user") else (0, 0)
        return {"success": False, "error": str(exc), "usage": f"{used:,}/{limit:,}"}
    # Tool results always show the LIVE state, even though the system prompt is frozen.
    return {"success": True, "message": msg, "current_entries": store.entries(target)}
