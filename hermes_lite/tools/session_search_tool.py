"""session_search (lesson 8): let the agent search its own past conversations."""

from __future__ import annotations

from hermes_lite.tools.registry import ToolContext, registry


@registry.tool(
    "session_search",
    "session_search",
    "Search your past conversations with the user (full-text). Use it when the user refers to "
    "something from before ('like last time', 'that bug we fixed') or when earlier context would "
    "help. Pass session_id + message_id from a result to read the surrounding exchange.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keywords to search for"},
            "limit": {"type": "integer", "description": "Max results (default 8)"},
            "session_id": {"type": "string", "description": "With message_id: read around a hit instead of searching"},
            "message_id": {"type": "integer", "description": "With session_id: the hit to read around"},
        },
        "required": [],
    },
)
def session_search(
    ctx: ToolContext,
    query: str = "",
    limit: int = 8,
    session_id: str | None = None,
    message_id: int | None = None,
) -> dict:
    if ctx.sessions is None:
        return {"error": "Session storage is disabled."}
    if session_id and message_id is not None:
        return {"session_id": session_id, "messages": ctx.sessions.context_around(session_id, int(message_id))}
    if not query.strip():
        return {"error": "Give a query, or session_id + message_id to read around a result."}
    # Skip the current session: everything in it is already in context.
    results = ctx.sessions.search(query, limit=int(limit), exclude_session=ctx.session_id)
    return {"query": query, "results": results} if results else {"query": query, "results": [], "note": "No matches."}
