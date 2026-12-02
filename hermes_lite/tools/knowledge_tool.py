"""knowledge_search (lessons 17-18): RAG as a tool.

Instead of stuffing retrieved text into every prompt ("naive RAG"), the agent
decides when to search, what to search for, and can search again with a
better query if the first results are poor ("agentic RAG"). Results carry
citations (file:lines) so answers can be checked.
"""

from __future__ import annotations

from hermes_lite.tools.registry import ToolContext, registry

MAX_CHARS_PER_HIT = 1500


@registry.tool(
    "knowledge_search",
    "knowledge",
    "Search the indexed knowledge base (documents and code the user indexed with `hermes-lite index`). "
    "Hybrid keyword + semantic search; returns passages with citations like docs/setup.md:10-24. "
    "Use specific terms; if results look off, search again with different wording. Cite the "
    "citations you relied on in your answer.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for"},
            "k": {"type": "integer", "description": "Number of passages (default 5, max 10)"},
            "mode": {"type": "string", "enum": ["hybrid", "bm25", "vector"], "description": "Retrieval mode (default hybrid)"},
        },
        "required": ["query"],
    },
)
def knowledge_search(query: str, ctx: ToolContext, k: int = 5, mode: str = "hybrid") -> dict:
    kb = ctx.knowledge
    if kb is None or kb.count() == 0:
        return {"error": "The knowledge base is empty. The user can index files with: hermes-lite index <path>"}
    hits = kb.search(query, k=max(1, min(int(k), 10)), mode=mode)
    return {
        "query": query,
        "results": [
            {
                "citation": h.chunk.citation,
                "section": h.chunk.heading,
                "text": h.chunk.text[:MAX_CHARS_PER_HIT],
                "signals": h.signals,
            }
            for h in hits
        ],
    }
