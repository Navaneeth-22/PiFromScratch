"""Context engineering: deciding what goes into the window, in what order, at what size (lesson 62).

Prompt engineering asks "how do I phrase this?". Context engineering asks "of everything the agent
could see right now (system prompt, tool schemas, memory, retrieved documents, history, tool
output), which tokens earn their place?". Long-context models made this MORE important, not less:
cost and latency grow with every token, the prompt cache only helps a stable prefix, and accuracy
drops as relevant facts get buried ("context rot").

Four techniques, each a small function you can test:

1. **Budgeted assembly** (`assemble`). Give each section a priority and a size policy, and fill a
   token budget in priority order: required sections first, then the most valuable optional ones,
   shrinking (not dropping) what can be shrunk. Order the OUTPUT for the cache: stable sections
   first, volatile ones last.
2. **Offloading** (`Offloader`). Don't put a 40 KB tool result in the conversation. Store it,
   put a handle + a preview in the context, and give the agent a tool to read slices back. The
   context holds pointers; the full data lives outside ("the file system as memory").
3. **Tool selection** (`select_tools`). 120 MCP tools are ~25k tokens of schemas on every
   request, and models pick worse from long lists. Retrieve the few tools relevant to this
   request (BM25 over names and descriptions; embeddings in production), always keeping a core set.
4. **Cache-prefix lint** (`cache_divergence`). Find where two consecutive requests stop sharing a
   prefix. Anything that changes early (a timestamp in the system prompt, re-ordered tools, a
   memory write mid-session) turns every later token into a cache miss.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field

from hermes_lite.internals.bm25 import BM25


def tokens(text: str) -> int:
    """The same ~4 chars/token estimate as llm.estimate_tokens; swap in a real tokenizer to be exact."""
    return len(text) // 4 + 1


# ---- 1. budgeted assembly -------------------------------------------------------------------


@dataclass
class Section:
    name: str
    text: str
    priority: int  # lower = more important; 0 = required
    stable: bool = False  # unchanged between requests in a session (goes first, for the cache)
    min_tokens: int = 0  # can shrink down to this; 0 = all-or-nothing
    shrink: Callable[[str, int], str] | None = None  # (text, token budget) -> shorter text


def keep_head_tail(text: str, budget: int) -> str:
    """Default shrink: keep the beginning and the end (where summaries and errors usually are)."""
    chars = max(0, budget * 4 - 40)
    if len(text) <= chars:
        return text
    half = chars // 2
    return f"{text[:half]}\n…[{len(text) - chars} chars omitted]…\n{text[-half:]}"


@dataclass
class Assembly:
    text: str
    used: int
    included: list[str] = field(default_factory=list)
    shrunk: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)


def assemble(sections: list[Section], budget: int) -> Assembly:
    """Fill `budget` tokens by priority; emit stable sections first so the prefix caches.

    Pass 1, in priority order: include a section whole if it fits; if it doesn't but can shrink,
    RESERVE its minimum (so a less important section can't take the space it needs); else drop it.
    Pass 2: give whatever is left to the reserved sections, most important first."""
    chosen: dict[str, str] = {}
    out = Assembly("", 0)
    remaining = budget
    reserved: list[Section] = []
    for s in sorted(sections, key=lambda s: s.priority):
        need = tokens(s.text)
        if need <= remaining:
            chosen[s.name] = s.text
            remaining -= need
            out.included.append(s.name)
        elif s.priority == 0:
            raise ValueError(f"required section {s.name!r} ({need} tokens) doesn't fit in the budget")
        elif s.min_tokens and remaining >= s.min_tokens:
            reserved.append(s)
            remaining -= s.min_tokens
        else:
            out.dropped.append(s.name)
    for s in reserved:
        allowance = s.min_tokens + remaining
        short = (s.shrink or keep_head_tail)(s.text, allowance)
        chosen[s.name] = short
        remaining = allowance - tokens(short)
        out.shrunk.append(s.name)
    ordered = [s for s in sections if s.name in chosen]
    ordered.sort(key=lambda s: (not s.stable, s.priority))  # stable first, then by importance
    out.text = "\n\n".join(f"<{s.name}>\n{chosen[s.name]}\n</{s.name}>" for s in ordered)
    out.used = budget - remaining
    return out


# ---- 2. offloading big tool results ---------------------------------------------------------


class Offloader:
    """Keep large tool outputs out of the context; hand the model a handle and a preview."""

    def __init__(self, threshold_tokens: int = 1500, preview_chars: int = 600) -> None:
        self.threshold, self.preview = threshold_tokens, preview_chars
        self.store: dict[str, str] = {}

    def offload(self, tool: str, output: str) -> str:
        if tokens(output) <= self.threshold:
            return output
        handle = f"{tool}-{hashlib.sha256(output.encode()).hexdigest()[:8]}"
        self.store[handle] = output
        lines = output.count("\n") + 1
        return (
            f"[Output stored as {handle!r}: {len(output):,} chars, {lines:,} lines. Preview below. "
            f"Call read_output(handle, start_line, end_line) or grep_output(handle, pattern) for more.]\n"
            f"{output[: self.preview]}\n…\n{output[-self.preview // 2 :]}"
        )

    def read(self, handle: str, start_line: int = 1, end_line: int = 200) -> str:
        if handle not in self.store:
            return f"Unknown handle {handle!r}. Known: {', '.join(self.store) or '(none)'}"
        lines = self.store[handle].splitlines()
        return "\n".join(f"{i}: {line}" for i, line in enumerate(lines[start_line - 1 : end_line], start_line))

    def grep(self, handle: str, pattern: str, limit: int = 50) -> str:
        import re

        if handle not in self.store:
            return f"Unknown handle {handle!r}."
        rx = re.compile(pattern)
        hits = [f"{i}: {line}" for i, line in enumerate(self.store[handle].splitlines(), 1) if rx.search(line)]
        return "\n".join(hits[:limit]) + (f"\n…{len(hits) - limit} more" if len(hits) > limit else "") or "(no matches)"


# ---- 3. tool selection ----------------------------------------------------------------------


def select_tools(query: str, schemas: list[dict], k: int = 8, always: tuple[str, ...] = ()) -> list[dict]:
    """Pick the tools worth showing for this request: the `always` core set plus the top-k by
    relevance of name + description to the query. Order is kept stable (registry order), so the
    same selection produces the same prefix and caches."""
    docs = [f"{s['function']['name'].replace('_', ' ')} {s['function'].get('description', '')}" for s in schemas]
    ranked = {i for i, _ in BM25(docs).search(query, k)} if docs else set()
    keep = [i for i, s in enumerate(schemas) if i in ranked or s["function"]["name"] in always]
    return [schemas[i] for i in keep]


def schema_tokens(schemas: list[dict]) -> int:
    return tokens(json.dumps(schemas))


# ---- 4. cache-prefix lint -------------------------------------------------------------------


def _flatten(messages: list[dict], tools: list[dict] | None = None) -> str:
    # Providers put tool schemas before (or with) the system prompt; either way they're prefix.
    return json.dumps(tools or [], sort_keys=True) + "".join(
        f"\x1e{m['role']}\x1f{m.get('content') or ''}{json.dumps(m.get('tool_calls') or [], sort_keys=True)}" for m in messages
    )


@dataclass
class Divergence:
    shared_tokens: int
    total_tokens: int
    first_changed_message: int | None  # index in the NEW request, None = only appended
    note: str

    @property
    def reusable(self) -> float:
        return self.shared_tokens / self.total_tokens if self.total_tokens else 1.0


def cache_divergence(prev: list[dict], new: list[dict], prev_tools: list[dict] | None = None,
                     new_tools: list[dict] | None = None) -> Divergence:
    """How much of `new` could be served from a cache filled by `prev`. In a healthy agent loop
    each request only APPENDS, so this is ~all of prev; a low number means something early moved."""
    a, b = _flatten(prev, prev_tools), _flatten(new, new_tools)
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    first = None
    if json.dumps(prev_tools or [], sort_keys=True) != json.dumps(new_tools or [], sort_keys=True):
        first, note = -1, "tool schemas changed: the whole prompt is a cache miss"
    else:
        for i, (m1, m2) in enumerate(zip(prev, new, strict=False)):
            if m1 != m2:
                first = i
                break
        if first is None:
            note = "append-only: everything already sent can be reused"
        else:
            role = new[first]["role"]
            note = f"message {first} ({role}) changed; every token after it is re-processed"
    return Divergence(tokens(b[:n]), tokens(b), first, note)
