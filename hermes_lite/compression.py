"""Context compression (lesson 10).

Every turn re-sends the whole conversation, so long sessions eventually hit
the model's context window (and get slow and costly well before that). When
the estimated size passes a threshold, we replace the middle of the
conversation with an LLM-written summary:

    [system] [first request + summary of the middle] [ack] [recent turns, verbatim]

Two rules matter:
  * Keep the most recent turns word for word: that's what the model is
    working on right now.
  * Never split a tool call from its result. Providers reject a "tool"
    message whose assistant tool_call isn't there, so the kept tail always
    starts at a user message.

The session database keeps the full, uncompressed history. Only the copy we
send to the model shrinks.
"""

from __future__ import annotations

import json

from hermes_lite.llm import estimate_tokens

SUMMARY_SYSTEM = "You compress conversations into working notes for an AI agent that will continue the work."
SUMMARY_INSTRUCTIONS = """Summarize the conversation transcript below so the agent can continue \
seamlessly without it. Include:
- The user's goal(s) and any constraints or preferences they stated
- Key decisions made and why
- Files created, read or modified (with paths) and commands that mattered
- Important results, errors and how they were resolved
- The current state: what is done, what is in progress, what remains
Be specific (names, paths, numbers). Write compact bullet points, no preamble.

TRANSCRIPT:
"""


def render_transcript(messages: list[dict], max_tool_chars: int = 1500) -> str:
    lines = []
    for m in messages:
        role = m["role"]
        content = str(m.get("content") or "")
        if role == "tool":
            if len(content) > max_tool_chars:
                content = content[:max_tool_chars] + " …[truncated]"
            lines.append(f"[tool result] {content}")
        else:
            if content:
                lines.append(f"[{role}] {content}")
            for tc in m.get("tool_calls") or []:
                lines.append(f"[{role} called {tc['function']['name']}] {tc['function']['arguments'][:500]}")
    return "\n".join(lines)


class ContextCompressor:
    def __init__(self, llm, context_limit: int, threshold: float = 0.8, keep_recent: int = 10):
        self.llm = llm  # anything with .complete(messages) -> Completion (ResilientLLM)
        self.context_limit = context_limit
        self.threshold = threshold
        self.keep_recent = keep_recent
        self.compressions = 0

    def should_compress(self, messages: list[dict], last_prompt_tokens: int | None = None) -> bool:
        used = max(last_prompt_tokens or 0, estimate_tokens(messages))
        return used > self.context_limit * self.threshold

    def split_point(self, messages: list[dict]) -> int | None:
        """Index where the verbatim tail starts, at least keep_recent messages from the end.

        Prefer a user message (a clean turn boundary). An autonomous task is ONE user message
        followed by dozens of tool rounds, so there may be no later user message at all: then
        cut at an assistant message instead. Never cut at a tool message, which would separate
        a result from the call it answers.
        """
        start = len(messages) - self.keep_recent
        lowest = {"user": 3, "assistant": 2}  # a user cut at 2 would leave nothing to summarise
        for role in ("user", "assistant"):
            for i in range(start, lowest[role] - 1, -1):
                if messages[i]["role"] == role:
                    return i
        return None

    def compress(self, messages: list[dict]) -> list[dict]:
        cut = self.split_point(messages)
        if cut is None:
            return self.shrink_tool_results(messages)  # nothing safe to summarise yet
        system, middle, tail = messages[0], messages[1:cut], messages[cut:]
        first_request = next((m["content"] for m in middle if m["role"] == "user" and m.get("content")), "")

        summary = self.llm.complete(
            [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": SUMMARY_INSTRUCTIONS + render_transcript(middle)},
            ],
        ).content.strip()

        self.compressions += 1
        note = (
            f"[CONTEXT SUMMARY - {len(middle)} earlier messages were compressed to save space]\n"
            f"Original request: {json.dumps(first_request)[:2000]}\n\n{summary}"
        )
        if tail[0]["role"] == "user":
            compressed = [
                system,
                {"role": "user", "content": note},
                {"role": "assistant", "content": "Understood. I have the summary and will continue from there."},
                *tail,
            ]
        else:
            # Mid-task cut: the tail starts with the assistant's next step. Keep roles alternating.
            compressed = [system, {"role": "user", "content": note + "\n\nContinue the task from where you left off."}, *tail]
        return self.shrink_tool_results(compressed)

    def shrink_tool_results(self, messages: list[dict], keep_last: int = 2, max_chars: int = 2000) -> list[dict]:
        """Tool-result clearing: if the conversation is STILL over budget (the verbatim tail holds
        huge tool outputs), truncate older tool results. The newest ``keep_last`` results stay whole
        because the model is acting on them. The session database keeps the full text."""
        if not self.should_compress(messages):
            return messages
        tool_idx = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        out = list(messages)
        for i in tool_idx[: max(0, len(tool_idx) - keep_last)]:
            content = str(out[i].get("content") or "")
            if len(content) > max_chars:
                out[i] = {**out[i], "content": content[: max_chars // 2] + f"\n…[{len(content) - max_chars} chars cleared to save context]…\n" + content[-max_chars // 2 :]}
        return out
