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

from openai import OpenAI

from hermes_lite.llm import complete, estimate_tokens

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
    def __init__(self, client: OpenAI, model: str, context_limit: int, threshold: float = 0.8, keep_recent: int = 10):
        self.client = client
        self.model = model
        self.context_limit = context_limit
        self.threshold = threshold
        self.keep_recent = keep_recent
        self.compressions = 0

    def should_compress(self, messages: list[dict], last_prompt_tokens: int | None = None) -> bool:
        used = max(last_prompt_tokens or 0, estimate_tokens(messages))
        return used > self.context_limit * self.threshold

    def split_point(self, messages: list[dict]) -> int | None:
        """Index where the verbatim tail starts: a user message, at least keep_recent from the end."""
        start = len(messages) - self.keep_recent
        for i in range(start, 1, -1):
            if messages[i]["role"] == "user":
                return i if i > 2 else None
        return None

    def compress(self, messages: list[dict]) -> list[dict]:
        cut = self.split_point(messages)
        if cut is None:
            return messages  # nothing safe to compress yet
        system, middle, tail = messages[0], messages[1:cut], messages[cut:]
        first_request = next((m["content"] for m in middle if m["role"] == "user" and m.get("content")), "")

        summary = complete(
            self.client,
            self.model,
            [
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": SUMMARY_INSTRUCTIONS + render_transcript(middle)},
            ],
            stream=False,
        ).content.strip()

        self.compressions += 1
        note = (
            f"[CONTEXT SUMMARY - {len(middle)} earlier messages were compressed to save space]\n"
            f"Original request: {json.dumps(first_request)[:2000]}\n\n{summary}"
        )
        return [
            system,
            {"role": "user", "content": note},
            {"role": "assistant", "content": "Understood. I have the summary and will continue from there."},
            *tail,
        ]
