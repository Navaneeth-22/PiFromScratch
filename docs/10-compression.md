# Lesson 10: Context compression

**Code:** [`compression.py`](../hermes_lite/compression.py) · **Test:** `tests/test_agent.py::test_compression_keeps_tool_pairs_and_recent_turns`

Long sessions hit the context window, and get slow and expensive well before that. When the
estimated size passes **80% of `HERMES_CONTEXT_LIMIT`**, the middle of the conversation is
replaced with an LLM-written summary:

```
before:  [system] [u] [a+tools] [tool] [tool] [u] [a] … … … [u] [a+tools] [tool] [a]
after:   [system] [u: original request + SUMMARY] [a: "understood"] [u] [a+tools] [tool] [a]
                   └──────────── compressed middle ────────────┘   └──── recent, verbatim ────┘
```

## The rules

1. **Keep recent turns word for word.** They're what the model is working on right now.
2. **Never split a tool call from its result.** A `tool` message whose assistant `tool_calls`
   was summarised away gets the request rejected. So the verbatim tail always **starts at a user
   message** (`split_point`).
3. **Keep the original request**, verbatim, at the top of the summary.
4. **The summary prompt asks for specifics**: goals, decisions, file paths, commands, errors and
   fixes, current state, what remains. "Be specific (names, paths, numbers)" matters: vague
   summaries make the agent redo work.
5. **Compress the copy, not the record.** The session DB keeps every message; only the context
   sent to the model shrinks.

Token counting uses the provider's reported `prompt_tokens` when available, otherwise a
4-characters-per-token estimate (`llm.estimate_tokens`). Precision doesn't matter much here;
an 80% threshold leaves plenty of room.

Compression breaks the prompt cache once, because the prefix changes. That's another reason to
compress rarely and in big steps rather than trimming a little every turn.

## Exercises

1. Set `HERMES_CONTEXT_LIMIT=4000` and have a long conversation. Watch for the 🗜 notice, then
   ask about something from the start.
2. Before summarising, replace old tool *outputs* with `[output elided]` and only summarise if
   that isn't enough (cheaper, and loses less).
3. Hermes makes the compressor pluggable (`ContextEngine`). Define a small interface and add a
   "drop oldest turns" engine to compare against.

Next: [Lesson 11: Subagents](11-subagents.md)
