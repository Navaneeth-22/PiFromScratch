"""System prompt assembly (lessons 5-7).

The system prompt is built ONCE per session and then never changes (Hermes
does the same). Providers cache the longest unchanged prefix of a request, so
a frozen system prompt means every later turn re-uses the cache: faster and,
on paid APIs, much cheaper. Anything that changes mid-session (new memories,
new skills) waits for the next session.

Layers, in order:
    1. identity        SOUL.md in the agent's home (edit it to change the personality)
    2. tool guidance   how to work with the tools
    3. memory          frozen snapshot of MEMORY.md and USER.md        (lesson 6)
    4. skills index    one line per skill: progressive disclosure      (lesson 7)
    5. project context AGENTS.md / HERMES.md from the working directory
    6. environment     cwd, OS, date
"""

from __future__ import annotations

import platform
import time
from pathlib import Path

from hermes_lite.memory import MemoryStore
from hermes_lite.security import SECURITY_GUIDANCE
from hermes_lite.skills import SkillStore

DEFAULT_SOUL = """You are Hermes Lite, a capable AI agent that works in the user's terminal. You help \
with software engineering, research, writing, and automating tasks. You are direct, practical and \
honest: you say when you are unsure, and you check your work."""

TOOL_GUIDANCE = """## How you work
- Act, don't just describe: use your tools to inspect files, run commands and verify results.
- Read a file before you patch it. Prefer patch over rewriting whole files.
- After changing code, run it or its tests to confirm the change works.
- If a tool returns an error, read it carefully and adjust your next call.
- Keep the user informed with short updates; finish with a concise summary of what you did."""

MEMORY_GUIDANCE = """## Memory
You have persistent memory across sessions (shown below as it was when this session started). \
Use the `memory` tool to save durable facts: the user's preferences and corrections (target='user'), \
environment facts, project conventions and lessons learned (target='memory'). Save proactively when \
you learn something that will matter next time. Keep entries compact; consolidate when above 80%. \
A sentence saying "I'll remember that" saves nothing: only the tool call does."""

SKILLS_GUIDANCE = """## Skills
Skills are step-by-step procedures you or the user saved earlier. Before starting a task, check \
whether a skill below covers it; if so, load it with `skill_view` and follow it. After finishing a \
complex task that is likely to recur, save the procedure with `skill_manage` (action='create'). If \
a skill you used was wrong or incomplete, patch it."""

SESSION_GUIDANCE = """## Past conversations
Use `session_search` when the user refers to earlier work or when past context would help."""

KNOWLEDGE_GUIDANCE = """## Knowledge base
The user has indexed documents you can search with `knowledge_search`. Search it before answering \
questions about those documents, and cite the passages you used as [path:lines]. If the passages \
don't contain the answer, say so instead of guessing."""

CONTEXT_FILES = ("AGENTS.md", "HERMES.md", ".hermes.md")
MAX_CONTEXT_FILE_CHARS = 20_000


def load_soul(home: Path) -> str:
    soul = home / "SOUL.md"
    if not soul.exists():
        home.mkdir(parents=True, exist_ok=True)
        soul.write_text(DEFAULT_SOUL + "\n")
    return soul.read_text().strip()


def load_project_context(cwd: Path) -> str:
    for name in CONTEXT_FILES:
        f = cwd / name
        if f.is_file():
            text = f.read_text(errors="replace")
            if len(text) > MAX_CONTEXT_FILE_CHARS:
                text = text[:MAX_CONTEXT_FILE_CHARS] + "\n…[truncated]"
            return f"## Project context ({name})\n{text.strip()}"
    return ""


def build_system_prompt(
    home: Path,
    cwd: Path,
    tool_names: list[str],
    memory: MemoryStore | None = None,
    skills: SkillStore | None = None,
    security: bool = True,
) -> str:
    parts = [load_soul(home), TOOL_GUIDANCE]
    if security:
        parts.append(SECURITY_GUIDANCE)

    if memory is not None and "memory" in tool_names:
        parts.append(MEMORY_GUIDANCE)
        parts.append(memory.render_block("memory"))
        parts.append(memory.render_block("user"))

    if skills is not None and "skill_view" in tool_names:
        parts.append(SKILLS_GUIDANCE)
        parts.append("Available skills:\n" + skills.index())

    if "session_search" in tool_names:
        parts.append(SESSION_GUIDANCE)

    if "knowledge_search" in tool_names:
        parts.append(KNOWLEDGE_GUIDANCE)

    project = load_project_context(cwd)
    if project:
        parts.append(project)

    parts.append(
        "## Environment\n"
        f"- Working directory: {cwd}\n"
        f"- OS: {platform.system()} {platform.release()}\n"
        f"- Session started: {time.strftime('%Y-%m-%d %H:%M %Z')}"
    )
    return "\n\n".join(p for p in parts if p)
