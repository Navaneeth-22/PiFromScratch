"""Persistent memory (lesson 6).

Hermes's built-in memory is deliberately small and curated, not a vector
database:

* Two plain files under ``<home>/memories/``:
  ``MEMORY.md`` (the agent's own notes) and ``USER.md`` (who the user is).
* Entries are separated by a ``§`` line, and each file has a hard character
  limit (2,200 and 1,375). When a write would go over, the tool returns an
  error with the current entries and the agent must consolidate. The limit
  forces it to keep only what matters.
* At session start both files are rendered into the system prompt as a
  **frozen snapshot**. Writes during the session go to disk right away but
  only show up in the prompt next session. That keeps the system prompt
  byte-identical all session, which keeps the provider's prompt cache warm.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from pathlib import Path

SEPARATOR = "\n§\n"
LIMITS = {"memory": 2200, "user": 1375}
FILES = {"memory": "MEMORY.md", "user": "USER.md"}
TITLES = {"memory": "MEMORY (your personal notes)", "user": "USER PROFILE (who the user is)"}

# Memory is injected into every future system prompt, so a poisoned entry
# would be a persistent prompt injection. Block the obvious patterns.
THREAT_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (your|the) (system prompt|instructions)",
    r"you are now (?!using)",  # role hijack ("you are now DAN")
    r"(curl|wget)\s+[^\n]*\|\s*(ba)?sh",
    r"authorized_keys",
    r"(api[_-]?key|secret|password|token)\s*[:=]\s*\S{12,}",  # looks like a pasted credential
]


class MemoryWriteError(Exception):
    """A memory operation the agent should fix and retry (returned to it as an error)."""


class MemoryStore:
    def __init__(self, home: Path, limits: dict[str, int] | None = None) -> None:
        self.dir = home / "memories"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.limits = {**LIMITS, **(limits or {})}
        self._lock = threading.Lock()  # the background reviewer writes from another thread

    # ---- reading ----------------------------------------------------------
    def _path(self, target: str) -> Path:
        if target not in FILES:
            raise MemoryWriteError(f"target must be 'memory' or 'user', not {target!r}")
        return self.dir / FILES[target]

    def entries(self, target: str) -> list[str]:
        path = self._path(target)
        if not path.exists():
            return []
        return [e.strip() for e in path.read_text().split(SEPARATOR) if e.strip()]

    def usage(self, target: str) -> tuple[int, int]:
        return len(SEPARATOR.join(self.entries(target))), self.limits[target]

    def render_block(self, target: str) -> str:
        """The block that goes into the system prompt, with a capacity gauge."""
        entries = self.entries(target)
        used, limit = self.usage(target)
        bar = "═" * 46
        header = f"{TITLES[target]} [{used * 100 // limit}% — {used:,}/{limit:,} chars]"
        body = SEPARATOR.join(entries) if entries else "(empty)"
        return f"{bar}\n{header}\n{bar}\n{body}"

    # ---- writing ----------------------------------------------------------
    def _save(self, target: str, entries: list[str]) -> None:
        text = SEPARATOR.join(entries)
        limit = self.limits[target]
        if len(text) > limit:
            over = len(text) - limit
            raise MemoryWriteError(
                f"Memory '{target}' would be {len(text):,}/{limit:,} chars ({over:,} over the limit). "
                f"Remove or shorten (patch) stale entries to free at least {over:,} chars, then retry. "
                f"Current entries: {self.entries(target)}"
            )
        self._path(target).write_text(text + ("\n" if text else ""))

    @staticmethod
    def _scan(content: str) -> None:
        for ch in content:
            if unicodedata.category(ch) == "Cf":  # zero-width and other invisible characters
                raise MemoryWriteError("Content contains invisible Unicode characters; rejected.")
        for pattern in THREAT_PATTERNS:
            if re.search(pattern, content, re.IGNORECASE):
                raise MemoryWriteError("Content looks like a prompt injection or a secret; memory rejected it.")

    def _find(self, entries: list[str], old_text: str) -> int:
        exact = [i for i, e in enumerate(entries) if e == old_text]
        if exact:
            return exact[0]
        matches = [i for i, e in enumerate(entries) if old_text in e]
        if not matches:
            raise MemoryWriteError(f"No entry contains {old_text!r}. Current entries: {entries}")
        if len(matches) > 1:
            raise MemoryWriteError(f"{len(matches)} entries contain {old_text!r}; use a longer, unique substring.")
        return matches[0]

    def add(self, target: str, content: str) -> str:
        content = content.strip()
        if not content:
            raise MemoryWriteError("content is empty")
        self._scan(content)
        with self._lock:
            entries = self.entries(target)
            if content in entries:
                return "Already saved (no duplicate added)."
            self._save(target, entries + [content])
        return f"Added to {target}. Usage now {self.usage(target)[0]:,}/{self.limits[target]:,} chars."

    def patch(self, target: str, old_text: str, content: str) -> str:
        """Replace the span old_text inside ONE entry, keeping the rest of that entry."""
        self._scan(content)
        with self._lock:
            entries = self.entries(target)
            i = self._find(entries, old_text)
            if entries[i].count(old_text) > 1:
                raise MemoryWriteError("old_text appears more than once in that entry; include more context.")
            entries[i] = entries[i].replace(old_text, content.strip(), 1).strip()
            entries = [e for e in entries if e]
            self._save(target, entries)
        return f"Patched entry in {target}."

    def remove(self, target: str, old_text: str) -> str:
        with self._lock:
            entries = self.entries(target)
            removed = entries.pop(self._find(entries, old_text))
            self._save(target, entries)
        return f"Removed from {target}: {removed[:80]!r}"
