"""Chunking (lesson 17): splitting documents into retrievable pieces.

Retrieval quality is decided here more than anywhere else. A chunk must be:
* small enough that a match means something (and several fit in the prompt),
* big enough to make sense on its own,
* cut at natural boundaries: a heading, a function, a paragraph, not mid-sentence.

Strategies implemented, picked by file type:
  markdown  split at headings; each chunk is prefixed with its heading path
            ("Setup > Install") so a chunk that says "run it" still knows
            what "it" is ("contextual chunk headers").
  python    split at top-level def/class boundaries.
  other     pack paragraphs (blank-line separated) up to a size limit.
Every strategy then packs lines up to ``max_chars`` with a little overlap,
and records start/end line numbers so answers can cite ``file.py:10-42``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*)")
PY_BOUNDARY = re.compile(r"^(def |class |async def |@)")


@dataclass
class Chunk:
    source: str
    text: str
    start_line: int  # 1-based, inclusive
    end_line: int
    heading: str = ""

    @property
    def citation(self) -> str:
        return f"{self.source}:{self.start_line}-{self.end_line}"

    @property
    def embed_text(self) -> str:
        """What gets embedded/indexed: heading context + body."""
        return f"{self.source} | {self.heading}\n{self.text}" if self.heading else f"{self.source}\n{self.text}"


def _pack(lines: list[str], first_line: int, source: str, heading: str, max_chars: int, overlap: int) -> list[Chunk]:
    """Greedily pack consecutive lines into chunks of <= max_chars, overlapping by `overlap` lines."""
    chunks: list[Chunk] = []
    start = 0
    while start < len(lines):
        size, end = 0, start
        while end < len(lines) and (size + len(lines[end]) + 1 <= max_chars or end == start):
            size += len(lines[end]) + 1
            end += 1
        text = "\n".join(lines[start:end]).strip()
        if text:
            chunks.append(Chunk(source, text, first_line + start, first_line + end - 1, heading))
        if end >= len(lines):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _sections(lines: list[str], is_boundary) -> list[tuple[int, int]]:
    """(start, end) line index ranges, starting a new section at each boundary line."""
    starts = [0] + [i for i, line in enumerate(lines) if i > 0 and is_boundary(line)]
    return [(s, e) for s, e in zip(starts, starts[1:] + [len(lines)], strict=True) if s < e]


def chunk_markdown(text: str, source: str, max_chars: int = 1200, overlap: int = 1) -> list[Chunk]:
    lines = text.splitlines()
    out: list[Chunk] = []
    path: list[tuple[int, str]] = []  # (level, title) stack
    in_code = False
    boundaries = []
    for i, line in enumerate(lines):
        if line.startswith("```"):
            in_code = not in_code
        boundaries.append(not in_code and bool(HEADING.match(line)))
    for s, e in _sections(lines, lambda line, _it=iter(boundaries[1:]): next(_it)):
        m = HEADING.match(lines[s]) if boundaries[s] else None
        if m:
            level = len(m.group(1))
            path = [p for p in path if p[0] < level] + [(level, m.group(2).strip())]
        heading = " > ".join(t for _, t in path)
        out.extend(_pack(lines[s:e], s + 1, source, heading, max_chars, overlap))
    return out


def chunk_python(text: str, source: str, max_chars: int = 1500, overlap: int = 0) -> list[Chunk]:
    lines = text.splitlines()
    out: list[Chunk] = []
    prev_decorator = False
    bounds = []
    for line in lines:
        is_b = bool(PY_BOUNDARY.match(line)) and not prev_decorator  # keep decorators with their def
        bounds.append(is_b)
        prev_decorator = line.startswith("@")
    it = iter(bounds[1:])
    for s, e in _sections(lines, lambda _line: next(it)):
        m = re.match(r"^(?:async )?(?:def|class) (\w+)", next((ln for ln in lines[s:e] if not ln.startswith("@")), ""))
        out.extend(_pack(lines[s:e], s + 1, source, m.group(1) if m else "", max_chars, overlap))
    return out


def chunk_text(text: str, source: str, max_chars: int = 1200, overlap: int = 1) -> list[Chunk]:
    lines = text.splitlines()
    it = iter([i > 0 and lines[i - 1].strip() == "" and line.strip() != "" for i, line in enumerate(lines)][1:])
    out: list[Chunk] = []
    buf: list[tuple[int, int]] = []
    sections = _sections(lines, lambda _line: next(it))
    # Merge small paragraphs together so chunks aren't tiny.
    for s, e in sections:
        if buf and sum(len(ln) + 1 for a, b in buf for ln in lines[a:b]) + sum(len(ln) + 1 for ln in lines[s:e]) > max_chars:
            a, b = buf[0][0], buf[-1][1]
            out.extend(_pack(lines[a:b], a + 1, source, "", max_chars, overlap))
            buf = []
        buf.append((s, e))
    if buf:
        a, b = buf[0][0], buf[-1][1]
        out.extend(_pack(lines[a:b], a + 1, source, "", max_chars, overlap))
    return out


def chunk_file(path: Path, text: str, source: str | None = None) -> list[Chunk]:
    source = source or str(path)
    suffix = path.suffix.lower()
    if suffix in (".md", ".markdown", ".mdx"):
        return chunk_markdown(text, source)
    if suffix == ".py":
        return chunk_python(text, source)
    return chunk_text(text, source)
