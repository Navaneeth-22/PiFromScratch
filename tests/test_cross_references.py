"""Lesson numbers in cross-references must point at the right lesson.

Parts have been reordered more than once, which renumbers lessons. These checks catch references that were missed:
a markdown link whose visible number disagrees with the file it opens, an interview answer that points at a lesson
that doesn't exist, and an answer whose code name (`assemble`, `sandbox.py`) appears in none of the lessons it cites.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
LESSONS = {int(p.name[:2]): p for p in DOCS.glob("[0-9][0-9]-*.md")}
LINK = re.compile(r"\[(?:[Ll]essons? )?(\d{1,2})\]\((?:\.\./)*(?:docs/)?(\d{2})-[a-z0-9-]+\.md[^)]*\)")
ARROW = re.compile(r"→ ((?:\d{1,2}(?:,\s*)?)+)((?:,?\s*`[^`]+`)*)")


def _markdown_files() -> list[Path]:
    skip = {"progress", ".venv", "node_modules", ".git"}
    return [p for p in ROOT.rglob("*.md") if not skip & set(p.relative_to(ROOT).parts)]


def test_link_labels_match_their_lesson_files() -> None:
    bad = []
    for path in _markdown_files():
        for i, line in enumerate(path.read_text().splitlines(), 1):
            for label, target in LINK.findall(line):
                if int(label) != int(target):
                    bad.append(f"{path.relative_to(ROOT)}:{i}: [{label}] links to lesson {target}")
    assert not bad, "\n".join(bad)


def _answers() -> list[tuple[int, list[int], list[str]]]:
    text = (DOCS / "interview" / "questions.md").read_text()
    out = []
    for m in ARROW.finditer(text.replace("\n", " ")):
        nums = [int(n) for n in re.findall(r"\d{1,2}", m.group(1))]
        names = re.findall(r"`([^`]+)`", m.group(2))
        out.append((m.start(), nums, names))
    return out


def test_question_bank_cites_lessons_that_exist() -> None:
    missing = sorted({n for _, nums, _ in _answers() for n in nums if n not in LESSONS})
    assert not missing, f"questions.md cites lessons that don't exist: {missing}"


def test_question_bank_code_names_appear_in_a_cited_lesson() -> None:
    bad = []
    for _, nums, names in _answers():
        texts = " ".join(LESSONS[n].read_text() for n in nums if n in LESSONS)
        for name in names:
            stem = name.split("/")[-1].removesuffix(".py")
            if stem not in texts:
                bad.append(f"`{name}` is in none of lessons {nums}")
    assert not bad, "\n".join(bad)
