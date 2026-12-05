"""The site's course data: structure, links to real lessons, and quizzes that can't be gamed.

The quiz bank once had 204 of 224 answers in the same position and the correct option as the strictly
longest in 206 (docs/interview/bug-stories.md #16). These tests keep the answer key from leaking again.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COURSE = json.loads((ROOT / "site" / "course.json").read_text())
QUESTIONS = [(lid, q) for lid, lesson in COURSE["lessons"].items() for q in lesson["quiz"]]


def test_every_part_lesson_has_an_entry_and_a_doc():
    lessons = COURSE["lessons"]
    for part in COURSE["parts"]:
        for lid in part["lessons"]:
            assert lid in lessons, f"part {part['id']} lists missing lesson {lid}"
            if not lid.startswith("P"):
                assert (ROOT / "docs" / f"{lessons[lid]['slug']}.md").exists(), lessons[lid]["slug"]
    every_doc = {p.stem for p in (ROOT / "docs").glob("[0-9][0-9]-*.md")}
    listed = {lessons[lid]["slug"] for part in COURSE["parts"] for lid in part["lessons"]}
    assert every_doc <= listed, f"lessons missing from the site: {sorted(every_doc - listed)}"


def test_extras_point_at_real_files():
    for extra in COURSE["extras"]:
        file = extra["file"].removeprefix("guides/")  # the site serves docs/claude-project.md as guides/
        assert (ROOT / "docs" / file).exists(), extra["file"]


def test_questions_are_well_formed():
    for lid, q in QUESTIONS:
        assert len(q["o"]) == 4 and len(set(q["o"])) == 4, (lid, q["q"])
        assert 0 <= q["a"] < 4 and q["why"].strip(), (lid, q["q"])
    assert all(len(lesson["quiz"]) >= 2 for lesson in COURSE["lessons"].values())


def test_answer_positions_are_balanced():
    counts = Counter(q["a"] for _, q in QUESTIONS)
    assert max(counts.values()) <= 0.30 * len(QUESTIONS), counts


def test_the_longest_option_is_not_a_reliable_tell():
    strictly_longest = sum(len(q["o"][q["a"]]) > sorted(map(len, q["o"]))[-2] for _, q in QUESTIONS)
    assert strictly_longest <= 0.40 * len(QUESTIONS), f"correct option is the longest in {strictly_longest}/{len(QUESTIONS)}"


def test_the_site_shuffles_options_uniformly():
    html = (ROOT / "site" / "index.html").read_text()
    assert not re.search(r"\.sort\(\(\)\s*=>\s*rnd\(\)", html), "sort() with a random comparator is a biased shuffle"
    assert "Fisher-Yates" in html


def test_site_hides_lesson_check_comments():
    # Lessons carry <!-- result: ... --> markers for tests/test_lesson_numbers.py; the site's renderer escapes
    # HTML, so it must drop whole-line comments or readers see the markers as text.
    html = (ROOT / "site" / "index.html").read_text()
    assert '.replace(/^[ \\t]*<!--[\\s\\S]*?-->[ \\t]*$\\n?/gm, "")' in html
