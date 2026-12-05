"""Lessons quote numbers; these tests keep them labelled and in step with the code (devtools/lesson_check.py).

If a test here fails after you changed some code, rerun the demo it names, e.g.
`uv run python -m hermes_lite.devtools.lesson_demos 41`, and update the lesson's numbers (and its prose).
"""

from __future__ import annotations

import pytest

from hermes_lite.devtools import lesson_check as lc

LESSONS = lc.lesson_files()


@pytest.fixture(scope="module", autouse=True)
def _demos_run_in_parallel():
    lc.prefetch_demos()


@pytest.mark.parametrize("path", LESSONS, ids=[p.name[:2] for p in LESSONS])
def test_lesson_numbers_are_labelled_and_match_the_code(path):
    problems = lc.check_text(path.read_text(), path.name)
    assert not problems, "\n".join(map(str, problems))


def test_every_demo_is_used_by_some_lesson():
    used = {b.demo for p in LESSONS for b in lc.parse(p.read_text())[0] if b.demo}
    assert set(lc.DEMOS) - used == set(), "unused demos: remove them or quote their numbers"


# ---- the checker itself, on small made-up lessons (no demos run) ----------------------------------


def check(text: str) -> list[str]:
    return [p.message for p in lc.check_text(text, "x.md", run_demos=False)]


def test_numeric_table_outside_a_block_is_reported():
    assert any("outside a result/figures block" in m for m in check("| a | b |\n|---|---|\n| x | 0.75 |\n"))
    assert check("| licence | MIT |\n|---|---|\n| Apache-2.0 | yes |\n") == []  # versions aren't results


def test_simulated_block_needs_its_label():
    body = "| a | b |\n|---|---|\n| x | 0.75 |\n<!-- /figures -->\n"
    assert any("label line" in m for m in check("<!-- figures: simulated -->\n" + body))
    assert check("<!-- figures: simulated -->\n> **Simulated.** Rates set in code.\n\n" + body) == []
    assert check("<!-- figures: worked -->\n" + body) == []  # worked arithmetic needs no label


def test_unknown_kind_and_demo_and_unclosed_blocks_are_reported():
    assert any("unknown kind" in m for m in check("<!-- figures: guessed -->\n<!-- /figures -->\n"))
    assert any("unknown demo" in m for m in check("<!-- result: nope | measured -->\n<!-- /result -->\n"))
    assert any("never closed" in m for m in check("<!-- figures: worked -->\n| x | 0.5 |\n"))


def test_simulated_figures_repeated_in_prose_need_a_label_word():
    block = "<!-- figures: simulated -->\n> **Simulated.** Set in code.\n\n| x | 0.437 |\n<!-- /figures -->\n\n"
    assert any("repeated without saying so" in m for m in check(block + "The method scores 0.44.\n"))
    assert check(block + "In the simulation the method scores 0.44.\n") == []
    assert check(block + "Use a threshold of 0.5.\n") == []  # round values are parameters, not results


def test_numbers_in_a_result_block_must_appear_in_the_demo_output():
    block = lc.parse("<!-- result: workflows | measured -->\n| a | 0.437 | 1,234 | 7 |\n<!-- /result -->\n")[0][0]
    assert lc.unmatched_numbers(block, "score 0.4371, count 1234") == []  # rounding and commas are fine
    assert lc.unmatched_numbers(block, "score 0.45, count 1234") == ["0.437"]
    assert lc.unmatched_numbers(block, "43.7% of 1,234") == []  # a fraction may be quoted as a percentage


def test_wall_clock_durations_only_have_to_be_close():
    block = lc.parse("<!-- result: workflows | measured -->\nsequential 0.80s, 0.437\n<!-- /result -->\n")[0][0]
    assert lc.unmatched_numbers(block, "sequential 0.83s, 0.437") == []
    assert lc.unmatched_numbers(block, "sequential 1.20s, 0.437") == ["0.80"]
