"""Checks for prerequisite P6: testing and debugging. Run: uv run pytest prereqs/tests/test_p6_testing.py"""

from __future__ import annotations

import re

import pytest
from conftest import load

m = load("p6_testing")


def correct(title):
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug[:50].rstrip("-")


MUTANTS = {
    "doesn't collapse runs of separators": lambda t: re.sub(r"[^a-z0-9]", "-", t.lower()).strip("-")[:50].rstrip("-"),
    "keeps leading and trailing dashes": lambda t: re.sub(r"[^a-z0-9]+", "-", t.lower())[:50],
    "drops digits": lambda t: re.sub(r"[^a-z]+", "-", t.lower()).strip("-")[:50].rstrip("-"),
    "no length limit": lambda t: re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-"),
    "can end with a dash after cutting": lambda t: re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")[:50],
    "doesn't lowercase": lambda t: re.sub(r"[^A-Za-z0-9]+", "-", t).strip("-")[:50].rstrip("-"),
}


def test_your_checks_pass_on_a_correct_slugify():
    m.check_slugify(correct)


@pytest.mark.parametrize("bug", MUTANTS)
def test_your_checks_catch_each_bug(bug):
    with pytest.raises(AssertionError):
        m.check_slugify(MUTANTS[bug])


def test_median():
    assert m.median([3, 1, 2]) == 2
    assert m.median([4, 1, 3, 2]) == 2.5
    data = [5, 1, 4]
    m.median(data)
    assert data == [5, 1, 4], "median must not reorder the caller's list"
    with pytest.raises(ValueError):
        m.median([])


@pytest.mark.parametrize("text,seconds", [("1h30m", 5400), ("45s", 45), ("2m5s", 125), ("1h", 3600), (" 10m ", 600)])
def test_parse_duration(text, seconds):
    assert m.parse_duration(text) == seconds


@pytest.mark.parametrize("bad", ["", "abc", "1h banana", "5x", "m"])
def test_parse_duration_rejects_garbage(bad):
    with pytest.raises(ValueError):
        m.parse_duration(bad)
