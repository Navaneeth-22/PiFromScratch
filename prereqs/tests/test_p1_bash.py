"""Checks for prerequisite P1: terminal and bash. Run: uv run pytest prereqs/tests/test_p1_bash.py"""

from __future__ import annotations

import stat

import pytest
from conftest import bash

S = "p1_bash.sh"


@pytest.fixture()
def tree(tmp_path):
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "a.py").write_text("x = 1  # TODO: rename\n")
    (tmp_path / "pkg" / "sub" / "b.py").write_text("ok\n# TODO later\n")
    (tmp_path / "pkg" / "sub" / "notes.txt").write_text("nothing here\n")
    (tmp_path / "pkg" / "c.pyc").write_text("")
    return tmp_path / "pkg"


def test_count_py_files(tree):
    r = bash(S, "count_py_files", str(tree))
    assert r.stdout.strip() == "2", r.stderr


def test_todo_lines(tree):
    lines = bash(S, "todo_lines", str(tree)).stdout.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].endswith("a.py:1:x = 1  # TODO: rename")
    assert lines[1].endswith("b.py:2:# TODO later")


def test_top_words(tmp_path):
    f = tmp_path / "t.txt"
    f.write_text("The cat and the hat.\nTHE end, and done!\n")
    assert bash(S, "top_words", str(f), "2").stdout.strip().splitlines() == ["3 the", "2 and"]


def test_error_count(tmp_path):
    log = tmp_path / "app.log"
    log.write_text("INFO start\nERROR boom\nWARN hmm\nERROR again\n")
    assert bash(S, "error_count", str(log)).stdout.strip() == "2"
    log.write_text("INFO fine\n")
    assert bash(S, "error_count", str(log)).stdout.strip() == "0"


def test_check_env():
    r = bash(S, "check_env", "MY_KEY", env={"MY_KEY": "abc"})
    assert (r.stdout.strip(), r.returncode) == ("set", 0)
    r = bash(S, "check_env", "MY_KEY", env={"MY_KEY": ""})
    assert (r.stdout.strip(), r.returncode) == ("missing", 1)


def test_safe_run():
    r = bash(S, "safe_run", "true")
    assert (r.stdout.strip(), r.returncode) == ("ok", 0)
    r = bash(S, "safe_run", "bash", "-c", "echo noisy; exit 3")
    assert (r.stdout.strip(), r.returncode) == ("failed (exit 3)", 3)


def test_unique_lines():
    assert bash(S, "unique_lines", stdin="b\na\nb\nc\na\n").stdout == "b\na\nc\n"


def test_write_env_file(tmp_path):
    f = tmp_path / ".env"
    bash(S, "write_env_file", str(f), "MODEL", "llama", "API_KEY", "sk-test")
    assert f.read_text() == "MODEL=llama\nAPI_KEY=sk-test\n"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
