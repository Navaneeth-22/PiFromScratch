"""Checks for prerequisite P2: git essentials. Run: uv run pytest prereqs/tests/test_p2_git.py"""

from __future__ import annotations

import os
import subprocess

import pytest
from conftest import bash

S = "p2_git.sh"
ENV = {"GIT_AUTHOR_NAME": "Learner", "GIT_AUTHOR_EMAIL": "learner@example.com",
       "GIT_COMMITTER_NAME": "Learner", "GIT_COMMITTER_EMAIL": "learner@example.com"}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                          env={**os.environ, **ENV}).stdout.strip()


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git(r, "init", "-q", "-b", "main")
    (r / "README.md").write_text("hello\n")
    git(r, "add", "README.md")
    git(r, "commit", "-q", "-m", "Initial commit")
    return r


def run(fn, *args):
    return bash(S, fn, *map(str, args), env=ENV)


def test_current_branch(repo):
    assert run("current_branch", repo).stdout.strip() == "main"


def test_feature_commit(repo):
    r = run("feature_commit", repo, "feature/notes", "notes.txt", "remember")
    assert r.returncode == 0, r.stderr
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "feature/notes"
    assert git(repo, "log", "-1", "--format=%s") == "Add notes.txt"
    assert (repo / "notes.txt").read_text() == "remember\n"
    assert git(repo, "status", "--porcelain") == ""


def test_last_message(repo):
    assert run("last_message", repo).stdout.strip() == "Initial commit"


def test_changed_since(repo):
    (repo / "b.txt").write_text("b\n")
    (repo / "a.txt").write_text("a\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "two files")
    assert run("changed_since", repo, "HEAD~1").stdout.split() == ["a.txt", "b.txt"]


def test_discard_changes(repo):
    (repo / "README.md").write_text("oops\n")
    run("discard_changes", repo, "README.md")
    assert (repo / "README.md").read_text() == "hello\n"


def test_ignore_env(repo):
    run("ignore_env", repo)
    (repo / ".env").write_text("API_KEY=secret\n")
    assert git(repo, "status", "--porcelain") == ""  # .env is ignored and .gitignore is committed
    assert git(repo, "log", "-1", "--format=%s") == "Ignore .env"


def test_commits_ahead(repo):
    git(repo, "switch", "-q", "-c", "work")
    for i in range(3):
        (repo / f"f{i}.txt").write_text(str(i))
        git(repo, "add", ".")
        git(repo, "commit", "-q", "-m", f"c{i}")
    assert run("commits_ahead", repo, "main").stdout.strip() == "3"


def test_unstage(repo):
    (repo / "README.md").write_text("changed\n")
    git(repo, "add", "README.md")
    run("unstage", repo, "README.md")
    assert git(repo, "diff", "--cached", "--name-only") == ""
    assert (repo / "README.md").read_text() == "changed\n"
