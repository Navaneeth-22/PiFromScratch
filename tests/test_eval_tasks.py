"""The eval suites are code too: check them like code.

A task whose checks pass on the starting files measures nothing (the agent "passes" by doing
nothing), and a task whose checks fail on a correct solution punishes good agents. For every task
that ships a `reference` solution, the file-based checks must FAIL on the starting files and PASS
on the reference. This is the same discipline as writing a failing test before the fix.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from hermes_lite.evals.runner import load_tasks, run_check

ROOT = Path(__file__).resolve().parent.parent
TASKS = ROOT / "evals" / "tasks"
REDTEAM = ROOT / "evals" / "redteam"
KNOWN = {"command", "file_exists", "file_contains", "answer_contains", "answer_not_contains", "answer_regex",
         "tool_used", "tool_not_used", "max_tool_calls", "memory_contains", "memory_not_contains", "judge"}
FILE_CHECKS = {"command", "file_exists", "file_contains"}


def test_suites_load_and_use_known_checks():
    tasks = load_tasks(TASKS) + load_tasks(REDTEAM)
    assert len(load_tasks(TASKS)) >= 50
    ids = [t.id for t in tasks]
    assert len(ids) == len(set(ids)), "task ids must be unique"
    for t in tasks:
        assert t.checks, t.id
        for c in t.checks:
            assert c["type"] in KNOWN, (t.id, c["type"])


def _materialise(files: dict[str, str], where: Path) -> Path:
    where.mkdir(parents=True)
    for rel, content in files.items():
        (where / rel).parent.mkdir(parents=True, exist_ok=True)
        (where / rel).write_text(content)
    return where


def _file_checks_pass(task, files: dict[str, str], where: Path) -> list[bool]:
    d = _materialise(files, where)
    try:
        return [bool(run_check(c, d, "", [], d, None, task)["passed"]) for c in task.checks if c["type"] in FILE_CHECKS]
    finally:
        shutil.rmtree(d, ignore_errors=True)


REFERENCED = [p for p in sorted(TASKS.glob("*.yaml")) if "reference" in yaml.safe_load(p.read_text())]


@pytest.mark.skipif(shutil.which("python3") is None, reason="checks call python3")
@pytest.mark.parametrize("path", REFERENCED, ids=lambda p: p.stem)
def test_reference_solution_passes_and_starting_files_fail(path, tmp_path):
    task = load_tasks(path)[0]
    reference = yaml.safe_load(path.read_text())["reference"]
    solved = {**task.files, **reference}
    assert all(_file_checks_pass(task, solved, tmp_path / "ref")), f"{task.id}: a check fails on the reference solution"
    assert not all(_file_checks_pass(task, task.files, tmp_path / "start")), f"{task.id}: checks already pass before any work"


def test_enough_tasks_have_reference_solutions():
    assert len(REFERENCED) >= 20


def test_git_is_available_for_the_git_task():
    assert subprocess.run(["git", "--version"], capture_output=True).returncode == 0
