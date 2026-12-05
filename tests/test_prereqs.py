"""Keep the prerequisite exercises honest: solutions pass every check, and exercise files stay unsolved stubs
with the same functions as the solutions."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "prereqs"


def _run_checks(target: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")],
                          env={**os.environ, "PREREQ_TARGET": target}, capture_output=True, text=True, timeout=300)


def test_reference_solutions_pass_every_check():
    r = _run_checks("solutions")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]


def test_exercises_are_not_already_solved():
    r = _run_checks("exercises")
    assert r.returncode != 0
    failed = int(re.search(r"(\d+) failed", r.stdout).group(1))
    assert failed > 100, r.stdout[-2000:]


def _python_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            if isinstance(node, ast.ClassDef):
                names |= {f"{node.name}.{n.name}" for n in node.body if isinstance(n, ast.FunctionDef)}
    return names


def test_exercises_match_solutions():
    solutions = sorted((ROOT / "solutions").glob("p[0-9]*_*"))
    assert len(solutions) == 15
    for sol in solutions:
        ex = ROOT / "exercises" / sol.name
        assert ex.exists(), ex
        if sol.suffix == ".py":
            assert _python_names(ex) == _python_names(sol), sol.name
        else:
            fns = lambda p: set(re.findall(r"^(\w+)\(\) \{", p.read_text(), flags=re.M))  # noqa: E731
            assert fns(ex) == fns(sol), sol.name
        assert (ROOT / "tests" / f"test_{sol.stem}.py").exists()
