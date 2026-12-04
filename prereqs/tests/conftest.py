"""Shared helpers for the prerequisite exercises.

By default the tests check your files in prereqs/exercises/. Set PREREQ_TARGET=solutions to run them against the
reference solutions instead (the main test suite does this to keep the solutions correct).
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / os.environ.get("PREREQ_TARGET", "exercises")


def load(name: str) -> ModuleType:
    """Import prereqs/<target>/<name>.py as a fresh module."""
    path = TARGET / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"prereq_{TARGET.name}_{name}", path)
    assert spec and spec.loader, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


def bash(script: str, fn: str, *args: str, cwd: Path | None = None, env: dict[str, str] | None = None,
         stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    """Source prereqs/<target>/<script> in bash and call one of its functions."""
    path = TARGET / script
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(["bash", "-c", 'source "$0" && "$@"', str(path), fn, *args], cwd=cwd, env=full_env,
                          input=stdin, capture_output=True, text=True, timeout=30)
