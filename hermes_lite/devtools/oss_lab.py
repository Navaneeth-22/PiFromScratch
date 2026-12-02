'''Open-source contribution practice lab (lesson 35).

    uv run hermes-lite lab init ~/oss-lab
    cd ~/oss-lab/textkit && cat ISSUES.md CONTRIBUTING.md
    ... fix an issue on a branch ...
    python tools/check_pr.py          # the maintainer bot reviews your branch
    uv run hermes-lite lab advance ~/oss-lab   # upstream moves on: rebase and resolve conflicts

``init`` builds the same topology as a real GitHub contribution, all local:

    ~/oss-lab/upstream.git   the project's repository (maintainers push here)
    ~/oss-lab/fork.git       "your fork on GitHub"
    ~/oss-lab/textkit        your clone: origin = your fork, upstream = the project

The project, ``textkit``, is a tiny text-utilities library with a realistic
history: 14 commits, release tags, a CONTRIBUTING guide with rules, open
issues, and a regression that slipped in between v0.2.0 and v0.3.0 (find it
with ``git bisect``). ``tools/check_pr.py`` is the strict maintainer bot: it
reviews your branch the way maintainers of large projects do (conventional
commits, tests that fail on main without your fix, changelog entry, focused
diff, no debug leftovers, up to date with upstream).
'''

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

MAINTAINER = {
    "GIT_AUTHOR_NAME": "Ada Maintainer", "GIT_AUTHOR_EMAIL": "ada@textkit.invalid",
    "GIT_COMMITTER_NAME": "Ada Maintainer", "GIT_COMMITTER_EMAIL": "ada@textkit.invalid",
}
CONTRIBUTOR = {
    "GIT_AUTHOR_NAME": "Grace Contributor", "GIT_AUTHOR_EMAIL": "grace@textkit.invalid",
    "GIT_COMMITTER_NAME": "Grace Contributor", "GIT_COMMITTER_EMAIL": "grace@textkit.invalid",
}

# ---------------------------------------------------------------------------------------------
# The project's files at various points in history
# ---------------------------------------------------------------------------------------------
INIT = '"""textkit: small, dependable text utilities."""\n\nfrom textkit.core import {names}\n\n__version__ = "{version}"\n__all__ = [{all}]\n'

CORE_V1 = '''"""Core text utilities."""


def slugify(text):
    """Turn text into a URL slug: "Hello World" -> "hello-world"."""
    text = text.lower().strip()
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
        elif ch in " _-":
            out.append("-")
    return "".join(out).strip("-")
'''

WORD_COUNT = '''

def word_count(text):
    """Number of whitespace-separated words in text."""
    return len(text.split())
'''

TRUNCATE_GOOD = '''

def truncate(text, width, suffix="…"):
    """Shorten text to at most `width` characters, ending with `suffix` if it was cut."""
    if width < len(suffix):
        raise ValueError("width must be at least len(suffix)")
    if len(text) <= width:
        return text
    return text[: width - len(suffix)] + suffix
'''

TRUNCATE_REGRESSED = '''

def truncate(text, width, suffix="…"):
    """Shorten text to at most `width` characters, ending with `suffix` if it was cut."""
    if width < len(suffix):
        raise ValueError("width must be at least len(suffix)")
    if len(text) < width:
        return text
    return text[: width - len(suffix)].rstrip() + suffix
'''

SLUGIFY_SEP = '''"""Core text utilities."""


def slugify(text, sep="-"):
    """Turn text into a URL slug: "Hello World" -> "hello-world"."""
    text = text.lower().strip()
    out = []
    for ch in text:
        if ch.isalnum():
            out.append(ch)
        elif ch in " _-":
            out.append(sep)
    return "".join(out).strip(sep)
'''

TESTS_V1 = '''import unittest

from textkit.core import slugify


class TestSlugify(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(slugify("Hello World"), "hello-world")
'''

TESTS_WC = '''

class TestWordCount(unittest.TestCase):
    def test_counts_words(self):
        self.assertEqual(word_count("one two  three"), 3)
'''

TESTS_SLUG_PUNCT = '''
    def test_drops_punctuation(self):
        self.assertEqual(slugify("Hi, there!"), "hi-there")
'''

TESTS_TRUNCATE = '''

class TestTruncate(unittest.TestCase):
    def test_cuts_long_text(self):
        self.assertEqual(truncate("hello world", 8), "hello w…")

    def test_rejects_tiny_width(self):
        with self.assertRaises(ValueError):
            truncate("abc", 0, suffix="...")
'''

TESTS_WC_EDGE = '''

class TestWordCountEdges(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(word_count(""), 0)

    def test_newlines(self):
        self.assertEqual(word_count("a\\nb\\tc"), 3)
'''

TESTS_SEP = '''
    def test_custom_separator(self):
        self.assertEqual(slugify("Hello World", sep="_"), "hello_world")
'''

README_V1 = """# textkit

Small, dependable text utilities. Pure Python, no dependencies.

```python
from textkit import slugify
slugify("Hello World")  # "hello-world"
```

## Development

Run the tests with:

```bash
python -m unittest discover -s tests -t .
```
"""

README_USAGE = """
## Usage

```python
from textkit import slugify, truncate, word_count

slugify("Hello World")          # "hello-world"
word_count("one two three")     # 3
truncate("hello world", 8)      # "hello w…"
```

Every function is pased plain strings and returns plain values.
"""

CONTRIBUTING_V1 = """# Contributing to textkit

Thanks for helping! Please read this whole page before opening a pull request.

## Workflow

1. Find or open an issue first (see ISSUES.md). Comment that you're working on it.
2. Fork, then create a branch from the latest `upstream/main`:
   `fix/<short-name>`, `feat/<short-name>`, `docs/<short-name>`, `test/<short-name>` or `refactor/<short-name>`.
3. Make ONE focused change. No drive-by reformatting, no unrelated fixes.
4. Add or update tests. Bug fixes need a regression test that FAILS on main and passes with your fix.
5. Add an entry under `## [Unreleased]` in CHANGELOG.md for any fix or feature.
6. Run `python tools/check_pr.py` and fix everything it reports.
7. Push to your fork and open a pull request against `upstream/main`, filling in the PR template.
"""

CONTRIBUTING_COMMITS = """
## Commit messages

We use Conventional Commits: `<type>(<optional scope>): <summary>`

- types: `fix`, `feat`, `docs`, `test`, `refactor`, `chore`
- summary in the imperative mood ("add", not "added"), lower case, no trailing period, at most 72 characters
- explain *why* in the body when it isn't obvious
- reference the issue in the body: `Fixes #2`

Good: `fix(core): keep text that exactly fits in truncate`
Bad: `Fixed bug`, `update core.py`, `WIP`
"""

CHANGELOG_V1 = """# Changelog

All notable changes are documented here. Format: [Keep a Changelog](https://keepachangelog.com), versioning: [SemVer](https://semver.org).

## [Unreleased]
"""

ISSUES = """# Open issues

These are the project's open issues (on GitHub they'd be in the issue tracker). Pick one, read
CONTRIBUTING.md, and work through it on a branch. Each issue is a different kind of contribution.

## #1 slugify produces double dashes  `bug` `good first issue`

> `slugify("Hello  World")` (two spaces) returns `"hello--world"`. I expected `"hello-world"`.
> Same with `slugify("rock & roll")` -> `"rock--roll"`.

Expected: runs of spaces, underscores, dashes and dropped punctuation collapse into a single separator.

## #2 truncate cuts text that already fits  `bug` `regression`

> Since upgrading to 0.3.0, `truncate("hello", 5)` returns `"hell…"`. In 0.2.0 it returned `"hello"`.

A regression. Find the commit that introduced it with `git bisect` before fixing, and mention it in
your commit message body ("Regression from <sha>").

## #3 word_count should be able to count unique words  `enhancement`

> I'd like `word_count(text, unique=True)` to count distinct words, case-insensitively,
> so `word_count("The cat and the hat", unique=True) == 4`.

Keep the default behaviour unchanged (backwards compatibility!), document the new parameter in the
docstring and README, and add tests.

## #4 Typo in README usage section  `docs` `good first issue`

> "Every function is pased plain strings" should say "passed".
"""

CHECK_PR = r'''#!/usr/bin/env python3
"""The maintainer bot: reviews your branch the way strict maintainers do.

    python tools/check_pr.py              # compare against upstream/main (or main)
    python tools/check_pr.py --base main

Exit code 0 means "ready for human review". Don't edit this file in your PR (that's a check too).
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TYPES = "fix|feat|docs|test|refactor|chore"
BRANCH_RE = re.compile(rf"^({TYPES})/[a-z0-9][a-z0-9._-]*$")
SUBJECT_RE = re.compile(rf"^({TYPES})(\([a-z0-9-]+\))?!?: [a-z0-9`].{{2,}}$")
ALLOWED = ("textkit/", "tests/", "README.md", "CHANGELOG.md", "docs/")
DEBUG_RE = re.compile(r"^\+(?!\+\+).*\b(print\(|breakpoint\(\)|pdb\.set_trace|import pdb)")
MAX_DIFF_LINES = 300


def git(*args, check=True):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def run_tests(cwd):
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=cwd, capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr)[-1500:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base")
    args = parser.parse_args()
    base = args.base or ("upstream/main" if git("rev-parse", "--verify", "-q", "upstream/main", check=False) else "main")
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    results = []

    def check(ok, title, advice=""):
        results.append((ok, title, advice))

    check(branch not in ("main", "master", "HEAD"), f"working on a topic branch (current: {branch})",
          "Never commit to main. `git switch -c fix/short-name` and move your commits there.")
    check(bool(BRANCH_RE.match(branch)), "branch name follows <type>/<short-name>",
          f"Rename it: `git branch -m <type>/<short-name>` with type in {TYPES.replace('|', ', ')}.")
    check(git("status", "--porcelain") == "", "working tree is clean (everything committed)",
          "Commit or stash your changes; reviewers only see what's committed and pushed.")
    up_to_date = subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"]).returncode == 0
    check(up_to_date, f"branch is up to date with {base}",
          f"Upstream has moved. `git fetch upstream && git rebase {base}`, resolve conflicts, re-run tests.")

    commits = [c for c in git("log", "--format=%H%x1f%s%x1f%b%x1e", f"{base}..HEAD").split("\x1e") if c.strip()]
    check(bool(commits), f"branch has commits on top of {base}", "Make your change and commit it.")
    bad = []
    types = set()
    for c in commits:
        sha, subject, _body = (c.strip().split("\x1f") + ["", ""])[:3]
        m = SUBJECT_RE.match(subject)
        if m:
            types.add(m.group(1))
        if not m or len(subject) > 72 or subject.endswith(".") or "wip" in subject.lower():
            bad.append(f"{sha[:8]} {subject!r}")
    check(not bad, "commit messages follow Conventional Commits (CONTRIBUTING.md)",
          "Reword with `git rebase -i " + base + "` (reword) or `git commit --amend` for the last commit: " + "; ".join(bad))
    merges = git("rev-list", "--merges", f"{base}..HEAD")
    check(merges == "", "no merge commits in the branch", f"Rebase instead of merging {base} into your branch.")

    changed = [f for f in git("diff", "--name-only", f"{base}...HEAD").splitlines() if f]
    outside = [f for f in changed if not f.startswith(ALLOWED)]
    check(not outside, "diff only touches project files", "Remove unrelated changes: " + ", ".join(outside))
    src = [f for f in changed if f.startswith("textkit/")]
    tests = [f for f in changed if f.startswith("tests/")]
    check(not src or bool(tests), "code changes come with tests", "Add a test in tests/ that covers your change.")
    if types & {"fix", "feat"}:
        diff = git("diff", f"{base}...HEAD", "--", "CHANGELOG.md")
        check("## [Unreleased]" in Path("CHANGELOG.md").read_text() and diff.count("\n+") > 0,
              "CHANGELOG.md has an entry under [Unreleased]", "Add a line like `- Fixed ... (#N)` under ## [Unreleased].")
    diff_all = git("diff", f"{base}...HEAD")
    debug = [line for line in diff_all.splitlines() if DEBUG_RE.search(line)]
    check(not debug, "no debugging leftovers (print/breakpoint/pdb)", "Remove: " + " | ".join(d[:60] for d in debug[:3]))
    size = sum(1 for line in diff_all.splitlines() if line[:1] in "+-" and line[:3] not in ("+++", "---"))
    check(size <= MAX_DIFF_LINES, f"focused change ({size} changed lines)", "Split it into smaller pull requests.")

    ok, out = run_tests(".")
    check(ok, "test suite passes", out)
    if "fix" in types and ok:
        # A regression test must FAIL on the base without the fix, or it doesn't prove anything.
        tmp = Path(tempfile.mkdtemp())
        try:
            archive = subprocess.run(["git", "archive", base, "textkit"], capture_output=True, check=True).stdout
            subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
            shutil.copytree("tests", tmp / "tests")
            red, _ = run_tests(tmp)
            check(not red, "new tests fail on the base without your fix (proven red)",
                  "Your tests also pass on main, so they don't demonstrate the bug. Write a test that reproduces it.")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    width = max(len(t) for _, t, _ in results)
    print(f"Maintainer bot review of {branch} against {base}\n")
    for ok, title, advice in results:
        print(f"{'✅' if ok else '❌'} {title.ljust(width)}")
        if not ok and advice:
            print("     " + advice.replace("\n", "\n     "))
    failed = sum(not ok for ok, _, _ in results)
    print("\n" + ("Looks good! Push to your fork and open the PR with a clear description." if not failed
                  else f"{failed} issue(s) to fix before a maintainer will review this."))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
'''

PR_TEMPLATE = """## What does this PR do?

## Related issue

Fixes #

## How was it tested?

## Checklist
- [ ] Read CONTRIBUTING.md
- [ ] Conventional commit messages
- [ ] Tests added (regression test fails on main without the fix)
- [ ] CHANGELOG.md updated (fixes and features)
- [ ] `python tools/check_pr.py` passes
"""


def _init_text(names: list[str], version: str) -> str:
    return INIT.format(names=", ".join(names), version=version, all=", ".join(f'"{n}"' for n in names))


# (message, files to write) applied cumulatively; a "tag" key tags that commit.
def _history() -> list[dict]:
    core2 = CORE_V1 + WORD_COUNT
    core4 = core2 + TRUNCATE_GOOD
    core7 = core2 + TRUNCATE_REGRESSED
    core9 = SLUGIFY_SEP + WORD_COUNT + TRUNCATE_REGRESSED
    t1 = TESTS_V1
    t2 = t1.replace("from textkit.core import slugify", "from textkit.core import slugify, word_count") + TESTS_WC
    t3 = t2.replace('"hello-world")\n', '"hello-world")\n' + TESTS_SLUG_PUNCT, 1)
    t4 = t3.replace("slugify, word_count", "slugify, truncate, word_count") + TESTS_TRUNCATE
    t9 = t4.replace(TESTS_SLUG_PUNCT, TESTS_SLUG_PUNCT + TESTS_SEP)
    t10 = t9 + TESTS_WC_EDGE
    return [
        {"msg": "chore: initial project skeleton", "files": {
            "README.md": README_V1, "CONTRIBUTING.md": CONTRIBUTING_V1, "CHANGELOG.md": CHANGELOG_V1,
            "LICENSE": "MIT License\n\nCopyright (c) 2026 textkit contributors\n",
            ".gitignore": "__pycache__/\n*.pyc\n.venv/\n",
            "textkit/__init__.py": _init_text(["slugify"], "0.1.0"), "textkit/core.py": CORE_V1,
            "tests/__init__.py": "", "tests/test_core.py": t1}},
        {"msg": "feat(core): add word_count", "files": {"textkit/core.py": core2, "tests/test_core.py": t2,
                                                         "textkit/__init__.py": _init_text(["slugify", "word_count"], "0.1.0")}},
        {"msg": "test(core): cover punctuation in slugify", "files": {"tests/test_core.py": t3}},
        {"msg": "feat(core): add truncate with a custom suffix", "files": {
            "textkit/core.py": core4, "tests/test_core.py": t4,
            "textkit/__init__.py": _init_text(["slugify", "truncate", "word_count"], "0.1.0")}, "author": CONTRIBUTOR},
        {"msg": "docs: add usage examples to the README", "files": {"README.md": README_V1 + README_USAGE}},
        {"msg": "chore(release): 0.2.0", "tag": "v0.2.0", "files": {
            "textkit/__init__.py": _init_text(["slugify", "truncate", "word_count"], "0.2.0"),
            "CHANGELOG.md": CHANGELOG_V1 + "\n## [0.2.0]\n- Added `truncate` and `word_count`.\n"}},
        {"msg": "refactor(core): simplify truncate", "files": {"textkit/core.py": core7}, "author": CONTRIBUTOR},
        {"msg": "docs(contributing): describe the commit message format", "files": {"CONTRIBUTING.md": CONTRIBUTING_V1 + CONTRIBUTING_COMMITS}},
        {"msg": "feat(core): allow a custom separator in slugify", "files": {"textkit/core.py": core9, "tests/test_core.py": t9}},
        {"msg": "test(core): add word_count edge cases", "files": {"tests/test_core.py": t10}, "author": CONTRIBUTOR},
        {"msg": "chore(tools): add the maintainer bot", "files": {"tools/check_pr.py": CHECK_PR, ".github/PULL_REQUEST_TEMPLATE.md": PR_TEMPLATE}},
        {"msg": "chore(release): 0.3.0", "tag": "v0.3.0", "files": {
            "textkit/__init__.py": _init_text(["slugify", "truncate", "word_count"], "0.3.0"),
            "CHANGELOG.md": CHANGELOG_V1 + "\n## [0.3.0]\n- `slugify` accepts a custom separator.\n\n## [0.2.0]\n- Added `truncate` and `word_count`.\n"}},
        {"msg": "docs: list open issues", "files": {"ISSUES.md": ISSUES}},
    ]


def _git(cwd: Path, *args: str, env: dict | None = None) -> str:
    full_env = {**os.environ, **(env or {})}
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=full_env)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def _commit_all(repo: Path, message: str, author: dict, when: str) -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message, env={**author, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when})


def init(path: Path) -> str:
    path = path.expanduser().resolve()
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} is not empty. Pick a new directory.")
    path.mkdir(parents=True, exist_ok=True)
    upstream, fork, clone = path / "upstream.git", path / "fork.git", path / "textkit"

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "textkit"
        work.mkdir()
        _git(work, "init", "-q", "-b", "main")
        for i, step in enumerate(_history()):
            for rel, content in step["files"].items():
                f = work / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(content)
            _commit_all(work, step["msg"], step.get("author", MAINTAINER), f"2026-0{1 + i // 4}-{10 + i:02d}T10:00:00Z")
            if "tag" in step:
                _git(work, "tag", "-a", step["tag"], "-m", f"textkit {step['tag']}", env=MAINTAINER)
        _git(path, "clone", "-q", "--bare", str(work), str(upstream))
    _git(path, "clone", "-q", "--bare", str(upstream), str(fork))  # "Fork" on GitHub
    _git(path, "clone", "-q", str(fork), str(clone))  # your local clone of your fork
    _git(clone, "remote", "add", "upstream", str(upstream))
    _git(clone, "fetch", "-q", "upstream", "--tags")
    _git(clone, "branch", "-q", "--set-upstream-to=upstream/main", "main")
    if not subprocess.run(["git", "config", "user.name"], cwd=clone, capture_output=True, text=True).stdout.strip():
        _git(clone, "config", "user.name", "Lab Student")
        _git(clone, "config", "user.email", "student@textkit.invalid")
    return f"""Practice lab ready in {path}

  upstream.git   the project (maintainers)      remote: upstream
  fork.git       your fork                      remote: origin
  textkit/       your working clone

Start here:
  cd {clone}
  cat ISSUES.md CONTRIBUTING.md
  git log --oneline --graph --decorate
  python -m unittest discover -s tests -t .

When your branch is ready:   python tools/check_pr.py
Simulate upstream moving on:  hermes-lite lab advance {path}
Full walkthrough: docs/35-contribution-lab.md"""


ADVANCE_CORE_DOC = '"""Core text utilities.\n\nAll functions take and return plain ``str`` values and never mutate their input.\n"""'


def advance(path: Path) -> str:
    """Another contributor's PR gets merged upstream, touching the same files you probably touched."""
    path = path.expanduser().resolve()
    upstream = path / "upstream.git"
    if not upstream.exists():
        raise SystemExit(f"No lab at {path}. Run: hermes-lite lab init {path}")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "w"
        _git(Path(tmp), "clone", "-q", str(upstream), str(work))
        if "Keep a consistent" in (work / "CHANGELOG.md").read_text():
            return "Upstream already advanced once. Rebase onto upstream/main if you haven't."
        core = work / "textkit" / "core.py"
        core.write_text(core.read_text().replace('"""Core text utilities."""', ADVANCE_CORE_DOC, 1))
        changelog = work / "CHANGELOG.md"
        changelog.write_text(changelog.read_text().replace(
            "## [Unreleased]\n", "## [Unreleased]\n- Documented that all functions are pure. Keep a consistent style (#5)\n", 1))
        _commit_all(work, "docs(core): document that functions are pure", CONTRIBUTOR, "2026-11-20T09:00:00Z")
        _git(work, "push", "-q", "origin", "main")
    return """Upstream moved: a contributor's PR was merged into upstream/main.
It edits textkit/core.py and the [Unreleased] section of CHANGELOG.md, so your branch probably conflicts.

  git fetch upstream
  git rebase upstream/main          # resolve conflicts, `git add <file>`, `git rebase --continue`
  python -m unittest discover -s tests -t .
  python tools/check_pr.py
  git push --force-with-lease origin <your-branch>   # rewriting YOUR branch's history is fine; never main's"""
