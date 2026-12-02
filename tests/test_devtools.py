"""Part 7: repo map and the contribution practice lab."""

import json
import subprocess
import sys

import pytest

from hermes_lite.devtools.repo_map import build_repo_map
from hermes_lite.tools.registry import ToolContext, registry


@pytest.fixture
def sample_repo(tmp_path):
    root = tmp_path / "proj"
    (root / "pkg" / "sub").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "web").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "pkg"\n[project.scripts]\npkg-cli = "pkg.cli:main"\n')
    (root / "CONTRIBUTING.md").write_text("# Contributing\n")
    (root / "pkg" / "__init__.py").write_text("")
    (root / "pkg" / "core.py").write_text('"""Core helpers."""\n\n\ndef helper(x: int) -> int:\n    """Double x."""\n    return 2 * x\n')
    (root / "pkg" / "cli.py").write_text(
        '"""Command line."""\nfrom pkg.core import helper\nfrom .sub import util\n\n\n'
        'class App:\n    """The app."""\n\n    def run(self, n: int = 1) -> None:\n        print(helper(n))\n\n\n'
        'def main():\n    App().run()\n\n\nif __name__ == "__main__":\n    main()\n'
    )
    (root / "pkg" / "sub" / "__init__.py").write_text("")
    (root / "pkg" / "sub" / "util.py").write_text("from pkg import core\n\nVALUE = core.helper(2)\n")
    (root / "tests" / "test_core.py").write_text("from pkg.core import helper\n\ndef test_helper():\n    assert helper(2) == 4\n")
    (root / "web" / "app.ts").write_text("export function render() {}\nexport class Widget {}\n")
    (root / "broken.py").write_text("def oops(:\n")  # unparseable files must not crash the map
    return root


def test_repo_map_finds_structure(sample_repo):
    m = build_repo_map(sample_repo)
    assert m.languages["Python"] == 7 and m.languages["TypeScript"] == 1
    assert "CONTRIBUTING.md" in m.contributor_docs
    assert any("pkg-cli" in e for e in m.entry_points) and any("pkg/cli.py" in e for e in m.entry_points)
    graph = m.internal_imports()
    assert graph["pkg.cli"] == {"pkg.core", "pkg.sub.util"}  # absolute and relative imports resolved
    assert m.most_depended_on()[0] == ("pkg.core", 2)  # tests don't count as importers
    assert "pkg.core" in m.leaves()
    assert m.modules["tests.test_core"].is_test
    assert m.other_symbols["web/app.ts"] == ["render", "Widget"]


def test_repo_map_render_with_symbols(sample_repo):
    text = build_repo_map(sample_repo).render(symbols=True)
    assert "def helper(x: int) -> int  # Double x." in text
    assert "    def run(self, n: int=1) -> None" in text
    assert "### web/app.ts: render, Widget" in text


def test_repo_map_tool(sample_repo):
    out = registry.dispatch("repo_map", json.dumps({"path": str(sample_repo)}), ToolContext())
    assert "pkg.core (2 importers)" in out


def test_repomap_cli_needs_no_api_key(sample_repo, monkeypatch):
    for var in ("GROQ_API_KEY", "HERMES_BASE_URL", "HERMES_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    r = subprocess.run([sys.executable, "-m", "hermes_lite.cli", "repomap", str(sample_repo)], capture_output=True, text=True)
    assert r.returncode == 0 and "Repo map: proj" in r.stdout


# ---- the contribution lab ----------------------------------------------------------------
from hermes_lite.devtools import oss_lab  # noqa: E402


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def bot(repo):
    r = subprocess.run([sys.executable, "tools/check_pr.py"], cwd=repo, capture_output=True, text=True)
    failed = [line[2:].split("  ")[0].strip() for line in r.stdout.splitlines() if line.startswith("❌")]
    return r.returncode, failed


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    oss_lab.init(root / "lab")
    return root / "lab"


@pytest.fixture
def clone(lab, tmp_path):
    """A fresh clone of the fork per test, wired like the lab's own clone."""
    repo = tmp_path / "textkit"
    git(tmp_path, "clone", "-q", str(lab / "fork.git"), str(repo))
    git(repo, "remote", "add", "upstream", str(lab / "upstream.git"))
    git(repo, "fetch", "-q", "upstream", "--tags")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    return repo


def write(repo, rel, old, new):
    p = repo / rel
    text = p.read_text()
    assert old in text, (rel, old)
    p.write_text(text.replace(old, new, 1))


def test_lab_topology_and_history(lab, clone):
    assert {p.name for p in lab.iterdir()} == {"upstream.git", "fork.git", "textkit"}
    assert git(lab / "textkit", "remote", "get-url", "upstream").endswith("upstream.git")
    assert {"v0.2.0", "v0.3.0"} <= set(git(clone, "tag").split())
    assert subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."], cwd=clone, capture_output=True).returncode == 0
    assert "#2 truncate cuts text that already fits" in (clone / "ISSUES.md").read_text()


def test_bisect_finds_the_planted_regression(clone):
    git(clone, "bisect", "start", "main", "v0.2.0")
    out = subprocess.run(
        ["git", "bisect", "run", sys.executable, "-c", "from textkit.core import truncate; assert truncate('hello', 5) == 'hello'"],
        cwd=clone, capture_output=True, text=True,
    ).stdout
    git(clone, "bisect", "reset")
    first_bad = out.split(" is the first bad commit")[0].split()[-1]
    assert git(clone, "log", "-1", "--format=%s", first_bad) == "refactor(core): simplify truncate"


def test_bot_rejects_a_sloppy_pr(clone):
    write(clone, "textkit/core.py", "    if len(text) < width:", "    print(text)\n    if len(text) <= width:")
    git(clone, "commit", "-qam", "Fixed bug.")
    code, failed = bot(clone)
    assert code == 1
    assert {"working on a topic branch (current: main)", "commit messages follow Conventional Commits (CONTRIBUTING.md)",
            "code changes come with tests", "no debugging leftovers (print/breakpoint/pdb)"} <= set(failed)


def make_good_fix(repo):
    git(repo, "switch", "-qc", "fix/truncate-exact-fit")
    write(repo, "textkit/core.py", "    if len(text) < width:", "    if len(text) <= width:")
    write(repo, "tests/test_core.py", "    def test_rejects_tiny_width(self):",
          "    def test_exact_fit(self):\n        self.assertEqual(truncate('hello', 5), 'hello')\n\n    def test_rejects_tiny_width(self):")
    write(repo, "CHANGELOG.md", "## [Unreleased]\n", "## [Unreleased]\n- Fixed truncate on exact fit (#2)\n")
    git(repo, "commit", "-qam", "fix(core): keep text that exactly fits in truncate", "-m", "Fixes #2")


def test_bot_accepts_a_good_pr(clone):
    make_good_fix(clone)
    assert bot(clone) == (0, [])


def test_bot_requires_regression_tests_to_fail_on_main(clone):
    git(clone, "switch", "-qc", "fix/truncate-exact-fit")
    write(clone, "textkit/core.py", "    if len(text) < width:", "    if len(text) <= width:")
    write(clone, "tests/test_core.py", "    def test_rejects_tiny_width(self):",  # a test that passes before AND after
          "    def test_long(self):\n        self.assertEqual(truncate('hello world', 5), 'hell…')\n\n    def test_rejects_tiny_width(self):")
    write(clone, "CHANGELOG.md", "## [Unreleased]\n", "## [Unreleased]\n- Fixed truncate (#2)\n")
    git(clone, "commit", "-qam", "fix(core): keep text that exactly fits in truncate")
    assert bot(clone)[1] == ["new tests fail on the base without your fix (proven red)"]


def test_advance_forces_a_rebase_with_a_changelog_conflict(clone, tmp_path):
    lab_copy = tmp_path / "labcopy"  # advance mutates upstream; work on a private copy of the lab
    oss_lab.init(lab_copy)
    repo = lab_copy / "textkit"
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.invalid")
    make_good_fix(repo)
    oss_lab.advance(lab_copy)
    git(repo, "fetch", "-q", "upstream")
    assert "branch is up to date with upstream/main" in bot(repo)[1]
    r = subprocess.run(["git", "rebase", "upstream/main"], cwd=repo, capture_output=True, text=True)
    assert r.returncode != 0 and git(repo, "diff", "--name-only", "--diff-filter=U") == "CHANGELOG.md"
    git(repo, "rebase", "--abort")
