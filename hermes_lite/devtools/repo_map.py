"""Repo map (lesson 29): a structural summary of an unfamiliar codebase.

The first hour in a new repository decides whether you'll contribute or
give up. Instead of opening files at random, get the *shape*:

  * size by language and top-level directory (where does the code live?)
  * entry points: console scripts, ``__main__`` modules, ``if __name__ == "__main__"``
  * for each Python module: its classes and functions with signatures and
    the first line of their docstrings (what does this file offer?)
  * the internal import graph: which modules everything depends on (the
    "core") and which depend on nothing (leaves, often the easiest place to
    start contributing)
  * where the tests are, and the contributor docs to read first

Aider popularised giving coding agents a "repo map" like this; it's equally
useful for humans. Run it on any repo:

    uv run hermes-lite repomap /path/to/repo            # overview
    uv run hermes-lite repomap /path/to/repo --symbols   # plus every module's API

Python is parsed with ``ast`` (exact). Other languages get a light regex pass
for function/class declarations, enough to orient yourself.
"""

from __future__ import annotations

import ast
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", "target", ".mypy_cache",
             ".pytest_cache", ".ruff_cache", ".tox", ".next", "vendor", "site-packages"}
LANGUAGES = {
    ".py": "Python", ".ts": "TypeScript", ".tsx": "TypeScript", ".js": "JavaScript", ".jsx": "JavaScript",
    ".mjs": "JavaScript", ".go": "Go", ".rs": "Rust", ".java": "Java", ".kt": "Kotlin", ".rb": "Ruby",
    ".c": "C", ".h": "C", ".cpp": "C++", ".cc": "C++", ".hpp": "C++", ".cs": "C#", ".swift": "Swift",
    ".php": "PHP", ".sh": "Shell", ".md": "Markdown", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML",
}
CONTRIBUTOR_DOCS = ["README.md", "CONTRIBUTING.md", "AGENTS.md", "CLAUDE.md", "ARCHITECTURE.md", "DEVELOPMENT.md",
                    "HACKING.md", "SECURITY.md", "CODE_OF_CONDUCT.md", "docs/CONTRIBUTING.md", ".github/CONTRIBUTING.md",
                    ".github/PULL_REQUEST_TEMPLATE.md", "justfile", "Makefile", "tox.ini", "noxfile.py"]
OTHER_DECL = re.compile(
    r"^\s*(?:export\s+)?(?:pub\s+)?(?:async\s+)?(?:function|func|fn|class|interface|struct|trait|impl|def|type)\s+([A-Za-z_][\w]*)",
    re.MULTILINE,
)


@dataclass
class Symbol:
    kind: str  # class | def | method
    name: str
    signature: str
    doc: str
    line: int


@dataclass
class Module:
    path: str
    name: str  # dotted import name
    lines: int
    doc: str = ""
    symbols: list[Symbol] = field(default_factory=list)
    imports: set[str] = field(default_factory=set)
    is_test: bool = False
    has_main: bool = False


@dataclass
class RepoMap:
    root: Path
    languages: Counter
    dirs: Counter
    modules: dict[str, Module]
    entry_points: list[str]
    contributor_docs: list[str]
    other_symbols: dict[str, list[str]]

    # ---- analysis on the import graph ------------------------------------------------
    def internal_imports(self) -> dict[str, set[str]]:
        names = set(self.modules)
        graph: dict[str, set[str]] = {}
        for mod in self.modules.values():
            deps = set()
            for imp in mod.imports:
                # "pkg.sub.thing" may name a module or a symbol in one: walk up to the longest module match.
                parts = imp.split(".")
                for i in range(len(parts), 0, -1):
                    cand = ".".join(parts[:i])
                    if cand in names and cand != mod.name:
                        deps.add(cand)
                        break
            graph[mod.name] = deps
        return graph

    def most_depended_on(self, n: int = 10) -> list[tuple[str, int]]:
        counts: Counter = Counter()
        for mod, deps in self.internal_imports().items():
            if not self.modules[mod].is_test:
                counts.update(deps)
        return counts.most_common(n)

    def leaves(self) -> list[str]:
        """Non-test modules that import no other internal module: self-contained starting points."""
        graph = self.internal_imports()
        return sorted(m for m, deps in graph.items() if not deps and not self.modules[m].is_test and not m.endswith("__init__"))

    def render(self, symbols: bool = False, max_modules: int = 400) -> str:
        out = [f"# Repo map: {self.root.name}", ""]
        total = sum(self.languages.values())
        out.append("## Languages (files)")
        out.append(", ".join(f"{lang} {n}" for lang, n in self.languages.most_common(8)) + f"  (total {total})")
        out.append("")
        out.append("## Top-level directories (files)")
        out.append(", ".join(f"{d}/ {n}" for d, n in self.dirs.most_common(12)))
        out.append("")
        if self.contributor_docs:
            out.append("## Read these first")
            out.extend(f"- {d}" for d in self.contributor_docs)
            out.append("")
        if self.entry_points:
            out.append("## Entry points")
            out.extend(f"- {e}" for e in self.entry_points[:20])
            out.append("")
        tests = [m for m in self.modules.values() if m.is_test]
        if self.modules:
            out.append(f"## Python: {len(self.modules) - len(tests)} modules, {len(tests)} test modules")
            core = self.most_depended_on()
            if core:
                out.append("Most imported internally (the core, read these to understand the rest):")
                out.extend(f"- {name} ({n} importers)" for name, n in core)
            leaves = self.leaves()
            if leaves:
                out.append(f"Self-contained modules (no internal imports; good first places to work): {', '.join(leaves[:15])}")
            out.append("")
        if symbols:
            out.append("## Modules")
            for mod in sorted(self.modules.values(), key=lambda m: m.path)[:max_modules]:
                if mod.is_test:
                    continue
                head = f"### {mod.path}  ({mod.lines} lines)"
                out.append(head + (f": {mod.doc}" if mod.doc else ""))
                for s in mod.symbols:
                    indent = "    " if s.kind == "method" else "  "
                    out.append(f"{indent}{s.signature}" + (f"  # {s.doc}" if s.doc else ""))
            for path, names in sorted(self.other_symbols.items())[:max_modules]:
                out.append(f"### {path}: {', '.join(names[:20])}")
        return "\n".join(out)


def _first_line(doc: str | None) -> str:
    return (doc or "").strip().splitlines()[0][:100] if doc and doc.strip() else ""


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    try:
        args = ast.unparse(node.args)
    except Exception:  # noqa: BLE001 - unparse can fail on exotic syntax; degrade gracefully
        args = "..."
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {node.name}({args}){ret}"


def parse_python(path: Path, rel: str, package_root: Path) -> Module | None:
    try:
        text = path.read_text(errors="replace")
        tree = ast.parse(text)
    except (SyntaxError, ValueError, OSError):
        return None
    dotted = ".".join(Path(rel).with_suffix("").relative_to(package_root).parts) if package_root != Path(".") else ".".join(Path(rel).with_suffix("").parts)
    mod = Module(path=rel, name=dotted, lines=text.count("\n") + 1, doc=_first_line(ast.get_docstring(tree)))
    mod.is_test = "/tests/" in f"/{rel}" or Path(rel).name.startswith("test_") or Path(rel).name.endswith("_test.py")
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            mod.symbols.append(Symbol("class", node.name, f"class {node.name}", _first_line(ast.get_docstring(node)), node.lineno))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not item.name.startswith("_") or item.name == "__init__"):
                    mod.symbols.append(Symbol("method", item.name, _signature(item), _first_line(ast.get_docstring(item)), item.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mod.symbols.append(Symbol("def", node.name, _signature(node), _first_line(ast.get_docstring(node)), node.lineno))
        elif isinstance(node, ast.If) and "__name__" in ast.unparse(node.test) and "__main__" in ast.unparse(node.test):
            mod.has_main = True
    for any_node in ast.walk(tree):
        if isinstance(any_node, ast.Import):
            mod.imports.update(a.name for a in any_node.names)
        elif isinstance(any_node, ast.ImportFrom):
            node = any_node
            if node.level:  # relative import: resolve against this module's package
                base = dotted.split(".")[: -node.level] if node.level <= len(dotted.split(".")) else []
                prefix = ".".join(base + ([node.module] if node.module else []))
            else:
                prefix = node.module or ""
            mod.imports.add(prefix)
            mod.imports.update(f"{prefix}.{a.name}" for a in node.names if prefix)
    return mod


def _console_scripts(root: Path) -> list[str]:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return []
    try:
        import tomllib

        data = tomllib.loads(pyproject.read_text())
    except Exception:  # noqa: BLE001
        return []
    scripts = data.get("project", {}).get("scripts", {}) or {}
    return [f"console script `{name}` -> {target}" for name, target in scripts.items()]


def build_repo_map(root: Path, max_files: int = 20_000) -> RepoMap:
    root = root.resolve()
    languages: Counter = Counter()
    dirs: Counter = Counter()
    modules: dict[str, Module] = {}
    other: dict[str, list[str]] = defaultdict(list)
    # Python import names are relative to the directory holding the top-level packages ("src/" layouts).
    package_root = Path("src") if (root / "src").is_dir() and not (root / "src" / "__init__.py").exists() else Path(".")
    seen = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath) / name
            rel = str(path.relative_to(root))
            lang = LANGUAGES.get(path.suffix.lower())
            if lang is None:
                continue
            seen += 1
            if seen > max_files:
                break
            languages[lang] += 1
            top = rel.split(os.sep)[0] if os.sep in rel else "(root)"
            dirs[top] += 1
            if path.suffix == ".py":
                try:
                    in_pkg_root = Path(rel).is_relative_to(package_root)
                except ValueError:
                    in_pkg_root = False
                mod = parse_python(path, rel, package_root if in_pkg_root else Path("."))
                if mod:
                    modules[mod.name] = mod
            elif lang not in ("Markdown", "YAML", "TOML", "Shell") and path.stat().st_size < 500_000:
                names = OTHER_DECL.findall(path.read_text(errors="replace"))
                if names:
                    other[rel] = list(dict.fromkeys(names))
    entry_points = _console_scripts(root)
    entry_points += [f"`python -m {m.name.removesuffix('.__main__')}` ({m.path})" for m in modules.values() if m.name.endswith("__main__")]
    entry_points += [f"script: {m.path}" for m in modules.values() if m.has_main and not m.is_test]
    docs = [d for d in CONTRIBUTOR_DOCS if (root / d).exists()]
    return RepoMap(root, languages, dirs, modules, entry_points, docs, dict(other))
