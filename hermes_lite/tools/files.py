"""File tools (lesson 4): read_file, write_file, patch, search_files.

Same names and shapes as Hermes's file tools. Two design rules carry most of
the weight:

* Big outputs are cut down, so one huge file can't fill the context window.
* ``patch`` replaces an exact string that must appear exactly once. When it
  doesn't, the tool refuses with a clear error and the model retries with
  more surrounding text. That makes edits predictable.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path

from hermes_lite.tools.registry import ToolContext, registry

MAX_READ_LINES = 2000
MAX_LINE_CHARS = 2000
MAX_SEARCH_RESULTS = 100
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", "dist", "build"}


def resolve(path: str, ctx: ToolContext) -> Path:
    """Relative paths are relative to the agent's working directory."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else (ctx.cwd / p)


@registry.tool(
    "read_file",
    "file",
    "Read a text file. Returns lines prefixed with their line numbers. Reads up to "
    f"{MAX_READ_LINES} lines; use offset and limit to page through bigger files.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path (absolute, or relative to the working directory)"},
            "offset": {"type": "integer", "description": "1-based line to start from (default 1)"},
            "limit": {"type": "integer", "description": f"Max lines to return (default {MAX_READ_LINES})"},
        },
        "required": ["path"],
    },
)
def read_file(path: str, ctx: ToolContext, offset: int = 1, limit: int = MAX_READ_LINES) -> str:
    file = resolve(path, ctx)
    if not file.is_file():
        raise FileNotFoundError(f"No such file: {file}")
    lines = file.read_text(errors="replace").splitlines()
    start = max(1, int(offset))
    end = min(len(lines), start - 1 + max(1, int(limit)))
    out = []
    for n in range(start, end + 1):
        line = lines[n - 1]
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS] + " …[line truncated]"
        out.append(f"{n:>6}\t{line}")
    if end < len(lines):
        out.append(f"\n[showing lines {start}-{end} of {len(lines)}; call again with offset={end + 1} for more]")
    return "\n".join(out) if out else "(empty file)"


@registry.tool(
    "write_file",
    "file",
    "Create or overwrite a file with the given content. Parent directories are created automatically. "
    "Prefer patch for small changes to existing files.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path"},
            "content": {"type": "string", "description": "Full file content"},
        },
        "required": ["path", "content"],
    },
)
def write_file(path: str, content: str, ctx: ToolContext) -> str:
    file = resolve(path, ctx)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)
    return f"Wrote {len(content)} characters ({content.count(chr(10)) + 1} lines) to {file}"


@registry.tool(
    "patch",
    "file",
    "Edit a file by replacing an exact string. old_string must match the file exactly (including "
    "whitespace and indentation) and must be unique unless replace_all is true. Read the file first.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path"},
            "old_string": {"type": "string", "description": "Exact text to replace"},
            "new_string": {"type": "string", "description": "Replacement text"},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)"},
        },
        "required": ["path", "old_string", "new_string"],
    },
)
def patch(path: str, old_string: str, new_string: str, ctx: ToolContext, replace_all: bool = False) -> str:
    file = resolve(path, ctx)
    if not file.is_file():
        raise FileNotFoundError(f"No such file: {file}")
    if old_string == new_string:
        raise ValueError("old_string and new_string are identical; nothing to change")
    text = file.read_text()
    count = text.count(old_string)
    if count == 0:
        raise ValueError("old_string was not found. Read the file again and copy the text exactly.")
    if count > 1 and not replace_all:
        raise ValueError(f"old_string appears {count} times. Add surrounding lines to make it unique, or set replace_all.")
    file.write_text(text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1))
    return f"Patched {file} ({count if replace_all else 1} replacement(s))"


@registry.tool(
    "search_files",
    "file",
    "Search file contents with a regular expression (like grep -rn). Returns matching lines as "
    "path:line: text. Use file_glob to narrow by file name, e.g. '*.py'.",
    {
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression to search for"},
            "path": {"type": "string", "description": "Directory to search (default: working directory)"},
            "file_glob": {"type": "string", "description": "Only search files matching this glob, e.g. '*.py'"},
        },
        "required": ["pattern"],
    },
)
def search_files(pattern: str, ctx: ToolContext, path: str = ".", file_glob: str | None = None) -> str:
    root = resolve(path, ctx)
    if shutil.which("rg"):  # ripgrep is much faster and respects .gitignore
        cmd = ["rg", "--line-number", "--no-heading", "--color=never", "-m", "20", pattern, str(root)]
        if file_glob:
            cmd[1:1] = ["--glob", file_glob]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        lines = proc.stdout.splitlines()
    else:
        regex = re.compile(pattern)
        lines = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                if file_glob and not fnmatch.fnmatch(name, file_glob):
                    continue
                fp = Path(dirpath) / name
                try:
                    for n, line in enumerate(fp.read_text(errors="strict").splitlines(), 1):
                        if regex.search(line):
                            lines.append(f"{fp}:{n}:{line}")
                except (UnicodeDecodeError, OSError):
                    continue  # binary or unreadable file
                if len(lines) > MAX_SEARCH_RESULTS:
                    break
    if not lines:
        return "No matches."
    extra = len(lines) - MAX_SEARCH_RESULTS
    shown = [ln[:300] for ln in lines[:MAX_SEARCH_RESULTS]]
    if extra > 0:
        shown.append(f"[{extra} more matches not shown; narrow the pattern or path]")
    return "\n".join(shown)
