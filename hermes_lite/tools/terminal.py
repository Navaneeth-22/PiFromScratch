"""The terminal tool (lesson 4).

One tool that runs shell commands gives the agent git, tests, package managers,
curl, ls, grep... everything a developer uses. It is the most powerful tool
and the most dangerous one, so Hermes checks each command against a list of
dangerous patterns and asks the user before running a match. We do the same.

Pattern matching is a seatbelt, not a sandbox: a determined command can get
around it. For real isolation, set HERMES_SANDBOX=docker or bwrap and the same
command runs inside a container or namespace sandbox (sandbox.py, lesson 71).
"""

from __future__ import annotations

import re
import subprocess

from hermes_lite.tools.registry import ToolContext, registry

MAX_OUTPUT_CHARS = 30_000

# (regex, reason). Checked before every command.
DANGEROUS_PATTERNS: list[tuple[str, str]] = [
    (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(/|~|\$HOME|\*)(\s|$)", "recursive delete of a top-level path"),
    (r"\bmkfs(\.\w+)?\b", "formats a filesystem"),
    (r"\bdd\b.*\bof=/dev/", "writes raw bytes to a device"),
    (r":\(\)\s*\{\s*:\|:&\s*\};:", "fork bomb"),
    (r"\b(shutdown|reboot|halt|poweroff)\b", "shuts down the machine"),
    (r"\bchmod\s+-R\s+777\s+/", "makes the whole system world-writable"),
    (r"(curl|wget)[^|]*\|\s*(sudo\s+)?(ba|z)?sh\b", "pipes a download straight into a shell"),
    (r"\bgit\s+push\b.*(--force|-f)\b", "force-pushes git history"),
    (r">\s*/dev/sd[a-z]", "overwrites a disk"),
]


def check_dangerous(command: str) -> str | None:
    for pattern, reason in DANGEROUS_PATTERNS:
        if re.search(pattern, command):
            return reason
    return None


def truncate_middle(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the start AND the end: commands print what they did first and the
    errors or summary last."""
    if len(text) <= limit:
        return text
    half = limit // 2
    cut = len(text) - limit
    return f"{text[:half]}\n\n…[{cut} characters truncated]…\n\n{text[-half:]}"


@registry.tool(
    "terminal",
    "terminal",
    "Run a shell command in the working directory and return its combined stdout/stderr and exit "
    "code. Use it for git, running tests, installing packages, listing files and so on. Commands "
    "run non-interactively; pass flags like -y. Default timeout is 180 seconds.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to run"},
            "timeout": {"type": "integer", "description": "Seconds before the command is killed (default 180)"},
        },
        "required": ["command"],
    },
)
def terminal(command: str, ctx: ToolContext, timeout: int = 180) -> dict:
    reason = check_dangerous(command)
    if reason and not ctx.approve(command, reason):
        return {
            "error": f"Command blocked: it {reason}. The user did not approve it.",
            "hint": "Find a safer way, or ask the user to run it themselves.",
        }
    argv = ["bash", "-c", command]
    if ctx.config is not None and ctx.config.sandbox != "local":
        from hermes_lite.sandbox import backend_for

        argv = backend_for(ctx.config.sandbox, ctx.cwd).argv(command)
    try:
        proc = subprocess.run(
            argv,
            cwd=ctx.cwd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,  # never hang waiting for input
        )
    except subprocess.TimeoutExpired as exc:
        # TimeoutExpired can carry bytes even with text=True, and stdout/stderr may differ in type,
        # so decode each part on its own (concatenating bytes + str would raise TypeError).
        partial = "".join(p.decode(errors="replace") if isinstance(p, bytes) else p for p in (exc.stdout, exc.stderr) if p)
        return {"exit_code": None, "output": truncate_middle(partial), "error": f"Timed out after {timeout}s"}
    output = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "")
    return {"exit_code": proc.returncode, "output": truncate_middle(output.strip()) or "(no output)"}
