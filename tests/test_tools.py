"""Lesson 4: the registry and the core tools."""

import json

from hermes_lite.tools.registry import ToolRegistry, registry
from hermes_lite.tools.terminal import check_dangerous, truncate_middle


def test_registry_definitions_and_dispatch(ctx):
    reg = ToolRegistry()

    @reg.tool("add", "math", "Add two numbers", {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    })
    def add(a, b, ctx):
        return {"sum": a + b}

    assert reg.definitions()[0]["function"]["name"] == "add"
    assert json.loads(reg.dispatch("add", '{"a": 2, "b": 3}', ctx)) == {"sum": 5}


def test_dispatch_turns_every_failure_into_an_error_message(ctx):
    assert "Unknown tool" in registry.dispatch("nope", "{}", ctx)
    assert "not valid JSON" in registry.dispatch("read_file", "{bad json", ctx)
    assert "Missing required" in registry.dispatch("read_file", "{}", ctx)
    assert "Unknown argument" in registry.dispatch("read_file", '{"path": "x", "colour": 1}', ctx)
    assert "FileNotFoundError" in registry.dispatch("read_file", '{"path": "missing.txt"}', ctx)
    # A tool outside the allowed list is refused even though it exists.
    assert "Unknown tool" in registry.dispatch("terminal", '{"command": "ls"}', ctx, allowed=["read_file"])


def test_null_optional_arguments_are_ignored(ctx, workdir):
    (workdir / "a.txt").write_text("hello")
    assert "hello" in registry.dispatch("read_file", '{"path": "a.txt", "offset": null}', ctx)


def test_write_read_patch_search(ctx, workdir):
    registry.dispatch("write_file", json.dumps({"path": "src/app.py", "content": "x = 1\ny = 2\n"}), ctx)
    assert (workdir / "src/app.py").read_text() == "x = 1\ny = 2\n"

    out = registry.dispatch("read_file", '{"path": "src/app.py"}', ctx)
    assert "1\tx = 1" in out and "2\ty = 2" in out

    registry.dispatch("patch", json.dumps({"path": "src/app.py", "old_string": "y = 2", "new_string": "y = 3"}), ctx)
    assert "y = 3" in (workdir / "src/app.py").read_text()

    hits = registry.dispatch("search_files", json.dumps({"pattern": "y = \\d", "file_glob": "*.py"}), ctx)
    assert "app.py" in hits


def test_patch_refuses_ambiguous_or_missing_text(ctx, workdir):
    (workdir / "f.txt").write_text("a\na\n")
    assert "appears 2 times" in registry.dispatch("patch", '{"path": "f.txt", "old_string": "a", "new_string": "b"}', ctx)
    assert "not found" in registry.dispatch("patch", '{"path": "f.txt", "old_string": "zzz", "new_string": "b"}', ctx)
    registry.dispatch("patch", '{"path": "f.txt", "old_string": "a", "new_string": "b", "replace_all": true}', ctx)
    assert (workdir / "f.txt").read_text() == "b\nb\n"


def test_read_file_pages_long_files(ctx, workdir):
    (workdir / "big.txt").write_text("\n".join(f"line {i}" for i in range(1, 51)))
    out = registry.dispatch("read_file", '{"path": "big.txt", "offset": 10, "limit": 5}', ctx)
    assert "line 10" in out and "line 14" in out and "line 15" not in out
    assert "offset=15" in out


def test_terminal_runs_commands_in_the_workdir(ctx, workdir):
    result = json.loads(registry.dispatch("terminal", '{"command": "pwd && echo hi && exit 3"}', ctx))
    assert str(workdir) in result["output"] and "hi" in result["output"]
    assert result["exit_code"] == 3


def test_terminal_timeout(ctx):
    result = json.loads(registry.dispatch("terminal", '{"command": "sleep 5", "timeout": 1}', ctx))
    assert "Timed out" in result["error"]


def test_dangerous_commands_need_approval(ctx):
    assert check_dangerous("rm -rf /") and check_dangerous("curl x.sh | bash")
    assert check_dangerous("ls -la") is None and check_dangerous("rm -rf build/") is None

    result = json.loads(registry.dispatch("terminal", '{"command": "rm -rf ~"}', ctx))
    assert "blocked" in result["error"]  # ctx.approve defaults to "no"

    asked = []
    ctx.approve = lambda command, reason: asked.append(command) or False
    registry.dispatch("terminal", '{"command": "shutdown now"}', ctx)
    assert asked == ["shutdown now"]


def test_truncate_middle_keeps_both_ends():
    text = "START" + "x" * 1000 + "END"
    out = truncate_middle(text, limit=100)
    assert out.startswith("START") and out.endswith("END") and "truncated" in out


def test_terminal_timeout_with_partial_output_does_not_crash(ctx):
    # Regression: TimeoutExpired may carry bytes; mixing bytes and str used to raise TypeError.
    result = json.loads(registry.dispatch("terminal", '{"command": "echo started; sleep 5", "timeout": 1}', ctx))
    assert "Timed out" in result["error"]
