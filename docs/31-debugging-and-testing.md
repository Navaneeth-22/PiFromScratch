# Lesson 31: Debugging and testing someone else's code

Most first contributions are bug fixes, and a bug fix is judged almost entirely by its **test**.
Hermes's rule is typical of serious projects: "1-2 invariant tests per fix, proven red on the
base": the test must fail on `main` and pass with your fix.

## The bug-fix procedure

```
1. Reproduce on unmodified main            (not on your branch, not on an old version)
2. Minimise the reproduction                (smallest input, fewest steps)
3. Write a failing test from it             (it must fail for the RIGHT reason)
4. Find the cause                           (not the symptom: name the exact line)
5. Fix the whole class                      (sibling code paths with the same mistake)
6. Test passes; full suite passes           (and the test fails again if you revert the fix)
7. Explain in the PR: cause, fix, how you verified
```

Steps 1 and 4 are where unwanted PRs come from. Hermes's rubric: "a fix that cannot point to the
line where the bug manifests has an unverified premise". A PR that adds a `try/except` around the
symptom without explaining the cause usually gets rejected.

## A worked example from this repo

While adding a type checker (lesson 32), mypy reported:

```
hermes_lite/tools/terminal.py:86: error: Unsupported operand types for + ("bytes" and "str")
```

1. **Reproduce:** `subprocess.TimeoutExpired` carries `stdout` as **bytes** even with
   `text=True`, while `stderr` can be `None`. So `(exc.stdout or "") + (exc.stderr or "")` is
   `bytes + str`, which raises `TypeError` on any command that prints something and then times out.
2. **Why didn't the tests catch it?** The existing timeout test ran `sleep 5`, which prints
   nothing: `b""` is falsy, so it became `"" + ""`. The test passed for the wrong reason.
3. **Failing test:** `echo started; sleep 5` with a 1-second timeout. Verified red on the old
   code (it crashed), green on the fix.
4. **Fix:** decode each part separately. Commit message explains the cause, not just "fix crash".

Lesson: a test that passes doesn't prove the code works. Check that it *can* fail.

## Writing tests the maintainers will accept

| Do | Don't |
|---|---|
| test behaviour through the public interface | assert on private internals, or read source files in tests |
| assert relationships ("every catalog model has a context length") | assert snapshots of data that's expected to change ("there are 8 models") |
| use `tmp_path`, `monkeypatch`, fixtures | write to the real home directory or depend on the machine |
| serve fakes on 127.0.0.1 (like `tests/fake_llm.py`) | make real network calls |
| inject clocks and sleeps (`TokenBucket(clock=..., sleep=...)`) | `time.sleep()` in tests, wall-clock assertions |
| one behaviour per test, a name that states it | 200-line tests checking everything |
| follow the project's test layout and runner | invent your own structure |

Hermes's `tests/AGENTS.md` bans "change-detector" tests and source-reading tests outright, and
redirects `HERMES_HOME` to a temp dir for every test. Its test servers run on 127.0.0.1, the same
approach as this repo's fake LLM.

### pytest toolkit

```python
@pytest.fixture
def home(tmp_path, monkeypatch):                 # isolated state for every test
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path

@pytest.mark.parametrize("text, expected", [("a  b", "a-b"), ("a & b", "a-b")])
def test_slugify_collapses_separators(text, expected):
    assert slugify(text) == expected

def test_rejects_bad_width():
    with pytest.raises(ValueError, match="width"):
        truncate("abc", 0, suffix="...")
```

`unittest.mock.patch` is for replacing collaborators you can't inject (patch where the name is
**looked up**, not where it's defined). Prefer dependency injection when you can change the code.

## Debugging tools

| Tool | Use it when |
|---|---|
| `breakpoint()` / `pytest --pdb` / `pytest -x --lf` | step through the failing path; `--lf` reruns only last failures |
| `python -X dev`, `-W error` | surface hidden warnings and resource leaks |
| logging at DEBUG, `--verbose` flags | the project already logs what you need |
| `git bisect run` | "it used to work" (lesson 30) |
| `py-spy dump --pid` / `faulthandler` | it hangs: see every thread's stack |
| `cProfile` / `py-spy record` | it's slow: measure before optimising |
| `strace` / `ltrace`, `lsof` | subprocess, file-descriptor or syscall-level mysteries |

**Hangs** are common in agent code (subprocess pipes that fill up, threads waiting on queues).
Lesson 23's MCP client handles both: stderr to DEVNULL, timeouts on every wait.

**Flaky tests** (pass sometimes) are bugs: usually shared state between tests, timing
assumptions, test order, or real network. Hermes reruns a failing file once and prints passes
on retry under `⚠ FLAKY`, "a bug to fix, not noise". Reproduce with `pytest -p no:randomly`
vs `--random-order`, or by running the file in a loop.

## Cross-platform awareness

Hermes lists cross-platform compatibility as its #2 contribution priority. Common traps: hardcoded
`/tmp` (`tempfile.gettempdir()`), path separators (`pathlib`), POSIX-only modules (`fcntl`,
`termios`), shell assumptions (bash vs PowerShell), line endings, file locking, signals. If your
change touches files, processes or the terminal, say in the PR which platforms you tested.

## Exercises

1. In the lab, fix issue #1 (`slugify` double dashes) with a parametrized regression test. Prove
   it's red on main with `git stash` before you commit the fix.
2. Find a test in this repo that would still pass if the code it covers were broken. Make it
   stronger. (Hint: look for tests that only check types or non-emptiness.)
3. Revert the terminal fix in your working copy (`hermes_lite/tools/terminal.py`, the
   `TimeoutExpired` handler). Run `tests/test_tools.py`: the old `test_terminal_timeout` still
   passes, while `test_terminal_timeout_with_partial_output_does_not_crash` fails. That's the
   difference between a weak and a strong test. Then restore the fix.
