# Lesson 31: Debugging and testing someone else's code

Most first contributions are bug fixes, and a bug fix is judged almost entirely by two things: whether
you found the real **cause**, and whether your **test** proves it. Hermes Agent's rule is typical of
serious projects: "1-2 invariant tests per fix, proven red on the base". The test must fail on `main`,
pass with your fix, and fail again if someone later breaks the same thing.

This lesson gives you a seven-step procedure for fixing bugs in code you didn't write, walks through a
real bug from this repository (including why the existing test missed it), covers how to write tests
maintainers accept, and surveys the debugging tools for the hard cases: hangs, flaky tests, slowness and
platform differences.

## What you'll learn

- The bug-fix procedure, and the two steps where unwanted PRs come from.
- A real worked example: reproducing, explaining and testing a crash in the terminal tool.
- Why a passing test can be worthless, and how to prove a test can fail.
- What makes a test acceptable to maintainers, with pytest patterns for isolation and parametrisation.
- Debugging tools by symptom: wrong output, "it used to work", hangs, slowness, flakiness.
- Cross-platform traps.

## 1. The bug-fix procedure

```
1. Reproduce on unmodified main            (not on your branch, not on an old version)
2. Minimise the reproduction                (smallest input, fewest steps)
3. Write a failing test from it             (it must fail for the RIGHT reason)
4. Find the cause                           (not the symptom: name the exact line)
5. Fix the whole class                      (sibling code paths with the same mistake)
6. Test passes; full suite passes           (and the test fails again if you revert the fix)
7. Explain in the PR: cause, fix, how you verified
```

**Step 1, on main.** Your bug may already be fixed, or may only exist in your local changes. Reproducing
on a clean, current `main` rules out both.

**Step 2, minimise.** "The agent crashes after a long session with three MCP servers" isn't debuggable. "The
terminal tool crashes when a command prints something and then times out" is. Remove one thing at a time
and check the bug remains. The minimal reproduction becomes the test.

**Step 3, failing for the right reason.** A new test that fails because of a typo in the test, or a missing
fixture, proves nothing. Read the failure message and check it's the bug's symptom.

**Step 4, the cause.** Hermes's rubric: "a fix that cannot point to the line where the bug manifests has an
unverified premise". The classic rejected PR wraps the symptom in `try/except` and returns a default. The
crash goes away, the cause stays, and the next bug it causes is harder to find.

**Step 5, the class.** If `read_file` mishandles empty files, check `search_files`, `patch` and every other
place that reads files the same way. Maintainers value a fix that closes a class of bugs far more than one
that patches the single instance reported.

**Step 6, red-green-red.** Run the test with the fix (green), then remove the fix and run it again
(red). Only then do you know the test protects against this bug.

## 2. A worked example from this repository

While adding a type checker (lesson 32), mypy reported:

```
hermes_lite/tools/terminal.py:86: error: Unsupported operand types for + ("bytes" and "str")
```

The code at the time handled a command that ran past its timeout like this:

```python
except subprocess.TimeoutExpired as exc:
    partial = (exc.stdout or "") + (exc.stderr or "")
```

**Reproduce.** Is this a real bug or a type-checker false alarm? A three-line experiment answers it:

```python
try:
    subprocess.run("echo started; sleep 5", shell=True, capture_output=True, text=True, timeout=1)
except subprocess.TimeoutExpired as e:
    print(type(e.stdout), repr(e.stdout), type(e.stderr), repr(e.stderr))
```

```
<class 'bytes'> b'started\n' <class 'NoneType'> None
```

Even with `text=True`, the partial output attached to `TimeoutExpired` is **bytes** (the decoding to text
happens only when the process finishes normally), while `stderr` with no output is `None`. So
`(b'started\n' or "") + (None or "")` is `b'started\n' + ""`, which raises
`TypeError: can't concat str to bytes`. Any command that prints something and then times out crashed the
tool, instead of returning "Timed out after 1s" with the partial output.

**Why didn't the existing test catch it?**

```python
def test_terminal_timeout(ctx):
    result = json.loads(registry.dispatch("terminal", '{"command": "sleep 5", "timeout": 1}', ctx))
    assert "Timed out" in result["error"]
```

`sleep 5` prints nothing, so both `stdout` and `stderr` are `None`, the expression becomes `"" + ""`, and
the test passes. It exercised the timeout path but not the combination that crashes. The test passed for
the wrong reason.

**Failing test.** The minimal reproduction, as a test:

```python
def test_terminal_timeout_with_partial_output_does_not_crash(ctx):
    # Regression: TimeoutExpired may carry bytes; mixing bytes and str used to raise TypeError.
    result = json.loads(registry.dispatch("terminal", '{"command": "echo started; sleep 5", "timeout": 1}', ctx))
    assert "Timed out" in result["error"]
```

Red on the old code (the TypeError), green on the fix.

**Fix the cause.** Decode each part on its own, whatever its type:

```python
except subprocess.TimeoutExpired as exc:
    # TimeoutExpired can carry bytes even with text=True, and stdout/stderr may differ in type,
    # so decode each part on its own (concatenating bytes + str would raise TypeError).
    partial = "".join(p.decode(errors="replace") if isinstance(p, bytes) else p for p in (exc.stdout, exc.stderr) if p)
    return {"exit_code": None, "output": truncate_middle(partial), "error": f"Timed out after {timeout}s"}
```

`errors="replace"` matters too: a command killed mid-output may have been cut in the middle of a
multi-byte UTF-8 character, and a strict decode would raise again.

**The commit message** explains cause, not symptom:

```
fix(tools): handle bytes output when a terminal command times out

subprocess.TimeoutExpired carries partial stdout as bytes even with text=True,
and stderr may be None, so concatenating them raised TypeError for any command
that printed before timing out. Decode each part separately.

The existing timeout test used `sleep 5`, which prints nothing, so it never
reached this path. Added a test with output before the timeout.
```

Two lessons from one bug: **a passing test doesn't prove the code works; check that the test can fail.**
And static tools (type checkers, linters) find real bugs in code paths your tests don't reach.

## 3. Writing tests maintainers accept

| Do | Don't |
|---|---|
| test behaviour through the public interface | assert on private internals, or read source files in tests |
| assert relationships ("every catalog model has a context length") | assert snapshots of data expected to change ("there are 8 models") |
| use `tmp_path`, `monkeypatch`, fixtures | write to the real home directory or depend on the machine |
| serve fakes on 127.0.0.1 (like `tests/fake_llm.py`) | make real network calls |
| inject clocks and sleeps (`TokenBucket(clock=..., sleep=...)`) | `time.sleep()` in tests, wall-clock assertions |
| one behaviour per test, with a name that states it | 200-line tests checking everything |
| follow the project's test layout and runner | invent your own structure |

Why each matters:

- **Behaviour, not implementation.** A test that asserts "function X was called twice" breaks when someone
  refactors X away, even though users see no difference. A test that asserts "a 429 is retried and the
  answer comes back" survives any correct refactor and fails on any real regression.
- **No change detectors.** `assert len(registry.names()) == 13` fails every time someone adds a tool,
  which trains contributors to "fix" tests by updating numbers without thinking. Assert the property you
  care about: "every tool has a description and a JSON schema".
- **Isolation.** A test that writes to `~/.hermes-lite` passes on your machine and fails on CI, or passes
  alone and fails after another test leaves state behind.
- **No network.** Real APIs are slow, cost money, rate-limit you, and change. A fake server on 127.0.0.1
  speaks the same protocol, deterministically.
- **Injected time.** A test that sleeps 2 seconds to check a backoff makes the suite slow and still flakes
  on a loaded CI machine. An injected clock makes it instant and exact (lesson 15's rate limiter tests do
  this).

Hermes Agent's `tests/AGENTS.md` bans change-detector tests and source-reading tests outright, and
redirects `HERMES_HOME` to a temp directory for every test. Its test servers run on 127.0.0.1, the same
approach as this repository's fake LLM.

### pytest toolkit

```python
@pytest.fixture
def home(tmp_path, monkeypatch):                 # isolated state for every test that uses it
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path

@pytest.mark.parametrize("text, expected", [("a  b", "a-b"), ("a & b", "a-b"), ("a__b", "a-b")])
def test_slugify_collapses_separators(text, expected):
    assert slugify(text) == expected

def test_rejects_bad_width():
    with pytest.raises(ValueError, match="width"):
        truncate("abc", 0, suffix="...")
```

- **Fixtures** set up and tear down state; `monkeypatch` changes are undone after each test automatically.
- **`parametrize`** turns one test into many cases, each reported separately, so a failure tells you which
  input broke. Bug reports often contain several examples ("double spaces", "rock & roll"); each becomes a case.
- **`pytest.raises(..., match=...)`** checks both the exception type and its message, so a different
  `ValueError` from somewhere else doesn't make the test pass.

`unittest.mock.patch` replaces collaborators you can't inject. Patch where the name is **looked up**, not
where it's defined: if `agent.py` does `from hermes_lite.security import redact`, patch
`hermes_lite.agent.redact`, because that's the name `agent.py` calls. Prefer dependency injection when you
can change the code; heavy mocking ties tests to implementation.

## 4. Debugging tools, by symptom

| Symptom | Tools |
|---|---|
| Wrong output | `breakpoint()`; `pytest --pdb` (debugger at the failure); `pytest -x --lf` (stop at first failure, rerun last failures) |
| Hidden problems | `python -X dev` (debug checks, resource warnings), `-W error` (warnings become exceptions) |
| "It used to work" | `git bisect run` (lesson 30) |
| It hangs | `py-spy dump --pid <pid>` or `faulthandler.dump_traceback_later(30)`: every thread's stack |
| It's slow | `cProfile` / `py-spy record`: measure before optimising |
| Subprocess, file or syscall mysteries | `strace -f`, `lsof -p <pid>` |
| The project already logs it | `--verbose`, `LOGLEVEL=DEBUG` |

### Hangs

Hangs are common in agent code, because agents juggle subprocesses, threads and network calls. The usual
causes:

- **A full pipe.** A child process writes to a pipe nobody reads; the kernel buffer (64 KiB on Linux) fills
  and the child blocks forever. Lesson 23's MCP client sends stderr to DEVNULL for exactly this reason.
- **A wait without a timeout.** `queue.get()`, `thread.join()`, `proc.wait()`, a socket read. Every wait on
  something outside your control needs a timeout.
- **A lock taken twice**, or two locks taken in opposite orders by two threads (deadlock).

`py-spy dump` shows where every thread is stuck, without stopping the process. Usually one look at the
stacks names the cause.

### Flaky tests

A test that passes sometimes is a bug, either in the test or in the code. Common causes: shared state
between tests (a module-level cache, a global registry), timing assumptions ("the thread will have finished
by now"), test order dependence, real network, and unseeded randomness.

Hermes Agent's runner reruns a failing file once and prints passes on retry under `⚠ FLAKY`, "a bug to fix,
not noise". To reproduce: run the test in a loop (`for i in $(seq 50); do pytest -q tests/x.py -k name || break; done`),
run it alone and with the full suite, or shuffle test order with a plugin like `pytest-randomly`. If it only
fails alongside other tests, it's shared state; bisect the set of tests that run before it.

## 5. Cross-platform awareness

Hermes Agent lists cross-platform compatibility as its second contribution priority. Code that works on
your Mac can break on Windows or Linux in predictable ways:

| Trap | Instead |
|---|---|
| hardcoded `/tmp` | `tempfile.gettempdir()`, `tmp_path` in tests |
| `"dir/" + name`, `split("/")` | `pathlib.Path` |
| POSIX-only modules (`fcntl`, `termios`, `pwd`) | guard by platform, or a cross-platform library |
| shell syntax (`&&`, `$VAR`, quoting) | `subprocess` with an argument list, no shell |
| line endings (`\r\n` vs `\n`) | open text files with `newline=` deliberately; compare normalised |
| case-insensitive filesystems (macOS, Windows) | don't create files differing only in case |
| signals (`SIGKILL` doesn't exist on Windows) | `proc.terminate()` / `proc.kill()` |

If your change touches files, processes or the terminal, say in the PR which platforms you tested on, and
which you didn't.

## Common mistakes

- **Fixing a bug you never reproduced on main.**
- **`try/except` around the symptom** instead of fixing the cause.
- **A test that passes with or without the fix.** Always check red without it.
- **Fixing one call site** when three share the mistake.
- **Testing implementation details**, so every refactor breaks tests.
- **Sleeping in tests** instead of injecting time.
- **Ignoring a flaky test** or adding a retry to it.

## Key takeaways

- Reproduce on main, minimise, failing test, cause, whole class, red-green-red, explain.
- A passing test proves nothing until you've seen it fail without the fix.
- Test behaviour through public interfaces, in isolation, without network or real time.
- Hangs come from full pipes, waits without timeouts and lock ordering; `py-spy dump` shows where.
- Flaky tests are bugs.

## Interview questions

1. **Walk me through how you fix a bug in a codebase you don't know.** Reproduce on main, minimise, write a
   failing test, find the exact cause, check sibling paths, verify red-green-red, explain cause and fix in
   the PR.
2. **A test passes. How do you know it tests anything?** Break the code it covers (revert the fix, mutate a
   condition) and check that it fails, for the right reason.
3. **What makes a test brittle?** Asserting implementation details or snapshots of changing data, shared
   state, real time, real network, order dependence.
4. **A test fails one run in twenty on CI. What do you do?** Treat it as a bug: reproduce in a loop, run it
   alone vs with the suite, look for shared state, timing assumptions, network and randomness; fix the cause.
5. **Your service hangs in production. How do you find out why?** Dump all thread stacks (`py-spy dump`,
   `faulthandler`), look for waits without timeouts, full pipes and lock cycles.

## Exercises

1. In the lab, fix issue #1 (`slugify` double dashes) with a parametrised regression test. Prove it's red on
   main with `git stash` before you commit the fix.
2. Find a test in this repository that would still pass if the code it covers were broken. Make it stronger.
   (Hint: look for tests that only check types or non-emptiness.)
3. Revert the terminal fix in your working copy (`hermes_lite/tools/terminal.py`, the `TimeoutExpired`
   handler) back to `(exc.stdout or "") + (exc.stderr or "")`. Run `tests/test_tools.py`: the old
   `test_terminal_timeout` still passes, while `test_terminal_timeout_with_partial_output_does_not_crash`
   fails. Then restore the fix.
4. Write a test that hangs (a `queue.get()` with nothing ever put). Find where it's stuck with `py-spy dump`
   or `faulthandler`, then fix it with a timeout.
5. Search this repository for other places that call `subprocess` and check whether they have the same
   bytes-vs-str issue. That's step 5, the whole class.

Next: [Lesson 32: Upstream quality](32-upstream-quality.md)
