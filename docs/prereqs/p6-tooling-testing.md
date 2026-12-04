# P6: Tooling, testing and debugging

**Time:** about 40 minutes · **Practice:** [`prereqs/exercises/p6_testing.py`](../../prereqs/exercises/p6_testing.py) · **Check:** `uv run pytest prereqs/tests/test_p6_testing.py`

Every lesson ends with "run the tests", and Part 7 asks you to write tests good enough for open-source maintainers.
This module covers:
- the project tools (`uv`, `ruff`, `mypy`, `pytest`)
- writing tests that actually catch bugs
- finding a bug from a failing test

Lesson 31 goes much further; this is the base.

**Skip test:** if you've written pytest tests with fixtures and `pytest.raises`, and debugged with `breakpoint()`,
skim the commands below and do the practice file.

## 1. The project tools

| Tool | What it does | Command in this repo |
|---|---|---|
| `uv` | installs Python and dependencies, runs commands in the project's environment | `uv sync`, `uv run python ...`, `uv add httpx` |
| `ruff` | linter: finds unused imports, undefined names, likely bugs | `uvx ruff check .` (`--fix` for safe fixes) |
| `mypy` | type checker: checks your type hints are consistent | `uv run mypy hermes_lite` |
| `pytest` | test runner | `uv run pytest -q` |

`scripts/check.sh` runs all three checks. Run it before every commit, as CI does. `pyproject.toml` holds the
project's dependencies and tool settings, and `uv.lock` pins exact versions so everyone gets the same environment.

## 2. pytest basics

```python
# tests/test_text.py: files named test_*.py, functions named test_*
import pytest
from mypkg.text import slugify

def test_lowercases_and_joins_words():
    assert slugify("Hello World") == "hello-world"     # plain assert; pytest shows both sides on failure

def test_rejects_empty():
    with pytest.raises(ValueError):                    # the block must raise ValueError
        parse_duration("")

@pytest.mark.parametrize("text, expected", [("1h", 3600), ("2m5s", 125), ("45s", 45)])
def test_parse_duration(text, expected):               # one test per row
    assert parse_duration(text) == expected

@pytest.fixture()
def conversation(tmp_path):                            # tmp_path: a fresh temporary directory per test
    return Conversation.load(tmp_path / "chat.json")

def test_add(conversation):                            # pytest passes the fixture by name
    ...
```

Useful runs:
- `uv run pytest tests/test_text.py` runs one file, and adding `::test_add` runs one test.
- `-k duration` runs tests whose names match.
- `-x` stops at the first failure.
- `-v` lists every test.
- `--lf` reruns the last failures.
- `-s` shows `print` output.

## 3. What makes a test good

A test is only useful if it **fails when the code is wrong**. Some habits that make that true:
- **Test the specification, rule by rule.** For each promise in a docstring, write an assertion that would break if
  that promise broke. Include edge cases: empty input, the boundary (exactly 50 characters), unusual characters, and
  inputs that must raise errors.
- **Test behaviour, not implementation.** Assert what a function returns or does, not how it does it, so you can
  refactor freely.
- **Check that it can fail.** Break the code on purpose and watch the test go red. The practice file does this
  automatically: your `check_slugify` runs against several subtly broken slugify functions (mutants), and must catch
  every one. That's **mutation testing**, the honest measure of a test suite.
- **Keep tests fast and deterministic.** No real network calls, fixed random seeds, no dependence on the clock. The
  course uses scripted fake models (`hermes_lite/fakes.py`) for exactly this reason.

## 4. Debugging: from failure to fix

1. **Reproduce it** with the smallest input. A failing test *is* a reproduction.
2. **Read the traceback from the bottom.** The last line is what went wrong, and the frames above show where. Find
   the first frame in your code.
3. **Look at the values.** pytest prints both sides of a failed assert. For more, use `breakpoint()`, which drops
   into the debugger at that line. Or run `uv run pytest --pdb` to stop at the failure.

   ```text
   (Pdb) p values        print a variable
   (Pdb) n               next line         s   step into a call
   (Pdb) c               continue          q   quit
   (Pdb) l               show code around the current line
   ```

4. **Form a hypothesis and test it**, one change at a time. "The list is sorted in place, so the caller's list
   changes": check it, fix it, and rerun.
5. **Add a test for the bug** so it can't come back (a regression test).

Common Python bugs worth suspecting first:
- mutating an argument (`list.sort()` sorts in place; `sorted()` returns a copy)
- off-by-one errors in indices or ranges
- integer versus float division (`//` versus `/`)
- a wrong constant
- input that should be rejected but is silently accepted

## Practice

`prereqs/exercises/p6_testing.py` has two parts:

- **Part A, write tests.** `slugify` is correct. Fill in `check_slugify(slugify)` with assertions covering every rule
  in its docstring. The checker runs your function against the real slugify (it must pass) and six broken versions
  (it must fail on each).
- **Part B, fix bugs.** `median` and `parse_duration` each contain bugs. Run the tests, read the failures and fix the
  code. Don't rewrite from scratch: find the actual bugs.

```bash
uv run pytest prereqs/tests/test_p6_testing.py -v
```

## Key takeaways

- `uv run`, `ruff`, `mypy`, `pytest`, all wrapped in `scripts/check.sh`: run it before committing.
- Plain `assert`, `pytest.raises`, `parametrize`, fixtures and `tmp_path` cover most tests.
- A test that can't fail is worthless; check your tests against broken code.
- Debug systematically: reproduce, read the traceback bottom-up, inspect values, one hypothesis at a time, then add a
  regression test.

Next: [P7: HTTP, APIs and async](p7-http-apis.md)
