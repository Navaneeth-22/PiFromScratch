# Lesson 35: The contribution lab, and your first real PRs

**Code:** [`devtools/oss_lab.py`](../hermes_lite/devtools/oss_lab.py) · **Tests:** `tests/test_devtools.py`

Reading about contributing doesn't make you good at it. Doing it does. The lab gives you a
realistic project to practise the entire workflow on, locally, with a strict "maintainer bot"
that reviews your work. Then a 30-day plan takes you to merged PRs in real projects.

Everything is local: no GitHub account, no strangers watching your first mistakes. But the topology,
the history, the rules and the review are built to behave like the real thing, including upstream moving
on while your branch is open. This lesson sets the lab up, walks through one complete mission with the
bot's real output (including the mistakes it catches), explains how the bot works and why each check
exists, and ends with a plan for your first real contributions.

## What you'll learn

- How the lab reproduces the fork topology with three local repositories.
- Six missions, each practising a different kind of contribution.
- A complete worked session: bisect, a weak first attempt, the bot's review, the fix, a rebase with a conflict.
- How the bot proves a regression test is "red on the base", and why that check matters most.
- A 30-day plan, a contribution log, and the mindset that gets PRs merged.

## Set up

```bash
uv run hermes-lite lab init ~/oss-lab
cd ~/oss-lab/textkit
cat ISSUES.md CONTRIBUTING.md
git log --oneline --graph --decorate --all
python -m unittest discover -s tests -t .
```

You get the same topology as GitHub:

```
~/oss-lab/upstream.git   "NousResearch/hermes-agent": the project        (remote: upstream)
~/oss-lab/fork.git       "you/hermes-agent": your fork on GitHub          (remote: origin)
~/oss-lab/textkit/       your clone
```

`textkit` is a small text library with 14 commits of history by two authors, release tags
`v0.2.0` and `v0.3.0`, a CONTRIBUTING guide with real rules, a PR template, and four open issues.

## The missions

### Mission 1: issue #4 (docs typo), learn the loop
A one-character fix, to learn the mechanics without any code difficulty:
branch `docs/readme-typo` from `upstream/main` → fix → commit `docs: fix typo in usage section` →
`python tools/check_pr.py` → push to `origin`.

### Mission 2: issue #2 (regression), learn bisect
Don't read the code first. Find the culprit:

```bash
git bisect start upstream/main v0.2.0
git bisect run python -c "from textkit.core import truncate; assert truncate('hello', 5) == 'hello'"
git bisect reset
```

It names `refactor(core): simplify truncate`. Now: regression test (red on main) → fix →
CHANGELOG entry → commit with a body explaining the cause and naming the bad commit → bot.
The bot **runs your new tests against `upstream/main`'s code** and fails your PR if they pass
there too: a regression test that doesn't fail without the fix proves nothing.

### Mission 3: issue #1 (bug with a class of inputs)
`slugify` doubles separators. Fix the *whole class*: spaces, underscores, dashes and dropped
punctuation, and the custom `sep` argument. Use a parametrized test.

### Mission 4: issue #3 (feature with backwards compatibility)
`word_count(text, unique=False)`. The default behaviour must not change. Update the docstring,
README and CHANGELOG. This is how features land in real projects: small, compatible, documented.

### Mission 5: upstream moves on
While your branch is open, someone else's PR gets merged:

```bash
uv run hermes-lite lab advance ~/oss-lab     # from the course repo
git fetch upstream
python tools/check_pr.py                      # ❌ branch is up to date with upstream/main
git rebase upstream/main                      # conflict in CHANGELOG.md: keep both entries
git add CHANGELOG.md && git rebase --continue
python -m unittest discover -s tests -t . && python tools/check_pr.py
git push --force-with-lease origin <your-branch>
```

### Mission 6: clean history
Make three messy commits ("wip", "fix", "typo") for one change, then turn them into one clean
conventional commit with `git rebase -i upstream/main`. Push with `--force-with-lease`.

## A complete worked session: mission 2, then mission 5

Here's what one pass through the regression mission actually looks like, mistakes included. All output
below is real.

**Find the culprit.** Following lesson 30, a probe script outside the repository and `git bisect run`
between the two tags names `2b40192 refactor(core): simplify truncate`, whose diff changed
`if len(text) <= width:` to `if len(text) < width:`.

**First attempt.** Branch, restore `<=`, add a quick test, commit:

```bash
git switch -c fix/truncate-fits upstream/main
# edit textkit/core.py: < back to <=
# add a test: truncate("hi", 5) == "hi"
git commit -am "fixed truncate"
python tools/check_pr.py
```

```
✅ working on a topic branch (current: fix/truncate-fits)
✅ branch name follows <type>/<short-name>
...
❌ commit messages follow Conventional Commits (CONTRIBUTING.md)
     Reword with `git rebase -i upstream/main` (reword) or `git commit --amend` for the last commit: decb23d7 'fixed truncate'
...
✅ test suite passes

1 issue(s) to fix before a maintainer will review this.
```

**Second attempt.** Fix the message with `git commit --amend -m "fix(core): keep text that exactly fits in truncate"`.
Now the bot knows it's a `fix`, so two more checks switch on:

```
❌ CHANGELOG.md has an entry under [Unreleased]
     Add a line like `- Fixed ... (#N)` under ## [Unreleased].
❌ new tests fail on the base without your fix (proven red)
     Your tests also pass on main, so they don't demonstrate the bug. Write a test that reproduces it.
```

The second failure is the important one. `truncate("hi", 5)` returns `"hi"` on the *buggy* code too: "hi"
is shorter than the width, so it never hit the `<` vs `<=` boundary. The test passes with or without the fix,
so it proves nothing about the bug. This is lesson 31's terminal-timeout story in miniature.

**Third attempt.** A test at the exact boundary from the issue, a CHANGELOG line, and a commit body that
explains the cause and names the bad commit:

```python
def test_text_that_exactly_fits_is_unchanged(self):
    self.assertEqual(truncate("hello", 5), "hello")
```

```
fix(core): keep text that exactly fits in truncate

truncate('hello', 5) returned 'hell…' because the length check used < instead of <=.
Regression from 2b40192 (refactor(core): simplify truncate), found with git bisect.

Fixes #2
```

```
✅ CHANGELOG.md has an entry under [Unreleased]
✅ no debugging leftovers (print/breakpoint/pdb)
✅ focused change (11 changed lines)
✅ test suite passes
✅ new tests fail on the base without your fix (proven red)

Looks good! Push to your fork and open the PR with a clear description.
```

**Upstream moves on (mission 5).** `hermes-lite lab advance` merges someone else's PR that also edits the
`[Unreleased]` section. After `git fetch upstream`, the bot flags:

```
❌ branch is up to date with upstream/main
     Upstream has moved. `git fetch upstream && git rebase upstream/main`, resolve conflicts, re-run tests.
```

`git rebase upstream/main` stops with `Could not apply fa1421f... fix(core): keep text that exactly fits in truncate`,
and `CHANGELOG.md` contains:

```
## [Unreleased]
<<<<<<< HEAD
- Documented that all functions are pure. Keep a consistent style (#5)
=======
- Fixed `truncate` cutting text that exactly fits the width (#2)
>>>>>>> fa1421f (fix(core): keep text that exactly fits in truncate)
```

Both lines are right, so keep both, then `git add CHANGELOG.md`, `git rebase --continue`, re-run the tests,
and the bot passes again. The branch now sits on top of upstream's new commit:

```
2f0915d fix(core): keep text that exactly fits in truncate
226bc66 docs(core): document that functions are pure
437d015 docs: list open issues
```

Notice that the rebased commit has a new id (`fa1421f` became `2f0915d`): same change, new parent, new
commit (lesson 30). Push it with `git push --force-with-lease origin fix/truncate-fits`.

That session took four bot runs. In a real project each would have been a review round trip measured in days.

## What the maintainer bot checks (and why maintainers care)

| Check | Why |
|---|---|
| on a topic branch named `<type>/<name>` | your fork's `main` stays a mirror of upstream; names say what a PR is |
| clean working tree | reviewers only see what's committed |
| up to date with `upstream/main`, no merge commits | reviewable linear history; no silent reverts |
| Conventional Commit subjects ≤ 72 chars, no WIP | changelogs, release notes and `git log` stay usable |
| only project files changed | focused PRs; no editing the CI bot to pass the CI bot |
| code changes come with tests | untested changes are unreviewable |
| CHANGELOG entry for `fix`/`feat` | users learn what changed |
| no `print`/`breakpoint`/`pdb` | debugging leftovers are the #1 self-review miss |
| ≤ 300 changed lines | big PRs don't get reviewed |
| tests pass; **new tests fail on main** (for fixes) | "proven red on the base", as Hermes requires |

### How "proven red" works

```python
if "fix" in types and ok:
    # A regression test must FAIL on the base without the fix, or it doesn't prove anything.
    tmp = Path(tempfile.mkdtemp())
    archive = subprocess.run(["git", "archive", base, "textkit"], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
    shutil.copytree("tests", tmp / "tests")
    red, _ = run_tests(tmp)
    check(not red, "new tests fail on the base without your fix (proven red)", ...)
```

It builds a temporary directory with **upstream's source code** (`git archive` of the base) and **your
tests**, then runs the suite. If everything passes, your tests don't detect the bug on the code that has the
bug. It's the automated version of "stash the fix and watch the test fail" (lesson 31), and it's what Hermes
means by "proven red on the base". The bot only runs it for `fix` commits, which is why a non-conventional
message hides the check: one more reason the commit type matters.

The other checks are cheap git queries: `merge-base --is-ancestor` for "up to date", `rev-list --merges` for
merge commits, `diff --name-only base...HEAD` for which files changed (three dots: only your changes), and a
count of `+`/`-` lines for size.

## 30 days to your first merged PRs

| Week | Goal | Concrete steps |
|---|---|---|
| 1 | **Fluency** | Do lab missions 1-6. Read lessons 28-33. Set up `gh` and SSH keys; configure `rerere`. |
| 2 | **Your own repo, as a maintainer would** | Fork this course repo; take two items from its CONTRIBUTING "good first issues"; open PRs to your fork with the template; review your own PRs a day later. |
| 3 | **First external contribution** | Pick a project you *use* (Hermes Agent, a Python library, a CLI tool). Do lesson 34's first-week plan (or its equivalent): docs fix or small bug with a test. Open the PR. |
| 4 | **Second contribution + reviews** | While waiting on review: review two other open PRs in that project (test them, comment). Respond to your own review feedback within 24 hours. Start a second, slightly bigger fix in the same area. |

Keep a **contribution log** (a markdown file): project, issue, what you learned about the codebase,
PR link, review feedback, outcome. After a month it's interview material ("tell me about a time you
worked in an unfamiliar codebase") and your reflection tool.

## The mindset

- You're a guest in someone else's house. Follow their rules, even ones you'd do differently.
- Make saying yes cheap: small, tested, documented, explained, rebased.
- Communicate early and often; never go silent on a PR with requested changes.
- Every closed PR, every review comment, is free mentoring from an expert. Take it.
- Consistency beats brilliance: ten small merged PRs in one project build more trust (and more
  skill) than one heroic PR anywhere.

## Common mistakes

- **Writing the test after the fix** and never checking it fails without it.
- **A test away from the boundary** (`"hi"` instead of `"hello"` at width 5).
- **Treating the bot as an obstacle** rather than as a preview of the review.
- **Resolving a CHANGELOG conflict by dropping one side.**
- **Skipping the 30-day plan's review step**: reviewing others is half the learning.

## Key takeaways

- The lab reproduces the real workflow locally: fork topology, history, rules, review, a moving upstream.
- A regression test must fail on the base; the bot checks it by running your tests against upstream's code.
- Each bot failure is a review round trip you saved a real maintainer.
- Ten small merged PRs in one project beat one heroic PR anywhere.

## Interview questions

1. **How do you know your regression test actually tests the bug?** Run it against the code without the fix
   (stash the fix, or run it on the base revision) and see it fail for the right reason.
2. **Tell me about a time you worked in an unfamiliar codebase.** Use your contribution log: how you got
   oriented, the bug, how you found the cause, how you proved the fix, what the review taught you.
3. **What would you automate in a project's PR checks, and what would you leave to humans?** Automate
   mechanical rules (commit format, changelog, size, debug leftovers, tests red on base); leave design,
   naming and scope to reviewers.

## Exercises

1. Complete all six missions; the bot must pass on each branch.
2. Delete the lab, re-create it, and redo missions 2 and 5 from memory in under 20 minutes.
3. Write your contribution log entry for the lab, then for your first real PR.
4. Add a check to the bot (in your copy): for `feat` commits, require the README to change. Is it a good rule?
   What would it reject that it shouldn't?
5. Reproduce the weak-test mistake from the worked session on issue #1: write a `slugify` test that passes on
   main, watch the bot reject it, then fix the test.

## Capstone for Part 7

You've finished Part 7. Now do it for real: **[three merged pull requests in real projects](capstones/07-open-source-prs.md)**.
A warm-up, a bug fix with a regression test, and a substantial change. Ask for a pre-review before
you open each one ([how reviews and help work](capstones/REVIEWING.md)), then the maintainers
have the final say.

Next: [Lesson 36: Capacity planning: the arithmetic of scale](36-capacity-planning.md)
