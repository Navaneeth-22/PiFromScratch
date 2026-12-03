# Lesson 35: The contribution lab, and your first real PRs

**Code:** [`devtools/oss_lab.py`](../hermes_lite/devtools/oss_lab.py) · **Tests:** `tests/test_devtools.py`

Reading about contributing doesn't make you good at it. Doing it does. The lab gives you a
realistic project to practise the entire workflow on, locally, with a strict "maintainer bot"
that reviews your work. Then a 30-day plan takes you to merged PRs in real projects.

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

`textkit` is a small text library with 13 commits of history by two authors, release tags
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

## Exercises

1. Complete all six missions; the bot must pass on each branch.
2. Delete the lab, re-create it, and redo missions 2 and 5 from memory in under 20 minutes.
3. Write your contribution log entry for the lab, then for your first real PR.

Next: [Lesson 36: Capacity planning: the arithmetic of scale](36-capacity-planning.md)
