# Lesson 30: Git and GitHub for contributors

Practise everything here in the lab (lesson 35): `uv run hermes-lite lab init ~/oss-lab`.

Most developers use git as a save button: add, commit, push, and occasionally panic. Contributing to
someone else's project needs more. You work on a fork, keep up with a `main` that moves while you
work, rewrite your branch's history so it's easy to review, resolve conflicts with other people's
changes, and sometimes hunt down which of a thousand commits broke something. None of that is hard
once you have the right mental model, and all of it is frightening without one.

This lesson builds the model first (commits, branches and what "rewriting history" really means),
then the fork workflow, commits that reviewers like, rebasing, conflicts, the debugging commands, and
the GitHub mechanics around a pull request. The examples use the lab's `textkit` repository, so every
output shown here is real and you can reproduce it.

## What you'll learn

- Git's data model in five sentences, and why it makes rebasing safe on your own branch.
- The fork workflow: `upstream`, `origin` and your clone, and how changes flow between them.
- Conventional Commits and atomic commits, with a worked commit message.
- Interactive rebase, fixups, and `--force-with-lease` (and what it protects against).
- Rebasing onto a moving `main`, and resolving conflicts by intent.
- `bisect`, `blame`, the pickaxe and `reflog`, with a real bisect run.
- Cherry-picking with credit, and the GitHub side of a pull request.

## 1. The mental model

Five facts explain almost everything git does:

1. **A commit is a snapshot** of the whole project plus metadata (author, message, date) and a pointer
   to its parent commit(s).
2. **A commit's id (SHA) is a hash of all of that**, including the parent's id. Change anything about
   a commit, even its message or its parent, and you get a different SHA: a different commit.
3. **A branch is a movable label** pointing at one commit. Committing moves the label forward.
4. **`HEAD`** is "where you are": usually a branch label.
5. **Nothing is lost immediately.** Commits no branch points to stay in the repository for weeks, and
   `git reflog` records everywhere `HEAD` has been.

So "rewriting history" never edits a commit. Rebase, amend and squash **create new commits** and move
your branch label to them. The old commits still exist (reachable through the reflog) until garbage
collection. That's why rewriting *your own* branch is safe and normal, and rewriting a *shared* branch
is harmful: other people's branches still point at the old commits, and now the histories diverge.

```
before rebase:   A──B──C  upstream/main            after "git rebase upstream/main":
                  \                                 A──B──C  upstream/main
                   D──E  fix/x                              \
                                                             D'──E'  fix/x
                                                    (D and E still exist, unreferenced; D' and E'
                                                     have the same changes but new parents, so new SHAs)
```

## 2. The fork workflow

You can't push to the project's repository, so you push to your own copy of it (a fork) and ask the
project to pull from there: a pull request.

```
upstream (the project)          origin (your fork)             local clone
NousResearch/hermes-agent  ──►  you/hermes-agent   ──clone──►  ~/code/hermes-agent
        ▲                                ▲                       │ branch, commit
        │ PR: you/fix/x → upstream/main  └────── git push ───────┘
```

```bash
git clone https://github.com/<you>/hermes-agent && cd hermes-agent
git remote add upstream https://github.com/NousResearch/hermes-agent
git fetch upstream
git switch -c fix/short-name upstream/main      # always branch from the LATEST upstream main
# ... work, commit ...
git push -u origin fix/short-name                # then open the PR on GitHub
```

Two remotes, two roles: **`upstream`** is where you *fetch* the truth from; **`origin`** is where you
*push* your branches to. You never push to upstream, and you never treat your fork's `main` as the
truth (it's only as fresh as the last time you synced it).

Rules that prevent most git pain:

- **Never commit to `main`**, in your clone or your fork. `main` should mirror upstream exactly. If you
  commit there by accident: `git branch fix/x` (keep the work), `git reset --hard upstream/main` (reset
  main).
- **One branch per PR.** Unrelated changes go on separate branches, each from `upstream/main`. A branch
  started from another feature branch drags that branch's commits into your PR.
- **Branch names say what they are**: `fix/...`, `feat/...`, `docs/...`, `test/...`, `refactor/...`
  (most projects, including Hermes and this one, ask for this).

## 3. Commits that reviewers like

**Conventional Commits** (Hermes, this repository and many others):

```
fix(core): keep text that exactly fits in truncate

truncate('hello', 5) returned 'hell…' because the length check used < instead of <=.
Regression from 2b40192 (refactor(core): simplify truncate), found with git bisect.

Fixes #2
```

Anatomy:

| Part | Rule | Why |
|---|---|---|
| `fix` | type: `fix`, `feat`, `docs`, `test`, `refactor`, `chore`, `perf`... | tools generate changelogs and version bumps from it (`feat` → minor, `fix` → patch) |
| `(core)` | scope: the area touched, from the project's list | reviewers and changelog readers can filter |
| summary | imperative ("keep", not "kept"/"keeps"), ≤ 72 characters, no trailing period | reads as "this commit will *keep text that fits*"; fits in one-line logs |
| body | **why**, not what; how you found it; what you considered | the diff already shows what; the reason is what future readers need |
| `Fixes #2` | closes the issue when merged | links work to its motivation |

**Atomic commits**: each commit does one logical thing and passes the tests on its own. That matters
for review (one idea at a time), for `git bisect` (every commit is testable), and for reverting (you
can undo one change without undoing three). Some projects squash a PR into one commit on merge, in which
case the PR title becomes the commit subject and matters most; others keep your commits, in which case
each one must be clean. CONTRIBUTING.md usually says which.

## 4. Rewriting your own branch (expected, not frowned upon)

While you work, you'll make commits like "wip", "fix typo", "address review". Before asking for review,
turn them into the commits you would have made if you'd known the answer from the start:

```bash
git commit --amend                       # change the last commit (message or content)
git rebase -i upstream/main              # reorder / squash / fixup / reword your branch's commits
git commit --fixup <sha>                 # record a fix meant for an earlier commit...
git rebase -i --autosquash upstream/main # ...and fold it in automatically
git push --force-with-lease              # update your PR with the rewritten branch
```

An interactive rebase opens a todo list, one line per commit, oldest first:

```
pick 1a2b3c4 fix(core): collapse separators in slugify
pick 5d6e7f8 wip
pick 9a8b7c6 add test
pick 3c2d1e0 fix typo in test
```

Change it to:

```
pick 1a2b3c4 fix(core): collapse separators in slugify
fixup 5d6e7f8 wip
fixup 9a8b7c6 add test
fixup 3c2d1e0 fix typo in test
```

`fixup` folds a commit into the one above it and discards its message (`squash` keeps the message for
editing); `reword` changes a message; `drop` deletes a commit; reordering lines reorders commits. The
result: one commit with the fix and its test, and the history a reviewer reads is the logical one.

### Why `--force-with-lease`, always

After rewriting, your local branch and the one on your fork have diverged, so a plain push is rejected
and you must force it. `--force` overwrites the remote branch unconditionally. `--force-with-lease`
overwrites it **only if it's still where you last saw it**. That matters when someone else has pushed
to your branch, which happens: a maintainer applying a suggested change in the GitHub UI, a bot fixing
formatting, or you from another machine. `--force` silently destroys their commit; `--force-with-lease`
refuses, and you fetch and look first.

**Golden rule:** rewrite history only on *your* branches. Never force-push `main` or a branch others
build on.

## 5. Keeping up with upstream: rebase, don't merge

Upstream keeps moving while you work. Before review (and whenever there are conflicts), move your
branch onto the current `main`:

```bash
git fetch upstream
git rebase upstream/main
# conflict? edit the files, keeping BOTH sides' intent, then:
git add <file> && git rebase --continue          # or: git rebase --abort to go back to before
uv run pytest -q                                 # the result is new code: test it again
git push --force-with-lease
```

Why rebase rather than `git merge upstream/main` into your branch? Most projects want a linear history
with your commits on top of current `main`. A merge commit in your branch interleaves upstream's changes
with yours, makes the PR's commit list noisy, and makes bisecting harder; many projects' bots flag it.
Hermes Agent's AGENTS.md gives a sharper reason: "rebase onto main before merging (a squash from a stale
branch silently reverts newer fixes)". If your branch started before someone else's fix landed and the
merge tooling squashes your stale snapshot of a file, their fix can disappear.

### Resolving conflicts well

A conflict means two changes touched the same lines, and git can't know the intent. The markers:

```
<<<<<<< HEAD (upstream/main, the base you're rebasing onto)
## [Unreleased]
- Documented that all functions are pure. Keep a consistent style (#5)
=======
## [Unreleased]
- slugify collapses repeated separators (#1)
>>>>>>> fix(core): collapse separators in slugify (your commit)
```

During a rebase, "ours" (`HEAD`) is the branch you're rebasing *onto*, and "theirs" is your commit being
replayed: the opposite of what people expect. Read the content, not the labels.

The most common conflict in open source is two PRs adding lines at the same spot: a CHANGELOG, a
registry list, an import block. The answer is usually **keep both**:

```
## [Unreleased]
- Documented that all functions are pure. Keep a consistent style (#5)
- slugify collapses repeated separators (#1)
```

When the conflict is in logic, understand *both* changes before choosing: `git log -p upstream/main -- <file>`
shows what upstream changed and why. Then run the tests, because a conflict-free rebase can still produce
broken code (two changes that are fine alone and wrong together). Set
`git config --global rerere.enabled true` and git remembers resolutions you've made before, which helps
when you rebase the same branch several times.

## 6. Debugging with git

| Need | Command |
|---|---|
| **Which commit introduced this bug?** | `git bisect start <bad> <good>`, then `git bisect run <test command>` |
| When was this line written, and why? | `git blame -w -C <file>` (ignore whitespace, follow moved code) → the commit → its PR |
| When did this string appear or disappear? | `git log -p -S "symbol"` (the pickaxe); `-G "regex"` for patterns |
| What changed in this area recently? | `git log --oneline --since=1.month -- <path>` |
| What does my branch change? | `git diff upstream/main...HEAD` (three dots: since the branch point) |
| Undo almost anything | `git reflog`, then `git reset --hard <entry>` |

### Bisect, for real

The lab's issue #2: "Since upgrading to 0.3.0, `truncate("hello", 5)` returns `"hell…"`. In 0.2.0 it
returned `"hello"`." There are six commits between the two tags. Write a probe that exits 0 when the
behaviour is good and non-zero when it's bad:

```bash
cat > ../probe.sh <<'EOF'
#!/bin/sh
python3 -c "from textkit.core import truncate; assert truncate('hello', 5) == 'hello'"
EOF
chmod +x ../probe.sh
git bisect start v0.3.0 v0.2.0        # bad first, then good
git bisect run ../probe.sh
```

```
Bisecting: 2 revisions left to test after this (roughly 2 steps)
[90fe6dc...] feat(core): allow a custom separator in slugify
running '../probe.sh'
[e894f49...] docs(contributing): describe the commit message format
running '../probe.sh'
Bisecting: 0 revisions left to test after this (roughly 0 steps)
[2b40192...] refactor(core): simplify truncate
running '../probe.sh'
2b40192df6688742bae4ef2ab8830febfb81cb99 is the first bad commit
    refactor(core): simplify truncate
```

Then `git bisect reset` returns you to where you started. The culprit:

```diff
-    if len(text) <= width:
+    if len(text) < width:
         return text
```

A "refactor" that changed behaviour. Bisect is a binary search, so it needs about log₂(n) tests: 3 for 6
commits, 10 for 1,000, 17 for 100,000. Notes:

- The probe lives **outside the repository** (`../probe.sh`), because bisect checks out old commits and a
  file inside the work tree might not exist in them.
- Exit code 125 tells bisect "can't test this commit" (it doesn't build), and it skips it.
- Atomic commits make bisect precise; a commit that mixes five changes tells you the bug is "somewhere in
  here".

A bug report or commit message that says "regressed in 2b40192, found with git bisect" gets fixed fast,
and the lab's maintainer bot asks for exactly that line.

### Two dots and three dots

`git diff upstream/main..HEAD` compares the two tips directly, so it includes upstream's new changes
(shown as reversed). `git diff upstream/main...HEAD` compares your tip with the point where your branch
left `main`, so it shows only *your* changes: what the PR will contain. GitHub's PR diff is the
three-dot one.

### The reflog: your safety net

You ran `git reset --hard HEAD~3` and lost three commits. They aren't gone:

```bash
git reflog
# 1f2e3d4 HEAD@{0}: reset: moving to HEAD~3
# 9c8b7a6 HEAD@{1}: commit: test(core): cover double spaces
# ...
git reset --hard HEAD@{1}       # back to before the reset
```

The same works after a rebase gone wrong: find the entry from before the rebase and reset to it.

## 7. Cherry-pick and salvage

`git cherry-pick <sha>` copies one commit's changes onto your current branch as a new commit, keeping
the original author. Maintainers use it to salvage the good parts of abandoned PRs: Hermes's rubric asks
for "salvage by cherry-pick so authorship survives". If you build on someone else's work, cherry-pick
their commits, or credit them with a trailer in your commit message:

```
Co-authored-by: Name <email>
```

GitHub shows both authors on the commit.

## 8. GitHub mechanics

- **Draft PRs** get early feedback ("is this the right direction?") without asking for full review.
- **`Fixes #12`** (also `Closes`, `Resolves`) links and closes the issue on merge; **`#12`** alone only references it.
- **Suggested changes** in a review can be applied with one click; batch several into one commit.
- **Re-request review** after addressing comments, with a short summary of what changed.
- **CI checks** appear on the PR; click through to the logs and reproduce failures locally with the
  same commands.
- **The `gh` CLI**: `gh pr checkout 123` to test someone's PR locally, `gh pr create`, `gh pr view --web`.
- **Protected branches** and required checks are why you can't merge your own PR, even with rights.

## Common mistakes

- **Committing on `main`.** Move the work to a branch and reset `main`.
- **Branching from a stale `main`** or from another feature branch.
- **`git push --force`** instead of `--force-with-lease`.
- **Merging `main` into the feature branch** when the project wants rebases.
- **Resolving a conflict by picking one side** without understanding the other.
- **Not re-running tests after a rebase.**
- **Panicking after a bad reset.** `git reflog` first.

## Key takeaways

- Commits are immutable snapshots; branches are labels; rewriting creates new commits and moves labels.
- Fetch from `upstream`, push to `origin`, branch from fresh `upstream/main`, one branch per PR.
- Conventional, atomic commits with the *why* in the body.
- Rewrite your own branch freely, push with `--force-with-lease`, never rewrite shared branches.
- `bisect run` finds regressions in log₂(n) steps; `reflog` undoes almost anything.

## Interview questions

1. **Rebase vs merge: what's the difference and when do you use each?** Rebase replays your commits on a
   new base (new SHAs, linear history), for your own branches before review. Merge records a join of two
   histories without rewriting, for integrating shared branches.
2. **Why is force-pushing dangerous, and what's `--force-with-lease`?** It overwrites remote history others
   may depend on. `--force-with-lease` only overwrites if the remote is where you last saw it, so it
   refuses rather than destroying someone else's push.
3. **How would you find which commit introduced a bug in a range of 2,000 commits?** `git bisect run` with
   a script that exits 0 for good and non-zero for bad: about 11 steps.
4. **You accidentally reset away a day's work. What do you do?** `git reflog`, find the commit, reset or
   branch from it.
5. **During a rebase, which side is "ours"?** The branch being rebased onto; your replayed commit is "theirs".

## Exercises (all in the lab)

1. Find the regression for issue #2 with `git bisect run`, without reading the code first. Then read the
   culprit commit and explain why a "refactor" changed behaviour.
2. Make three messy commits for issue #1, then turn them into one clean commit with `rebase -i`.
3. Run `hermes-lite lab advance`, rebase, and resolve the CHANGELOG conflict keeping both entries.
4. Break your branch on purpose (`git reset --hard HEAD~3`), then recover it with `git reflog`.
5. Compare `git diff upstream/main..HEAD` and `git diff upstream/main...HEAD` after `lab advance`, and
   explain the difference in the output.

Next: [Lesson 31: Debugging and testing](31-debugging-and-testing.md)
