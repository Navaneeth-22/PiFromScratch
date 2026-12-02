# Lesson 30: Git and GitHub for contributors

Practise everything here in the lab (lesson 35): `uv run hermes-lite lab init ~/oss-lab`.

## The fork workflow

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

Rules that prevent most git pain:
- **Never commit to `main`** in your fork. `main` should mirror upstream exactly.
- **One branch per PR.** Unrelated changes go on separate branches from `upstream/main`.
- **Branch names say what they are**: `fix/...`, `feat/...`, `docs/...` (most projects, including
  Hermes, ask for this).

## Commits that reviewers like

**Conventional Commits** (Hermes, this repo, and many others):

```
fix(core): keep text that exactly fits in truncate

truncate('hello', 5) returned 'hell…' because the length check used < instead of <=.
Regression from 2b40192 (refactor(core): simplify truncate), found with git bisect.

Fixes #2
```

- Subject: `<type>(<scope>): <imperative summary>`, ≤ 72 chars, no trailing period.
- Body: **why**, not what (the diff shows what). Mention how you found it.
- `Fixes #N` in the body or PR closes the issue on merge.
- **Atomic commits**: each commit does one thing and passes the tests. Some projects squash on
  merge (then the PR title matters most); others keep your commits (then each one must be clean).

## Rewriting your own branch's history (expected, not frowned upon)

Before review, clean up "fix typo", "wip", "address comments" commits:

```bash
git commit --amend                       # change the last commit (message or content)
git rebase -i upstream/main              # reorder / squash / fixup / reword your branch's commits
git commit --fixup <sha> && git rebase -i --autosquash upstream/main   # attach a fix to an earlier commit
git push --force-with-lease              # update your PR; refuses if someone else pushed meanwhile
```

**Golden rule:** rewrite history only on *your* branches. Never force-push `main` or a branch
others build on. `--force-with-lease` instead of `--force`, always.

## Keeping up with upstream: rebase, don't merge

When `upstream/main` moves on:

```bash
git fetch upstream
git rebase upstream/main
# conflict? edit the files, keeping BOTH sides' intent, then:
git add <file> && git rebase --continue          # or: git rebase --abort to start over
<run the tests again>
git push --force-with-lease
```

Most projects want a linear history with your commits on top of current `main`. Hermes's
AGENTS.md says why: "rebase onto main before merging (a squash from a stale branch silently
reverts newer fixes)". Merging `main` into your branch makes review harder; many bots flag it.

**Resolving conflicts well**: understand *both* changes before choosing. The most common conflict
in open source is two PRs adding lines to the same spot (CHANGELOG, a registry list, imports):
usually the answer is "keep both". `git log -p upstream/main -- <file>` shows what upstream changed.
Set `git config --global rerere.enabled true` so git remembers resolutions you've made before.

## Debugging with git

| Need | Command |
|---|---|
| **Which commit introduced this bug?** | `git bisect start <bad> <good>` then `git bisect run <test command>`. Binary search: 1,000 commits take ~10 steps. |
| when was this line written, and why? | `git blame -w -C <file>` → commit → its PR |
| when did this symbol appear or disappear? | `git log -p -S "symbol"` (pickaxe) / `-G "regex"` |
| what changed in this area recently? | `git log --oneline --since=1.month -- <path>` |
| compare my branch with upstream | `git diff upstream/main...HEAD` (three dots: since the branch point) |
| undo anything | `git reflog`: every position HEAD has been in; `git reset --hard <entry>` to go back |

`git bisect run` is the single most underused tool for contributors. A bug report that says
"regressed in commit X" gets fixed fast. The lab plants exactly such a regression.

## Cherry-pick and salvage

`git cherry-pick <sha>` copies a commit onto your branch. Maintainers use it to "salvage" good
parts of abandoned PRs **keeping the original author** (Hermes's rubric asks for "salvage by
cherry-pick so authorship survives"). If you build on someone else's work, cherry-pick, or credit
them with `Co-authored-by: Name <email>` in the commit message.

## GitHub mechanics

- **Draft PRs** for early feedback ("is this the right direction?") without asking for full review.
- **`Fixes #12`** links and auto-closes issues. **`#12`** alone just references.
- **Suggested changes** in review can be applied with one click; batch them.
- **Re-request review** after addressing comments, with a short summary of what changed.
- **CI checks** show on the PR; click through to logs and reproduce failures locally.
- **`gh` CLI**: `gh pr checkout 123` to test someone's PR, `gh pr create`, `gh pr view --web`.

## Exercises (all in the lab)

1. Find the regression for issue #2 with `git bisect run`, without reading the code first.
2. Make three messy commits for issue #1, then turn them into one clean commit with `rebase -i`.
3. Run `hermes-lite lab advance`, rebase, and resolve the CHANGELOG conflict keeping both entries.
4. Break your branch on purpose (`git reset --hard HEAD~3`), then recover it with `git reflog`.
