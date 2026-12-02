# Lesson 33: The pull request lifecycle

From "I'd like to help" to "merged". The code is often the easy part.

## 1. Choose what to work on

- **Start where you're a user.** Bugs you hit yourself are the best first contributions: you
  have the reproduction and the motivation.
- **Labels:** `good first issue`, `help wanted`, `bug`, `docs`. Sort by recently updated; avoid
  issues with five people already commenting "can I take this?".
- **Docs and tests count.** Fixing a confusing doc or adding a missing test is a real
  contribution and an easy way to learn the review process.
- **Pick small.** Your first PR should be under ~100 changed lines. You're learning the process,
  not proving yourself.

## 2. Search first

Hermes's CONTRIBUTING puts it plainly: "duplicates are common here". Before writing code:

```bash
gh search issues --repo NousResearch/hermes-agent "<terms>"
gh search prs --repo NousResearch/hermes-agent --state all "<terms>"     # merged and closed too!
rg -n "<capability>" .        # "the issue tracker can lag the code": it may already be implemented
```

If an open PR already addresses it, **review or help with that PR** instead of opening a competing one.

## 3. Talk before you build (for anything non-trivial)

Comment on the issue: what you plan to do and how, in a few lines. For features, wait for a
maintainer to agree on the approach. Ten minutes of discussion beats ten hours of code in the
wrong direction. Good comment:

> I'd like to fix this. Repro on main: `slugify("a  b")` → `"a--b"`. The cause is `core.py:12`
> appending a separator per whitespace character. Plan: collapse runs of separators with a regex
> and add parametrized tests for spaces, underscores and punctuation. OK?

## 4. Build the smallest correct change

- One logical change. Separate PRs for the refactor you noticed and the bug you're fixing.
- Follow lessons 31-32: failing test first, run the project's checks locally, docs and changelog.
- Before opening: read your own diff top to bottom (`git diff upstream/main...HEAD`). You'll find
  leftover prints, stray files and unrelated formatting every time.

## 5. Write the PR description

Use the project's template. If there isn't one:

```markdown
## What and why
`slugify` emitted one separator per whitespace/punctuation character, so "a  b" became "a--b" (#1).
It now collapses runs of separators into one.

## How
`core.py`: replace the character loop's separator handling with a single regex pass. The custom
`sep` argument (added in v0.3.0) still works.

## Testing
- New parametrized regression test `test_collapses_separators` (fails on main, passes here)
- Full suite: `python -m unittest discover -s tests -t .`
- Manually: `slugify("rock & roll") == "rock-roll"`

Fixes #1
```

A reviewer should understand the change **without opening the diff**. Mention anything
surprising, any trade-off you chose, platforms tested, and AI assistance if the project asks.

## 6. CI and review

- **CI fails?** Read the log, reproduce locally, fix, push. Don't ask the maintainer to look at
  a red PR. Flaky unrelated failure? Say so with a link to the log; don't silently re-run until green.
- **Reviews are about the code, not about you.** Thank reviewers, respond to *every* comment
  (fix it, or explain why not), and resolve threads only when the reviewer would agree.
- **Disagreeing:** explain your reasoning once, with evidence; if the maintainer still prefers
  another way, do it their way. It's their project to maintain for years.
- **Push follow-ups as new commits during review** (easier to re-review), unless the project
  asks for force-pushes; squash at the end if they want.
- **After changes:** re-request review with a one-line summary ("Addressed all comments:
  switched to `re.sub`, added a test for underscores").

## 7. Waiting, nudging, and closure

- Maintainers are busy. Wait a week or two before a polite ping ("Friendly ping: rebased on
  main, CI is green, happy to make changes."). Never ping daily or in multiple channels.
- Keep your PR mergeable: rebase when upstream moves (lesson 30).
- **Rejection is normal.** Out-of-scope, superseded, wrong approach. Ask what would be accepted
  instead, and learn from it. A closed PR with a polite, useful discussion still builds reputation.
- After merge: delete your branch, sync your fork's `main`, and look at the next issue in that
  area. You now know that code better than most people.

## 8. Writing good issues

When you find a bug you won't fix yourself, a great report is a contribution:

- title that states the problem (`truncate cuts text that exactly fits the width`);
- minimal reproduction (copy-pasteable), expected vs actual;
- version/commit, OS, Python version (Hermes asks for `hermes --version` and the full traceback);
- what you already tried; if it's a regression, the last good version (or the bisected commit!).

Security vulnerabilities go through the private channel in SECURITY.md, never a public issue.

## 9. Review other people's PRs

The fastest way to learn a codebase and earn maintainer trust: check out an open PR
(`gh pr checkout 123`), run it, test the edge cases, and leave a specific, kind review ("Tested on
macOS 15: works. One edge case: `slugify('')` now raises; maybe return `''`?"). Maintainers notice
contributors who reduce their review load.

## Exercises

1. Open a real issue on this repository (or on your fork) using the bug report template for
   something you found in the course.
2. Do the full lifecycle for a "good first issue" from this repo's CONTRIBUTING.md against your
   own fork: comment, branch, test, PR with the template, self-review, merge.
3. Find an open PR in a project you use, test it locally, and leave a useful review comment.
