# Lesson 33: The pull request lifecycle

From "I'd like to help" to "merged". The code is often the easy part. What decides whether a PR lands
is everything around it: whether it was the right thing to build, whether anyone else was already
building it, how easy it is to review, how its author handles feedback, and whether it stays mergeable
while it waits.

This lesson walks the whole lifecycle in nine stages, with the artefacts you produce at each one: the
claiming comment, the self-review, the description, the replies to review comments, the nudge. Each has a
good and a bad version, and the difference is mostly about respecting the reviewer's time (lesson 28's
economics).

## What you'll learn

- How to choose a first issue, and why small is strategic, not timid.
- How to search for duplicates in issues, PRs *and* the code.
- How to propose an approach before building, with a worked comment.
- How to self-review a diff before anyone else sees it.
- How to write a PR description a reviewer can understand without opening the diff.
- How to read review comments (blocking, suggestion, nit, question) and respond to each.
- How to wait, nudge, rebase, accept rejection, and review other people's PRs.

## 1. Choose what to work on

- **Start where you're a user.** Bugs you hit yourself are the best first contributions: you already have
  the reproduction, the motivation and the knowledge of how the feature is used.
- **Labels.** `good first issue`, `help wanted`, `bug`, `docs`. Sort by recently updated; skip issues that
  already have five people asking "can I take this?" and issues nobody has touched in two years (they may
  be quietly unwanted).
- **Docs and tests count.** Fixing a confusing explanation or adding a missing test is a real contribution,
  and the lowest-risk way to learn a project's review process. In this repository, "wrong explanations count
  as bugs" (CONTRIBUTING.md priority 1).
- **Pick small.** Your first PR should be well under ~100 changed lines.

Why small is strategic: review quality falls as diff size grows. Reviewers can hold a small change in their
head and check it carefully; a large one gets skimmed, delayed or bounced back with "please split this".
A small first PR also teaches you the project's process (CI, templates, bots, reviewer habits) when the
stakes are low. The second PR goes much faster.

## 2. Search first

Hermes Agent's CONTRIBUTING puts it plainly: "duplicates are common here". Before writing code, search in
three places:

```bash
gh search issues --repo NousResearch/hermes-agent "<terms>"
gh search prs --repo NousResearch/hermes-agent --state all "<terms>"     # merged and closed too!
rg -n "<capability>" .        # "the issue tracker can lag the code": it may already be implemented
```

- **Open PRs** might already fix it. If one does, **review or help with that PR** instead of opening a
  competing one. Two PRs for the same bug cost the maintainer twice the review and force them to reject
  someone.
- **Closed PRs** might show the maintainers rejected this approach before, and why.
- **The code** might already do it: issues stay open after fixes land more often than you'd think.

Search with several phrasings: the error message, the function name, the user-facing symptom.

## 3. Talk before you build (for anything non-trivial)

Comment on the issue with what you plan to do and how. For features, wait for a maintainer to agree on the
approach. Ten minutes of discussion beats ten hours of code in the wrong direction.

> I'd like to fix this. Repro on main: `slugify("a  b")` → `"a--b"`. The cause is `core.py:12`
> appending a separator per whitespace character. Plan: collapse runs of separators with a regex
> and add parametrized tests for spaces, underscores and punctuation. OK?

What makes it good:

- **Reproduction on main**: the maintainer knows it's real and current.
- **The cause, with a line**: you've done the investigation (lesson 31), so the fix is likely right.
- **The plan in one sentence**: easy to approve or redirect ("use `re.sub`, but keep `sep` working").
- **A question at the end**: it invites a decision.

For a typo or an obvious one-line bug, skip this and open the PR directly. For anything that adds a
parameter, a dependency, a config key or a feature, ask first.

## 4. Build the smallest correct change

- **One logical change.** The refactor you noticed, the typo two files over and the bug you're fixing are
  three PRs. Each is easy to review alone; together they're a puzzle.
- **Follow lessons 31-32**: failing test first, the project's checks locally, docs and changelog.
- **Stay on your branch's scope.** If you find another bug while working, write it down and open an issue.

### Self-review

Before opening the PR, read your own diff top to bottom, as a reviewer would:

```bash
git diff upstream/main...HEAD --stat     # which files? any surprises?
git diff upstream/main...HEAD            # every line
```

What you'll find, almost every time:

| Leftover | Example |
|---|---|
| debug output | `print("HERE", x)`, `breakpoint()` |
| stray files | `notes.txt`, `.DS_Store`, a scratch script |
| unrelated changes | your editor reformatted an import block; a whitespace-only hunk |
| commented-out code | the old implementation "just in case" |
| missing pieces | the test exists but the CHANGELOG entry doesn't; the docstring describes the old behaviour |

The lab's maintainer bot (lesson 35) checks for most of these automatically. Real reviewers check for them
too, just less politely after the fifth time.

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

The test for a good description: **a reviewer understands the change without opening the diff**, and knows
what to look at carefully when they do. Include:

- **why** (link the issue; one sentence of motivation),
- **how** at the level of decisions, not a line-by-line narration of the diff,
- **how you verified it**, including "fails on main, passes here" for bug fixes,
- **anything surprising**: a trade-off, a behaviour change, something you weren't sure about,
- **platforms tested**, if the change touches files, processes or terminals,
- **AI assistance**, if the project asks (this repository does).

A bad description is "Fixed the bug" or a bullet list generated from the diff. It forces the reviewer to
reverse-engineer your reasoning, which is exactly the cost you're trying to remove.

### Draft PRs

Open a **draft** when you want early feedback on direction ("is this structure OK before I write the
tests?"). Say what feedback you want. Mark it ready for review only when it's complete and CI is green.

## 6. CI and review

### CI first

- **CI fails?** Read the log, reproduce locally, fix, push. Don't ask a maintainer to look at a red PR.
- **A flaky failure unrelated to your change?** Say so in a comment with a link to the failing log. Don't
  silently re-run until it's green: that hides a real problem from the maintainers.

### Reading review comments

Reviewers use conventions (sometimes explicit prefixes) to signal how much a comment matters:

| Kind | Looks like | What to do |
|---|---|---|
| **Blocking** | "This breaks X when Y", "needs a test for Z" | fix it, or discuss; the PR won't merge until resolved |
| **Suggestion** | "Consider using `re.sub` here", a GitHub suggested change | usually adopt it; if you disagree, explain once |
| **Nit** | "nit: trailing period", "nit: name this `sep`" | fix it quickly; don't argue about nits |
| **Question** | "Why not handle this in the caller?" | answer in the thread; if the answer belongs in the code, add a comment there too |

### Responding

**Respond to every comment**: fix it ("Done in 3f2a1b0"), or explain why not. Reviewers re-read threads,
and an unanswered comment looks ignored.

```
Reviewer: Why a regex instead of fixing the loop?

Bad:  "Regex is better."

Good: "The loop needed state to remember whether the last character was a separator, which is what
       caused the bug. `re.sub(r'[^a-z0-9]+', sep, text)` expresses 'runs of non-alphanumerics become one
       separator' directly. Happy to switch back to a loop if you prefer it for readability."
```

- **Reviews are about the code, not about you.** Thank reviewers; they're spending scarce time on your work.
- **Disagreeing.** Explain your reasoning once, with evidence (a test, a benchmark, a link). If the maintainer
  still prefers another way, do it their way. It's their project to maintain for years.
- **Push follow-ups as new commits during review**, so the reviewer can see exactly what changed since they
  last looked, unless the project asks for force-pushes. Squash at the end if the project wants one commit.
- **Resolve threads only when the reviewer would agree** they're resolved. Some projects want the reviewer to
  resolve their own threads.
- **Re-request review** with a one-line summary: "Addressed all comments: switched to `re.sub`, added a test
  for underscores, updated the README example."

## 7. Waiting, nudging, and closure

### Waiting

Maintainers are busy. A PR with no response for a week isn't being ignored on purpose. Wait a week or two,
then nudge once, politely, with something that makes the review easier:

> Friendly ping: rebased on main, CI is green, and I'm happy to make changes or split this if it helps.

Never ping daily, and never in several channels at once (issue, PR, chat, email).

### Staying mergeable

While you wait, upstream moves. When your PR shows conflicts, rebase onto `upstream/main`, re-run the
tests, and push with `--force-with-lease` (lesson 30). A PR that's green and conflict-free is one click to
merge; one with conflicts goes to the back of the queue.

### Rejection

Rejection is normal, and usually not about quality: out of scope, superseded by another PR, wrong approach
for the project's direction, or the maintainers can't commit to maintaining it. Ask what would be accepted
instead, and learn from it. A closed PR with a polite, useful discussion still builds your reputation with
the maintainers. An argumentative one burns it.

### After merge

Delete your branch, sync your fork's `main` with upstream, and look at the next issue in the same area. You
now know that code better than most people, so your second PR there will be faster and better.

## 8. Writing good issues

When you find a bug you won't fix yourself, a great report is a contribution:

```markdown
### truncate cuts text that exactly fits the width

`truncate("hello", 5)` returns `"hell…"`; expected `"hello"` (the text already fits).

    python -c "from textkit.core import truncate; print(truncate('hello', 5))"

textkit 0.3.0 (commit fb0f0ec), Python 3.12, macOS 15.
Worked in 0.2.0. `git bisect` points to 2b40192 (refactor(core): simplify truncate).
```

- **A title that states the problem**, not "bug in truncate".
- **A minimal, copy-pasteable reproduction** with expected vs actual.
- **Version or commit, OS, language version** (Hermes asks for `hermes --version` and the full traceback).
- **What you already tried**, and for regressions the last good version, or better, the bisected commit.

Security vulnerabilities go through the private channel in SECURITY.md, never a public issue.

## 9. Review other people's PRs

The fastest way to learn a codebase and earn maintainer trust. Check out an open PR, run it, try the edge
cases, and leave a specific, kind review:

```bash
gh pr checkout 123
./scripts/check.sh
```

> Tested on macOS 15: works, and the new tests fail on main as expected. One edge case: `slugify('')` now
> raises `IndexError`; maybe return `''`? Also a nit: the README example still shows the old output.

That review tells the maintainer the PR was tested, on which platform, found a real bug, and caught a docs
gap. It reduces their work, which is the most valuable thing a contributor can do. Maintainers notice
people who do this, and those people tend to get triage rights, then review rights.

## Common mistakes

- **No search**, then a duplicate PR.
- **Building a feature before agreeing on it.**
- **A first PR of 800 lines.**
- **Skipping self-review**, so the reviewer finds your `print("HERE")`.
- **A description that narrates the diff** instead of explaining the reasoning.
- **Ignoring comments**, arguing about nits, or resolving threads the reviewer didn't agree with.
- **Pinging daily**, or letting the PR rot in conflicts.
- **Taking rejection personally.**

## Key takeaways

- Small, searched-for, agreed-on changes get merged; surprises don't.
- Self-review the diff before anyone else sees it.
- Describe what, why, how verified, and anything surprising; the reviewer shouldn't need the diff to follow it.
- Answer every review comment; fix nits, discuss blockers once with evidence, then defer to the maintainer.
- Keep the PR green and mergeable; nudge once after a week or two.
- Reviewing other people's PRs is the fastest way to earn trust.

## Interview questions

1. **Tell me about a pull request you're proud of.** Problem, how you found the cause, the approach and
   alternatives, how you proved it (test red on main), what reviewers asked for, what you learned.
2. **A reviewer asks for a change you think is wrong. What do you do?** Explain once with evidence; if they
   still prefer their way and it's their codebase, do it their way; save the disagreement for an issue if
   it matters more broadly.
3. **How do you make a large change reviewable?** Discuss the design first, split it into a sequence of
   small PRs that each make sense and pass tests (refactor first, then behaviour), and describe the plan.
4. **Your PR has had no response for three weeks. What do you do?** Make sure it's green and rebased, then
   one polite ping offering to make changes or split it; ask in the project's preferred channel if there's
   still nothing.
5. **What makes a good bug report?** A specific title, a minimal reproduction with expected vs actual,
   environment and version, and for regressions the last good version or bisected commit.

## Exercises

1. Open a real issue on this repository (or on your fork) using the bug report template for something you
   found in the course.
2. Do the full lifecycle for a "good first issue" from this repository's CONTRIBUTING.md against your own
   fork: comment, branch, test, self-review, PR with the template, address your own review, merge.
3. Find an open PR in a project you use, test it locally, and leave a review comment in the style of
   section 9.
4. Take a PR description you've written before (anywhere) and rewrite it with the section 5 structure.
   What did the old one leave out?
5. Write replies to three review comments on an imaginary PR: a blocking bug, a suggestion you disagree
   with, and a nit.

Next: [Lesson 34: Contributing to Hermes Agent](34-contributing-to-hermes.md)
