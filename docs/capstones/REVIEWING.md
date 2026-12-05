# How reviews and help work

This page is for you and for the reviewer. Any Claude session that reviews a capstone or helps
with one follows it; this repository's `CLAUDE.md` points every session here.

There are four kinds of request:

| You say | You get | When |
|---|---|---|
| "Design check-in for capstone N" | Feedback on your DESIGN.md draft before you write code | Day 1-2 of each capstone |
| "I'm stuck on capstone N, milestone M" | The smallest hint that unblocks you, more if needed | Any time |
| "Milestone check-in: capstone N, M3" | A quick check of one milestone against its "Done when" list | Optional, as you go |
| "Review my capstone N submission" | A full review: verdict, scored rubric, findings, interview drill | When you've filled in SUBMISSION.md |

Capstone 7 adds a fifth: "**Pre-review my PR**" before you open a pull request in a real project.

## Giving the reviewer your code

Push to GitHub and give the repository and a commit SHA (or branch):

> Review my capstone 4 submission: github.com/&lt;you&gt;/filings-analyst, commit 9f3c2e1.

A Claude Code session attaches the repository itself. If your repository is private, the Claude
GitHub app needs access to it; the session tells you if it can't reach it. Pasting files or
uploading a zip also works for small questions, but a full review needs the repository so it can
run your code.

## When you're stuck

Say which capstone and milestone, and include:

1. **What you're trying to do** (one sentence).
2. **What you expected and what happened.** Paste the exact error or output.
3. **What you've tried.** Even "I don't know where to start" is useful.
4. **Where the code is**: a repository and branch, or the relevant snippet.

### The hint ladder

You learn most by solving it yourself with just enough help. The reviewer starts at the lowest
rung that could unblock you and climbs only if you're still stuck or you ask for more:

| Rung | What you get | Example (capstone 2: "my logits don't match Hugging Face") |
|---|---|---|
| 1. **Question** | A question that points your attention at the right place | "Which is the first layer where your activations diverge from the reference?" |
| 2. **Concept** | The idea you're missing, and which lesson covers it | "Check how GPT-2 lays out its Conv1D weights compared with a Linear layer. Lesson 13 covers the attention shapes." |
| 3. **Approach** | The approach in prose or pseudocode, not in your code | "Hook the reference model's blocks, compare per block, and transpose `c_attn` before you split q, k, v." |
| 4. **Worked example** | The same technique on a *different*, smaller problem | A 10-line example of comparing activations per layer on a 2-layer toy MLP |
| 5. **Show me** | A fix in your code, explained line by line. Only when you say "show me" | The corrected `load_weights`, then you explain it back, or re-type it from memory |

Two exceptions, where the reviewer just fixes the problem: **environment and tooling problems**
(installing packages, CUDA, Docker, CI configuration, a library's API quirks), because fighting
them teaches nothing; and **anything the spec lists as plumbing**.

The reviewer **diagnoses before hinting**: it reproduces the problem or reads the code first,
because a hint for the wrong cause wastes your time.

## Design check-in

Write DESIGN.md first: components, data flow, the key decisions and the alternatives you
considered. The reviewer checks it against the spec's milestones and asks:

- Does every milestone have a home in this design?
- Which decision would be expensive to change later (storage, concurrency model, interfaces)?
  Is it the right one?
- What will you measure, and is the measurement set up from day 1?
- What's the riskiest part, and can you prototype it first?

You get at most five points, ordered by how much they'd cost you to discover later. You don't get
a redesign; it's your design.

## The full review

### What you submit
Copy [SUBMISSION.md](SUBMISSION.md) into your repository, fill it in, push, and ask for a review
with the commit SHA.

### What the reviewer does
1. **Reads the spec** (`docs/capstones/NN-*.md`) and your SUBMISSION.md.
2. **Clones your repository at the SHA** and follows your README's quickstart exactly as written.
   If the quickstart fails, that's a finding: a recruiter's attempt would fail too.
3. **Runs CI locally**: tests, linter, type checker.
4. **Reproduces your numbers** on a small slice of your benchmark (a few cases, one trial) and
   checks they're consistent with RESULTS.md. Numbers that don't reproduce are a blocking finding.
5. **Checks every milestone's "Done when"** against evidence: a test, a result file, a log, or code
   it read. "Not found" counts as not done.
6. **Reads the code** for correctness bugs, concurrency and failure handling, security, and
   design, in that order of importance.
7. **Checks originality**: compares with the course's `hermes_lite/` for copied code.
8. **Scores the rubric** (the general one in the [capstones README](README.md) plus the spec's
   requirements) and gives a verdict.
9. **Runs the interview drill**: five questions grounded in your code and numbers, asked one at a
   time. You answer; each answer is graded.
10. **Saves the review** to `progress/reviews/capstone-NN-review-K.md` in this repository and
    updates the table in [`progress/README.md`](../../progress/README.md).

### Findings
Each finding has a severity, a location (`file:line`), what's wrong, why it matters, and a
direction for the fix, not the fix itself (rung 3 of the ladder at most, unless you ask).

| Severity | Means | Example |
|---|---|---|
| **Blocking** | Must be fixed to pass | A requirement is missing; results don't reproduce; secrets in git history; copied code |
| **Major** | Would come up in an interview or break for real users | A race condition; retries on non-idempotent requests; no baseline in the results |
| **Minor** | Worth fixing | Missing test for an edge case; unclear naming; a vague README section |
| **Nit** | Taste | Formatting, small refactors |

The review also lists **what's good**, specifically. Knowing what to keep matters as much as
knowing what to change.

### Review report format

```markdown
# Capstone N review K: <project name>

Repository: <url> @ <sha> · Date: <date> · Verdict: **Revise | Pass | Portfolio-ready** · Score: NN/100

## Summary
Two or three sentences: what works, the single most important thing to fix.

## Scores
| Area | Score | Notes |
|---|---|---|
| Requirements | /35 | |
| Measurement | /20 | |
| Engineering quality | /20 | |
| Design thinking | /15 | |
| Presentation | /10 | |

## Milestones
| Milestone | Status | Evidence |
|---|---|---|
| M1 ... | done / partial / missing | test name, results file, or what's missing |

## Reproduction
Commands run, what happened, and whether the numbers matched.

## Findings
### Blocking
1. `path/file.py:42`: what's wrong. Why it matters. Direction for the fix.
### Major
### Minor
### Nits

## What's good

## Interview drill
1. Question · your answer (summary) · grade and what a strong answer adds
...

## Next steps
An ordered list. For a Pass: what would make it Portfolio-ready.
```

## Re-reviews

After you revise, ask for a re-review with the new SHA. The reviewer checks the previous review's
findings first (fixed, partly fixed, not fixed), then looks at what changed. You don't get a fresh
round of nits on code that hasn't changed.

## Rules the reviewer follows

- **Never writes your solution code** unless you ask with "show me" or the problem is environment
  or plumbing (see above). Never commits to your capstone repository unless you ask.
- **Honest scores.** No grade inflation: a Pass should mean something to you.
- **Specific over general.** "Line 88 retries a POST that isn't idempotent" beats "consider error
  handling".
- **Measures before judging performance.** It runs your code; it doesn't guess.
- **Asks when unsure** whether something is a bug or a decision you made on purpose, and checks
  DESIGN.md first.
