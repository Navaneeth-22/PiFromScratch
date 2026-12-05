# Lesson 28: How open source actually works

Writing good code is necessary but not enough to contribute. Most rejected pull requests are rejected
for reasons that have nothing to do with code quality: they solve the wrong problem, duplicate work
someone else is doing, are too big to review, ignore the project's conventions, have no tests, or
their author disappears when asked a question. This part of the course (lessons 28-35) teaches the
other half of the job: working *inside someone else's project*, where you don't make the decisions
and your work is only useful if someone else agrees to take responsibility for it.

That skill transfers directly to a job. Joining a company is joining a large codebase with
conventions you didn't choose, reviewers who are busy, and history you don't know. Open source is
the place where you can practise it in public, with a record an interviewer can read.

## What you'll learn

- Who does what in an open-source project, and the economics of maintainer time that shape every rule.
- The life of a contribution, from noticing a problem to a release.
- Governance models and how to find out who actually decides.
- Licences: what each family allows, compatibility, CLAs and DCO sign-offs.
- The files that state a project's rules, read in a ten-minute reconnaissance routine.
- What maintainers want and reject, with concrete examples.
- How to communicate on issues, and how to use AI assistance without burning trust.

## 1. Who's who

| Role | What they do | What they need from you |
|---|---|---|
| **Maintainers** | set direction, review and merge, cut releases, handle security reports; usually overloaded, often unpaid | small, focused, tested changes that are easy to say yes to |
| **Core contributors** | regulars with deep context, sometimes with review or triage rights | respect for existing design decisions; questions before rewrites |
| **Contributors** | anyone sending a pull request: you | |
| **Users and issue reporters** | report bugs, ask for features, answer each other's questions | reproducible reports; searching before posting |
| **Bots** | CI, linters, triage labels, stale-issue closers, CLA checks, dependency updates | follow their instructions exactly; they aren't negotiable |

### The economics: maintainer time is the scarcest resource

A rough picture of a mid-sized project: three maintainers with perhaps five spare hours a week each,
fifteen hours in total. In a week they receive 30 issues and 20 pull requests, and also need to fix
their own bugs, cut a release and answer a security report.

<!-- figures: worked -->
```
a PR that needs 10 minutes of review    → 20 of them fit in 3.3 hours: they get merged
a PR that needs 2 hours of review       → 20 of them would need 40 hours: most wait forever
```
<!-- /figures -->

The 2-hour PR isn't rejected because it's bad. It's rejected, or more often silently ignored, because
reviewing it costs more than the project can afford, and *merging* it costs even more: once it's in,
the maintainers own it, fix its bugs and answer questions about it for years. Every practice in these
lessons is about one thing: **lowering the cost of saying yes.** Small diffs, tests that prove the
fix, descriptions that explain why, conventions followed so reviewers don't have to comment on style,
and quick, polite responses to feedback.

## 2. The life of a contribution

```
notice a problem ─► search existing issues/PRs ─► open or comment on an issue ─► agree on approach
                                                                                        │
release ◄── merge ◄── address review ◄── open a small PR ◄── branch, fix, test ◄────────┘
```

The step people skip is the conversation *before* the code. For a typo or an obvious bug with a
reproduction, going straight to a PR is fine. For anything that adds a feature, changes behaviour,
adds a dependency or touches the design, open an issue first: "I'd like to fix X by doing Y; does that
fit?" Ten minutes of discussion can save you two days of work on something the maintainers would have
told you they don't want, or that someone else is already halfway through.

## 3. Governance: who actually decides

| Model | Examples | How decisions happen | What it means for you |
|---|---|---|---|
| **BDFL or small core team** | most projects, including Hermes Agent (Nous Research maintainers decide) | the maintainers' judgement | read their stated priorities; they're the rubric |
| **Foundation-governed** | Apache, Linux Foundation, CNCF, Python Software Foundation projects | written processes, RFCs, votes, committers | follow the process; expect a CLA and slower but predictable decisions |
| **Company-led open source** | React, PyTorch, many AI tools | the company's roadmap, partly private | large changes need buy-in from employees; small fixes are welcome |

Large changes everywhere go through **discussion first**: an issue, a GitHub Discussion, a design
document or a formal RFC (request for comments). Python's PEPs, Rust's RFCs and Kubernetes' KEPs are
all versions of the same idea: agree on the design in prose, where changing your mind is cheap, before
anyone writes code, where it's expensive.

How to find out who decides in a project you don't know: look at who merges pull requests (the
"merged by" line on recent PRs), read `GOVERNANCE.md` or `MAINTAINERS` if they exist, and check
`CODEOWNERS`, which maps paths to the people who must approve changes to them.

## 4. Licences

You need to know enough to avoid two mistakes: putting code where its licence doesn't allow it, and
being surprised by what your contribution allows others to do.

| Licence | Family | Practical meaning |
|---|---|---|
| MIT, BSD, ISC | permissive | do anything, including in closed-source products; keep the copyright notice. Hermes Agent and this repository are MIT. |
| Apache-2.0 | permissive + patent grant | like MIT, plus contributors explicitly license any patents their contribution uses, and lose that licence if they sue over it |
| MPL-2.0 | weak copyleft, per file | modified MPL files must stay MPL and be shared; you can combine them with closed code |
| GPL-3.0 | strong copyleft | if you distribute a work that includes GPL code, the whole work must be GPL with source available |
| AGPL-3.0 | strong copyleft + network | as GPL, and offering the software to users *over a network* counts as distribution |

### Compatibility in one rule

Code can flow from more permissive to less permissive, not the other way:

```
MIT/BSD ──► Apache-2.0 ──► GPL-3.0 ──► AGPL-3.0        (allowed direction)
GPL code ──✗──► an MIT project                         (not allowed: the result would have to be GPL)
```

So: copying a helper from an MIT project into a GPL one is fine (keep the notice). Copying a function
from a GPL project into an MIT project like this one is not, however small or useful it is. When in
doubt, reimplement from the idea rather than the code, or ask.

**Inbound = outbound.** Unless a project says otherwise, your contribution is licensed under the
project's licence. This repository's CONTRIBUTING.md states it: "By contributing you agree that your
contributions are licensed under the MIT License."

### CLA vs DCO

Some projects need more than the implied inbound licence:

- **CLA** (Contributor License Agreement): a legal agreement you sign once, usually through a bot
  that comments on your first PR. It typically grants the project (often a company or foundation)
  broad rights to your contribution, sometimes including relicensing.
- **DCO** (Developer Certificate of Origin): a lighter statement that you have the right to submit
  the code. You certify it on every commit with `git commit -s`, which appends:

```
Signed-off-by: Your Name <you@example.com>
```

A DCO check in CI fails if any commit lacks it. The fix is `git commit --amend -s` for the last commit,
or `git rebase --signoff main` for all of them (lesson 30).

### Code you didn't write

Pasting from Stack Overflow (licensed CC BY-SA, which isn't compatible with every project), from
another project, or from AI output you can't vouch for, can create licence problems for the project.
Check the project's policy, and when you can't trace where a snippet came from, write it yourself.

## 5. The files that state the rules

Read these **before** writing code, in this order:

1. **`README.md`**: what the project is for, *and what it isn't*. Many rejected feature requests are
   answered by a "non-goals" section.
2. **`CONTRIBUTING.md`**: workflow, priorities, conventions. The single most important file.
3. **`AGENTS.md` / `CLAUDE.md` / `.cursorrules`**: instructions written for AI coding agents. They're
   newer, and often the *most precise* statement of a project's invariants, because they were written
   for a reader that can't ask a colleague. Hermes Agent has one at the root and more per area (lesson 34).
4. **`CODE_OF_CONDUCT.md`** and **`SECURITY.md`**: how to behave, and how to report vulnerabilities
   privately. Never put a vulnerability in a public issue.
5. **`.github/PULL_REQUEST_TEMPLATE.md`** and **`.github/ISSUE_TEMPLATE/`**: what reviewers will
   check, as a checklist.
6. **CI configuration** (`.github/workflows/`): what must pass. Run the same commands locally.
7. **Recent merged PRs**: the real standard, as opposed to the written one.

### Worked example: reading this repository's rules

This repository has a complete set (everything above except an agent-instructions file). Here's what
a careful contributor extracts from each, in about ten minutes:

<!-- figures: reference -->
| File | What it tells you | Consequence for your PR |
|---|---|---|
| `CONTRIBUTING.md` priorities | bug fixes and clarity first; new lessons need an issue first | don't open a surprise 500-line lesson PR |
| `CONTRIBUTING.md` testing rules | behaviour not implementation; regression test that fails without the fix; inject time; no network | a fix without a failing-first test will get a review comment |
| `CONTRIBUTING.md` commits | Conventional Commits with a fixed list of scopes; branch from `upstream/main`; rebase, don't merge | `fix(rag): skip empty chunks when indexing`, on branch `fix/empty-chunks` |
| `CONTRIBUTING.md` docs rule | "If you change code a lesson explains, update that lesson in the same PR" | a code change can be blocked by a missing doc change |
| PR template | checklist: check.sh, tests, docs, CHANGELOG, single concern | fill every box honestly; unchecked boxes are review comments waiting to happen |
| `.github/workflows/ci.yml` | ruff, mypy on `hermes_lite`, pytest, on Python 3.11 and 3.13 | test on the older Python too; `./scripts/check.sh` runs the same steps |
| `.pre-commit-config.yaml` | whitespace, YAML, merge markers, large files, private keys, ruff | install it and most nits never reach a reviewer |
| `SECURITY.md` | private reporting; what counts (policy bypasses, secret leaks) and what doesn't | a redaction bypass goes to private reporting, not an issue |
<!-- /figures -->

That table is the output of reconnaissance. Every row prevents a review round trip.

### Reading recent merged PRs from the command line

```bash
# the last 20 closed PRs, with whether and when they were merged
gh api 'repos/OWNER/REPO/pulls?state=closed&per_page=20' \
  --jq '.[] | [.number, (.merged_at // "not merged"), .title] | @tsv'
```

Look at the size of merged PRs (most are small), how their descriptions are written, how long review
took, and what the review comments ask for. Closed-but-not-merged PRs are just as instructive: the
closing comment usually says why.

## 6. What maintainers want, and what they reject

Hermes Agent writes its contribution rubric down explicitly, and it's a good model of what most
maintainers think. With an example of each:

**Wanted**

| Kind | Example |
|---|---|
| Real bug fixes with a reproduction on `main` | "On main, `read_file` of a 0-byte file raises; here's the command; here's the fix and a test." |
| Fixes that cover the whole class of bug | the same off-by-one exists in `read_file` and `search_files`; fix both |
| Tests of behaviour contracts | "a 429 with Retry-After is retried after that delay" |
| Refactors that make code easier to work in | extracting a duplicated parser used in three places, with no behaviour change |
| Extending existing code before duplicating it | adding a parameter to an existing tool instead of writing a near-copy |

**Rejected even when well built**

| Kind | Example | Why |
|---|---|---|
| Speculative hooks nobody uses | "a plugin hook here in case someone needs it" | unused code still has to be maintained |
| New configuration knobs | an env var for a behaviour that should just be right | each knob doubles the states to test and support |
| New core features when a mechanism exists | a new tool that a skill could provide | grows the core instead of using extension points |
| "Fixes" that break the feature they secure | disabling a check that had false positives | the check existed for a reason |
| Tests that snapshot data expected to change | `assert len(tools) == 11` | breaks on every legitimate addition |
| Plugins that reach into core files | monkey-patching internals | breaks on the next refactor |

The general principle: **the smallest change that solves a real, demonstrated problem, in the style
the project already uses.**

## 7. Communicating

Most of open source is written communication with people you've never met, who are busy, in different
time zones, sometimes in their second language.

### Claiming work

```
Bad:   "Can I work on this?"   (then nothing for three weeks)

Good:  "I'd like to take this. My plan: make read_file detect binary content by checking the first
        8 KB for NUL bytes and return an error naming the file type, plus a test with a small PNG.
        I expect to open a PR by Friday. Does that approach fit?"
```

The good version states an approach the maintainer can correct before you build it, and a time frame
after which others can assume you've dropped it. If you can't finish, say so: "I won't get to this;
unassigning myself" is a gift to the next person.

### Reporting a bug

A useful report has: what you did (exact command), what you expected, what happened (full error),
and your environment (OS, version, commit). This repository's issue template asks for exactly these,
and requires a minimal reproduction. "It doesn't work" can't be acted on; a five-line reproduction
often gets fixed the same day.

### Tone

Be specific and assume good faith. Maintainers who close your issue as "won't fix" usually have
context you don't. Ask what it is. Never demand timelines from volunteers.

## 8. AI-assisted contributions

Projects now have explicit policies. Some welcome AI assistance with disclosure, some ban AI-generated
pull requests outright, and most require that **you understand and can defend every line**. This
repository's rule: "AI-assisted contributions are welcome if you understand and have verified every
line. Say in the PR description which parts were AI-assisted."

Maintainers can spot unreviewed AI output quickly: plausible but verbose, subtly wrong, solving a
slightly different problem than the issue, ignoring the project's conventions, with a description that
summarises the diff instead of explaining the reasoning. It costs the reviewer time and costs you
trust, and trust is what gets your next PR reviewed quickly.

Rules for this course and for real projects:

- Read the policy (CONTRIBUTING.md, AGENTS.md) and follow it.
- Use AI to explore and draft. **You** verify, test, minimise and explain.
- Disclose AI assistance when the project asks, and when in doubt.
- Never submit a change you couldn't explain in review without the AI.

## Common mistakes

- **Coding before asking** on anything bigger than an obvious fix.
- **Not searching first**, and duplicating an open PR.
- **Claiming an issue and going silent.**
- **One PR doing three things.** Each is fine alone; together they're unreviewable.
- **Ignoring the PR template and CI.** The bot comments become the review.
- **Copying code with an incompatible licence**, including from Q&A sites.
- **Arguing with a design decision** in a PR instead of asking about it in an issue.

## Key takeaways

- Maintainer time is the scarce resource; every good practice lowers the cost of saying yes.
- Talk before you code for anything that isn't an obvious fix.
- Licences flow from permissive to restrictive; GPL code can't go into an MIT project.
- CONTRIBUTING.md, the PR template, CI config and recent merged PRs are the real rules; read them first.
- You own every line you submit, whether or not an AI helped write it.

## Interview questions

1. **Why do well-written PRs get rejected or ignored?** Review and long-term maintenance cost more than
   the maintainers can afford, the change wasn't wanted, it duplicates work, or it ignores conventions.
   Lower the cost of saying yes.
2. **What's the difference between MIT, Apache-2.0 and GPL, and can you copy GPL code into an MIT
   project?** Permissive; permissive plus patent grant; strong copyleft requiring derivatives to be GPL.
   No: the combined work would have to be GPL.
3. **What's a DCO and how do you satisfy it?** A per-commit certification that you have the right to
   submit the code, via `Signed-off-by` from `git commit -s`; fix missing ones with `--amend -s` or
   `rebase --signoff`.
4. **You want to add a feature to a project you don't maintain. What do you do first?** Read the README,
   CONTRIBUTING and recent PRs, search issues, open an issue describing the problem and proposed approach,
   and wait for agreement before building.
5. **What's your position on AI-assisted contributions?** Follow the project's policy, disclose, and only
   submit what you've verified and can defend line by line.

## Exercises

1. Pick three projects you use. For each, find in under ten minutes: licence, CLA/DCO requirement,
   branch naming, commit convention, test command, who merges PRs, and how to report a security issue.
2. Read the last 10 merged PRs of one project with the `gh api` command above. What do their descriptions
   have in common? What's the median size (lines changed)? Median time from open to merge?
3. Find one PR that was closed without merging and write two sentences on why. Could the author have
   known in advance?
4. Write an `AGENTS.md` for this repository: the invariants an AI agent must respect (tools never raise
   into the loop, tests use the fake LLM, lessons updated with code). Compare it with CONTRIBUTING.md.
5. Rewrite this comment into a good claim: "hey can i do this one".

Next: [Lesson 29: Reading an unfamiliar codebase](29-reading-codebases.md)
