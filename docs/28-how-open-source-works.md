# Lesson 28: How open source actually works

Writing good code is necessary but not sufficient to contribute. Most rejected PRs are rejected
for reasons that have nothing to do with code quality: wrong problem, duplicate work, too big,
ignored conventions, no tests, unresponsive author. This part of the course (lessons 28-35) teaches
the other half: working *inside someone else's project*.

## Who's who

| Role | What they do | What they need from you |
|---|---|---|
| **Maintainers** | decide direction, review and merge, release; usually overloaded, often unpaid | small, focused, tested PRs that are easy to say yes to |
| **Core contributors** | regulars with deep knowledge, sometimes review rights | respect for existing design decisions |
| **Contributors** | anyone sending a PR (you) | |
| **Users / issue reporters** | report bugs, request features | |
| **Bots** | CI, linters, triage, stale-issue closers, CLA checks | follow their instructions exactly |

The economics drive everything: **a maintainer's time is the scarcest resource in the project.**
A PR that takes 5 minutes to review gets merged; a PR that takes 2 hours waits forever. Every
practice in these lessons is about lowering the cost of saying yes.

## Governance models

- **BDFL / small core team** (most projects, including Hermes Agent: Nous Research maintainers
  decide). Read their stated priorities; they're the rubric.
- **Foundation-governed** (Apache, Linux Foundation, CNCF, PSF): formal processes, RFCs, voting,
  often a CLA.
- **Company-led open source** (React, PyTorch, many AI tools): a roadmap you can't see fully;
  large changes need buy-in first.

Large changes everywhere go through **discussion first**: an issue, a GitHub Discussion, or an
RFC/design doc. Code is the last step, not the first.

## Licenses (what you must know)

| License | Type | Practical meaning |
|---|---|---|
| MIT, BSD, ISC | permissive | do anything, keep the notice. Hermes Agent and this repo are MIT. |
| Apache-2.0 | permissive + patent grant | like MIT plus explicit patent licence; common in companies |
| MPL-2.0 | weak copyleft (file-level) | modified files stay MPL |
| GPL-3.0, AGPL-3.0 | strong copyleft | derivatives must be GPL; AGPL also covers network use |

Contributor rules: **don't paste code from a project with an incompatible licence** (GPL into an
MIT project), and don't paste from Stack Overflow or AI output you can't vouch for without
checking the project's policy. "Inbound = outbound": your contribution is licensed under the
project's licence.

**CLA vs DCO.** Some projects require a Contributor License Agreement (sign once, often via a
bot) or a Developer Certificate of Origin: every commit signed off with `git commit -s`, adding
`Signed-off-by: Your Name <email>`. Check CONTRIBUTING.md; a missing sign-off fails CI.

## The files that tell you the rules

Read these **before** writing code, in this order:

1. `README.md`: what the project is for, and isn't.
2. `CONTRIBUTING.md`: workflow, priorities, conventions. The single most important file.
3. `AGENTS.md` / `CLAUDE.md` / `.cursorrules`: newer, written for AI coding agents, and often the
   *most precise* statement of the project's invariants. Hermes Agent has one at the root and one
   per area (lesson 34).
4. `CODE_OF_CONDUCT.md`, `SECURITY.md` (how to report vulnerabilities privately, never in public issues).
5. `.github/PULL_REQUEST_TEMPLATE.md` and `ISSUE_TEMPLATE/`: what reviewers will check.
6. CI config (`.github/workflows/`): what must pass. Run the same commands locally.
7. Recent merged PRs: the real standard, as opposed to the written one.

This repo now has all of these too (see the root of the repository), so you can study a complete
set while you read the lessons.

## What maintainers want (and reject)

Hermes Agent writes its "contribution rubric" down explicitly, and it's a good model of what most
maintainers think:

**Wanted:** real bug fixes with a reproduction on `main`; fixes that cover the whole class of bug
(sibling code paths too); tests of behaviour contracts; refactors that make code easier to work in;
extending existing code before duplicating it.

**Rejected even when well-built:** speculative hooks nobody uses; new configuration knobs for
non-secret things that belong in existing config; new core features when an existing mechanism
already does the job; "fixes" that break the feature they secure; tests that just snapshot data
expected to change; plugins that reach into core files.

The general principle: **the smallest change that solves a real, demonstrated problem, in the
style the project already uses.**

## AI-assisted contributions

Many projects now have explicit policies: some welcome AI help with disclosure, some ban
AI-generated PRs outright, most require that **you understand and can defend every line**.
Maintainers can spot unreviewed AI output (plausible, verbose, subtly wrong, ignores conventions),
and it burns trust fast. Rules for this course and for real projects:

- Read the policy (CONTRIBUTING.md, AGENTS.md). Follow it.
- Use AI to explore and draft; **you** verify, test, minimise and explain.
- Disclose AI assistance when the project asks (and when in doubt).
- Never submit a change you couldn't have explained in review without the AI.

## Exercises

1. Pick three projects you use (e.g. `hermes-agent`, `requests`, `fastapi`). For each, find:
   licence, CLA/DCO requirement, branch naming, commit convention, test command, and how to
   report a security issue. Time yourself; aim for under 10 minutes per project.
2. Read the last 10 merged PRs of one project. What do the descriptions have in common? How big
   are they (lines changed)? How long from open to merge?
3. Find one PR that was closed without merging and work out why.
