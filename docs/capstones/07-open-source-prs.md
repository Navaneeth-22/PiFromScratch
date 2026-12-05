# Capstone 7: Three merged pull requests in real projects

> **After Part 7** · **Time:** 4-8 weeks elapsed (maintainers set the pace), about 30-50 hours of
> your own work · **Builds on lessons** 28-35 · **Rules:** [capstones README](README.md)

## Why this project

Anyone can write a project for their own GitHub. A merged pull request in a project other people
depend on is different: strangers with high standards read your code, asked for changes, and
accepted it. It's public, linkable and almost impossible to fake. Hiring managers know that, which
is why "contributor to vLLM" (or Hermes Agent, or LiteLLM) carries weight that a solo project
can't.

This capstone has no code to design. The skill being tested is everything around the code:
choosing the right issue, reading a large codebase, reproducing a bug, writing the fix the way
*they* would, and handling review well.

## What you're delivering

- **Three merged PRs** in real, active projects, plus **one triage contribution** (below).
- A **CONTRIBUTIONS.md** in a portfolio repository (your GitHub profile README works) describing
  each one.

### Which projects count
- **Active:** maintainers merged pull requests from outside contributors in the last 30 days.
- **Used by others:** about 1,000+ GitHub stars, or a package with real downloads, or a project
  your target employers use.
- **Relevant, ideally:** AI-ecosystem projects line up with the rest of your resume. Examples to
  investigate (check their activity yourself; this list will age): Hermes Agent, vLLM, llama.cpp
  and its Python bindings, Ollama's client libraries, LiteLLM, DSPy, sentence-transformers,
  Hugging Face libraries, the MCP SDKs and servers, pydantic, FastAPI, Instructor, OpenTelemetry's
  GenAI instrumentation.
- **Not your own project**, and not one where a friend merges anything you send.

### The three PRs
| # | Kind | The bar |
|---|---|---|
| 1 | **Warm-up:** documentation, an example, or a missing test | Teaches you the project's workflow: CI, review, CLA or DCO, conventions |
| 2 | **Bug fix with a regression test** | You reproduced the bug, found the cause (bisect if it's a regression), and added a test that fails without your fix |
| 3 | **Substantial:** a feature, a performance improvement with measurements, or a bug whose fix meant understanding at least three modules | Agreed with maintainers in an issue *before* you built it |

At most one of the three can be documentation-only. Typo fixes don't count.

### The triage contribution
Pick open bug reports in one of your projects and, for at least three of them: reproduce the bug
(or show it no longer happens), reduce it to a minimal example, and post that on the issue. It
helps maintainers a lot, and it's how you find bugs worth fixing.

## Rules for this capstone

- **Follow each project's CONTRIBUTING guide exactly**, including its policy on AI-assisted
  contributions. Some projects ban AI-generated PRs; respect that.
- **You write the change.** Maintainers can tell when a PR was generated and not understood, and
  it damages your reputation in that community. Use AI to understand the codebase, not to write
  the patch.
- **Talk before you build** anything beyond a small fix: comment on the issue, propose your
  approach, wait for a maintainer's response.
- **One PR at a time per project** until your first is merged.
- No PR campaigns, no unrequested refactors, no "is anyone working on this?" comments without a
  plan attached.

## Milestones

### M1: Choose your projects
Shortlist five projects. For each: how fast external PRs get reviewed (look at the last 20 merged
PRs), whether issues are labelled for newcomers, and how review comments are written.

**Done when**
- [ ] A short table of the five with that evidence, and your choice of two or three.
- [ ] The development setup works for your first project: you can run its tests locally.

### M2: The warm-up PR
**Done when**
- [ ] Merged. You know the project's CI, review style and release process.

### M3: Triage
**Done when**
- [ ] Three issues have your reproduction or minimal example posted on them.

### M4: The bug fix
**Done when**
- [ ] Merged, with a regression test. Your write-up explains how you found the cause.

### M5: The substantial PR
**Done when**
- [ ] The approach was agreed in an issue first, and the PR is merged.

### M6: The write-up
**Done when**
- [ ] CONTRIBUTIONS.md is complete (format below), and the PRs are on your resume.

## Reviews for this capstone

Instead of one full review at the end, use **pre-reviews** before you open each PR:

> Pre-review my PR for &lt;project&gt;: my branch is github.com/&lt;you&gt;/&lt;fork&gt;, branch
> `fix-stream-timeout`, for issue &lt;link&gt;.

The reviewer acts as a strict maintainer of *that* project: it reads their CONTRIBUTING guide and
recent merged PRs, then checks your change against their standards. Is it the smallest correct
change? Is there a test that fails without the fix? Does it follow their style? Is the description
clear about what and why? Does it break compatibility? Then you open the PR yourself.

When all three are merged, ask for a full review of CONTRIBUTIONS.md. The interview drill for this
capstone is about your PRs: "walk me through how you found that bug".

## The measurement

For each PR, in CONTRIBUTIONS.md:

| Field | Example |
|---|---|
| Link and status | `vllm-project/vllm#NNNNN`, merged 2027-01-14 |
| Problem | What was broken or missing, for whom |
| How you found the cause | The reproduction, bisect, the log line, the debugger session |
| The change | What you changed and why that way, and what you considered instead |
| Tests | What you added, and proof it fails without the fix |
| Review | What maintainers asked for and how you responded |
| Numbers | Time from first comment to merge; lines changed; benchmark results if relevant |

## Pass criteria
- **Pass:** three merged PRs meeting the table's bar, the triage contribution, and CONTRIBUTIONS.md.
- **If a PR stalls:** after 30 days and two polite follow-ups, an *approved but unmerged* PR counts
  as half. Start your next PR while you wait; don't let one slow project block the capstone.
- **Portfolio-ready:** Pass, plus the substantial PR is in a well-known AI project, *or* you've
  become a repeat contributor (five or more merged PRs in one project).

## Where people get stuck
- You've spent a week setting up a project's development environment. When do you switch projects?
- The "good first issue" you wanted was taken yesterday. How do you find issues nobody's
  labelled yet?
- A maintainer asks for a different approach from the one you spent a week on. What do you do?
- Your PR has had no response for two weeks. What do you write, and where?
- The CI fails on something unrelated to your change. Whose problem is it?

## Questions the review (and interviews) will ask
1. Walk me through your bug fix: how you found the bug, how you found the cause, and how you
   proved the fix.
2. How did you get up to speed in a codebase that size?
3. What feedback did the maintainers give you, and what did you learn from it?
4. Tell me about a disagreement in review and how it was resolved.
5. How did you make sure your change didn't break anything for other users?

## Resume bullet (fill in yours)
> Open-source contributor to **&lt;project&gt;** (**N**k stars): fixed **&lt;bug&gt;** in
> **&lt;component&gt;** ([#NNNN](link)); added **&lt;feature&gt;** ([#NNNN](link)), merged after
> maintainer review.

## Getting started
1. Run the practice lab from lesson 35 if you haven't: `uv run hermes-lite lab init ~/oss-lab`.
2. Follow lesson 35's 30-day plan; it maps onto M1-M4.
3. Spend the first week reading, not coding: issues, recent PRs, and the review comments on them.
