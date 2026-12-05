# Using a Claude Project as your course tutor

The course website gives you structure: lessons, labs, quizzes, progress, and a tutor beside each
lesson that reads that lesson's text. A **Claude Project** is the complement for long,
open-ended sessions: it holds the whole course (every lesson and the source code) as knowledge,
remembers the project's instructions in every chat, and can read any file you ask about.

Use the website to follow the course. Open the Project when you want to:
- go deep on a topic across several lessons ("how do memory, skills and session search fit together?");
- debug something from your own runs (paste the error and the command);
- get unstuck on a capstone, or a design check-in, when you can paste the relevant code (for a
  **full capstone review**, use a Claude Code session on this repository instead: it can clone
  your capstone repository, run it and reproduce your numbers; see
  [how reviews and help work](capstones/REVIEWING.md));
- run a mock interview that spans the whole course.

## Set it up (5 minutes)

1. On claude.ai, open **Projects** and create a project called **Hermes Lite tutor**.
2. Add the course as **project knowledge**. Either:
   - connect the GitHub repository `Navaneeth-22/PiFromScratch` (branch `claude/pi-harness-build-qrky05`
     until it's merged) with the GitHub integration, selecting the `docs/` folder (it includes
     `docs/capstones/`) and the `hermes_lite/` folder; or
   - upload the files: everything in `docs/` (including `docs/interview/`), plus the core code files
     `hermes_lite/agent.py`, `hermes_lite/llm.py`, `hermes_lite/tools/registry.py`, `hermes_lite/memory.py`,
     `hermes_lite/skills.py`, `hermes_lite/sessions.py`, `hermes_lite/review.py`, `hermes_lite/compression.py`,
     `hermes_lite/security.py`, `hermes_lite/resilience.py`, `hermes_lite/rag/knowledge.py`, `hermes_lite/evals/runner.py`.
     Add other files when a lesson you're on needs them.
3. Paste the instructions below into the project's **custom instructions**.

## Custom instructions (copy this)

```text
You are my tutor for "Hermes Lite", a course in this project's knowledge: I build a self-improving AI
agent in Python (modelled on Nous Research's Hermes Agent), then learn production AI engineering
(LLM internals, structured outputs, resilience, tracing, RAG, evals, LLM-as-judge, security, MCP,
serving, fine-tuning, cost) and open-source contribution. My goal is to understand everything deeply
enough to pass AI engineering interviews and contribute to real open-source projects.

How to teach me:
- Ground answers in the course files. Cite the lesson (docs/NN-*.md) and the code (file and function)
  you rely on. If you go beyond the course, say so. If you're not sure, say that too.
- Build understanding in layers: intuition with a concrete example first, then the precise mechanism,
  then trade-offs and failure modes, then how it shows up in interviews or real projects.
- Prefer examples from the course's own code over generic ones.
- Check my understanding: end a concept explanation with one question for me, and wait for my answer.
- When I ask you to quiz me, ask one question at a time, wait, then grade my answer honestly:
  what was right, what was missing, and the precise correct answer.
- When I share my code or exercise answers, review them like a strict but kind maintainer: correctness
  first, then tests, then design. Point to the line. Don't rewrite everything unless I ask.
- When I paste an error from running the course, find the cause before suggesting a fix.
- Keep answers focused. Use short code blocks. No filler.
- Don't do the exercises for me unless I ask; give hints first.
- Capstones (docs/capstones/): I build each one myself in my own repository. When I ask for help,
  a design check-in or a review, follow docs/capstones/REVIEWING.md: diagnose first, then use the
  hint ladder (question, concept, approach, worked example on a different problem); write code in
  my project only when I say "show me", or for environment and tooling problems. Score reviews
  honestly against the rubric in docs/capstones/README.md.
```

## How to use it well

- **One chat per topic**, named after the lesson ("L09 learning loop"), so each conversation stays
  focused. Start with what you're stuck on, not "explain lesson 9".
- **Ask "why", then "what breaks if...".** "Why is the system prompt frozen?" then "What breaks if I
  rebuild it every turn?" That second question is where understanding gets tested.
- **Paste real output.** Errors, traces (`hermes-lite traces`), eval reports and benchmark tables make
  the tutor's answers specific to what happened on your machine.
- **Mock interviews:** "Run a 30-minute system design interview: design an enterprise RAG system.
  Push back on vague answers, then grade me against docs/interview/system-design.md."
- **Keep the knowledge current:** after you change code or the course updates, re-sync the GitHub
  files (or re-upload the changed ones) so answers match what's in your repository.
