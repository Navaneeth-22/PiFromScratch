# Interview preparation

This folder turns the course into interview readiness:

| File | Use it for |
|---|---|
| [questions.md](questions.md) | ~120 questions with answers, linked to the lesson and code where you built each thing |
| [system-design.md](system-design.md) | the system-design framework + 7 worked designs (RAG, coding agent, support agent, LLM gateway, eval platform, batch summarisation, scaling to 1M users) |
| [coding-drills.md](coding-drills.md) | 20 live-coding drills, each already implemented in this repo, with target times |
| [project-pitch.md](project-pitch.md) | how to present this project: pitch, diagram, expected questions, resume bullets |
| [fde.md](fde.md) | forward deployed engineer interviews: the case framework, 4 worked cases, customer simulation, 30 Q&A, a 4-week plan |

Open-source contributions are among the strongest signals for AI engineering roles: they show you
can work in a large codebase, with real review, to someone else's standards. Part 7 (lessons 28-35)
gets you there; merged PRs in projects like Hermes Agent belong on your resume next to this project.

## What AI engineering interviews test

Roles titled AI Engineer, Applied AI Engineer, LLM Engineer or ML Engineer (GenAI) usually have
4-6 rounds drawn from the list below. **Forward deployed engineer** loops add a case round and a
customer simulation: see the [FDE interview guide](fde.md) and Part 9 (lessons 46-57).

1. **Coding**: general software engineering plus LLM-flavoured tasks (drills 1-20).
2. **LLM system design**: the biggest differentiator (system-design.md).
3. **LLM/ML fundamentals**: tokens, attention, KV cache, sampling, fine-tuning, embeddings (lessons 13, 25).
4. **Evaluation and quality**: how you know it works (lessons 19-21). Senior candidates are judged
   heavily here.
5. **Project deep dive**: your portfolio, in detail (project-pitch.md).
6. **Behavioural/product**: judgment about when and how to use LLMs.

## A 6-week plan (about 10 hours/week)

| Week | Build / read | Practise |
|---|---|---|
| 1 | Lessons 0-5: run each script, then rebuild the agent loop from memory | drills 1, 9; questions §1-3 |
| 2 | Lessons 6-12 + 13 (internals) | drills 15-17; questions §1, §3 |
| 3 | Lessons 14-16 + 22-24 (production, security, MCP, serving) | drills 2-4, 10, 18-20; questions §6-7 |
| 4 | Lessons 17-19 (RAG): run the benchmark with a real embedding model | drills 5-8, 12; system design 1 |
| 5 | Lessons 20-21, 25-26: run the eval suite on two models, write RESULTS.md | drills 13-14; system designs 2-6 |
| 6 | Capstone (lesson 27), polish README/RESULTS, mock interviews | full mock: 1 design + 2 drills + project deep dive |
| 7-10 | Part 7 (lessons 28-35): lab missions, then the 30-day plan to merged PRs in a real project | questions §11; talk through one PR end to end |
| 11-12 | Part 8 (lessons 36-45): run every scaling CLI, then present lesson 45's design out loud | questions §12; system design 7 |
| 13-16 | Part 9 (lessons 46-57), for FDE / applied roles: the Harbor Mutual engagement end to end | [fde.md](fde.md): cases, customer simulation, question bank |

## Mock interview routine

- **System design:** pick a design, set 45 minutes, talk out loud through the framework, record
  yourself. Compare with the worked design; note what you skipped (usually evals and failure modes).
- **Questions:** cover the answer, answer out loud in under 90 seconds, *with an example from your
  code*, then check.
- **Coding:** blank file, timer, no AI assistant, tests at the end.
