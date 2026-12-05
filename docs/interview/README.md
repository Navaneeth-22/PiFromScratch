# Interview preparation

This folder turns the course into interview readiness for AI engineer, applied AI, and LLM platform roles.

| File | Use it for |
|---|---|
| [questions.md](questions.md) | ~196 questions with answers, linked to the lesson and code where you built each thing (§14 covers Part 13, §15 Parts 10–12) |
| [system-design.md](system-design.md) | the system-design framework + 8 worked designs (RAG, coding agent, support agent, LLM gateway, eval platform, batch summarisation, scaling to 1M users, multi-agent research) |
| [coding-drills.md](coding-drills.md) | 20 live-coding drills for LLM-system components, each implemented in this repo, with target times |
| [dsa-for-ai-engineers.md](dsa-for-ai-engineers.md) | 17 data-structure and algorithm problems in AI clothing (top-k, beam search, stop sequences, partial JSON, MinHash, consistent hashing...), plus the practical multi-part round; solutions in `internals/dsa.py`, tests in `tests/test_dsa.py` |
| [bug-stories.md](bug-stories.md) | 16 postmortems of real bugs from this codebase, each with a regression test, a re-break drill and a 60-second telling |
| [behavioural.md](behavioural.md) | how to build an honest story bank from your own work and this course, the question types, and what strong answers contain |
| [take-home-guide.md](take-home-guide.md) | take-homes, paid work trials, and rounds where AI coding tools are allowed |
| [mock-interviews.md](mock-interviews.md) | scripts and scoring rubrics for five round types and a full mock loop |
| [fde.md](fde.md) | forward deployed engineer interviews: the case framework, 4 worked cases, customer simulation, 30 Q&A, a 4-week plan |
| [project-pitch.md](project-pitch.md) | optional: how to talk about a project built on this course in a deep-dive round |

Open-source contributions are among the strongest signals for AI engineering roles: they show you can
work in a large codebase, with real review, to someone else's standards. Part 7 (lessons 28-35) gets you
there.

## What AI engineering interviews test

Roles titled AI Engineer, Applied AI Engineer, LLM Engineer or ML Engineer (GenAI) usually have 4-6 rounds
drawn from the list below. **Forward deployed engineer** loops add a case round and a customer simulation:
see the [FDE interview guide](fde.md) and Part 14 (lessons 75-86).

1. **Coding**: general DSA plus LLM-flavoured tasks, often in a practical multi-part format
   (dsa-for-ai-engineers.md, coding-drills.md).
2. **LLM system design**: the biggest differentiator (system-design.md).
3. **LLM/ML fundamentals**: tokens, attention, KV cache, sampling, fine-tuning, RL, embeddings, inference
   (questions.md).
4. **Evaluation and quality**: how you know it works (lessons 19-21, 73). Senior candidates are judged
   heavily here.
5. **Project or experience deep dive**: your work, in detail (mock-interviews.md round 4).
6. **Behavioural and judgement**: ownership, learning speed, when and how to use LLMs, safety
   (behavioural.md).
7. **Take-home or work trial**: increasingly common at startups (take-home-guide.md).

## The study plan (about 10 hours a week)

Shaky on the terminal, git, Python, HTTP, numpy or SQL? Spend a week 0 on the
[prerequisites](../prereqs/README.md) first.

| Week | Build / read | Practise |
|---|---|---|
| 1 | Lessons 0-5: run each script, then rebuild the agent loop from memory | drills 1, 9; questions §1-3; start your story-bank notes |
| 2 | Lessons 6-12 + 13 (internals) | drills 15-17; DSA 1-5; questions §1, §3; bug stories 1-2 (re-break drill) |
| 3 | Lessons 14-16 + 22-24 (production, security, MCP, serving) | drills 2-4, 10, 18-20; DSA 11-13; questions §6-7; bug stories 6, 8-10, 13-14 |
| 4 | Lessons 17-19 (RAG): run the benchmark with a real embedding model | drills 5-8, 12; DSA 6-8, 14; system design 1; bug stories 3-5 |
| 5 | Lessons 20-21, 25-26: **run the eval suite on two real models** and write up what you find | drills 13-14; system designs 2-6; first mock: round 3 |
| 6 | Capstone (lesson 27) | DSA 9-10, 15-17; first mock: rounds 1 and 2 |
| 7-10 | Part 7 (lessons 28-35): lab missions, then the 30-day plan to merged PRs in a real project | questions §11; talk through one PR end to end; mock: round 5 |
| 11-12 | Part 8 (lessons 36-45): run every scaling CLI, then present lesson 45's design out loud | questions §12; system design 7; bug stories 7, 11-12 |
| 13-14 | Part 9 (lessons 46-54): run each module's demo, then redo one measurement on your own data | questions §13; system design 8; one timed take-home (take-home-guide.md) |
| 15-16 | Part 10 (lessons 55-60): graph engineering. Run every graph demo, then turn your Part 6 agent into a durable graph with an approval step | questions §15 (169-178); draw ReAct, plan-and-execute and a supervisor as graphs out loud; system design 8 again, this time as a graph |
| 17-18 | Part 11 (lessons 61-64): data engineering and vector databases. Ingest a real document set of your own, dedup it, index it, build its eval set | questions §15 (179-186); explain filtered search and HNSW versus IVF on a whiteboard; system design 1 again with a real ingestion pipeline |
| 19-20 | Part 12 (lessons 65-67): fine-tuning on private data. Build an SFT set from your own chat logs, plant canaries, gate a LoRA fine-tune against your best prompt | questions §15 (187-196); answer "fine-tune or RAG?" for three different products; one timed take-home |
| 21-22 | Part 13 (lessons 68-74): context engineering, reasoning models, computer use, sandboxing, RL, red-teaming, provider APIs | questions §14; bug stories 15-16; red-team a real model; **full mock loop**, then repeat it two weeks later |
| 23-26 | Part 14 (lessons 75-86), for FDE and applied roles: the Harbor Mutual engagement end to end | [fde.md](fde.md): cases, customer simulation, question bank |

**Run real evaluations early (week 5), not at the end.** Most of what separates strong candidates is
having measured things yourself, so you can say something like *"I ran the suite on two models; the cheaper one passed 41 of 50 tasks
against 46, but failed every multi-file refactor, so I'd route those."* (your numbers, not these). You can only say that
if you've done it. Keep the numbers in your notes.

## Daily practice routine (when you're interviewing)

- **One question, out loud (10 min):** cover the answer, answer in under 90 seconds *with an example from
  your own work*, then check.
- **One coding problem (30-45 min):** blank file, timer, no AI assistant, tests at the end. Alternate
  between the DSA guide and the drills.
- **Two or three times a week, one system design (45 min):** talk out loud through the framework, record
  yourself, compare with the worked design, and score yourself with the rubric in mock-interviews.md.
  Note what you skipped (usually evals and failure modes).
- **Weekly, one behavioural story:** tell it out loud, time it, refine it.

## What "ready" looks like

- You can design any of the eight systems in 45 minutes and score 14+ on the rubric.
- You can solve the DSA problems and drills in their target times without looking.
- You can answer the ⭐ questions with examples from your own runs and code.
- You have 8-10 true stories that survive "what exactly did *you* do?"
- You've done a full mock loop twice, with improving scores.
