# Mock interviews: scripts and rubrics

Reading answers isn't preparation; saying them under time pressure is. This page gives you scripts to run
full mock rounds, alone or with a friend playing the interviewer, and rubrics to score yourself honestly.
Record every mock (audio is enough) and listen back. You'll hear what you skipped, and the filler words.

**Running it alone:** read the interviewer script, set a timer, answer out loud, then score yourself
against the rubric *after* listening to the recording, not from memory. **With a partner:** give them this
page and ask them to follow the script, interrupt with the follow-ups, and score you.

**Scoring:** each rubric line is 0 (missing), 1 (present but shallow) or 2 (clear and specific). The bar
noted under each rubric is roughly what a hire signal looks like for a mid-level to senior AI engineer.

---

## Round 1: LLM system design (45 minutes)

**Interviewer script.** Pick one prompt. Give only the first sentence, and answer clarifying questions
briefly and consistently (decide the numbers in advance). At about 25 minutes, add the twist.

| Prompt | Twist at 25 minutes |
|---|---|
| Design a support agent for an e-commerce company that can look up orders and issue refunds. | "Refunds over $200 have been abused. What changes?" |
| Design a coding agent that fixes failing CI builds and opens a PR. | "It needs to work on customers' private repos, multi-tenant." |
| Design RAG over 10 million internal documents with per-team permissions. | "Answers must cite sources, and legal wants no hallucinated citations." |
| Design an LLM gateway for 50 internal teams using 4 providers. | "One team is burning 60% of the budget." |
| Design a pipeline to summarise 2 million call transcripts a month. | "Cost must drop by 70% with no visible quality loss." |
| Design a browser agent that books travel for employees. | "A malicious hotel page tries to change the booking." |

**Follow-ups to use whenever they fit.** How do you know it works? What happens when the model provider is
down? What does it cost per request, and at 10× traffic? What's the worst thing it could do, and what
stops it? What would you build first, in week one?

**Rubric (max 20).**

| Area | 2 points looks like |
|---|---|
| Requirements | Asked about users, scale (QPS, data size), latency and quality bars, and constraints before designing; wrote the numbers down |
| Simplest version first | A working baseline (often a workflow, not an agent) before adding complexity, and said why |
| Architecture | Clear components and data flow; model, retrieval, tools and state each placed deliberately |
| LLM specifics | Context design, structured outputs, prompt caching, model choice per step with reasons |
| Evaluation | An offline eval set, metrics tied to the business goal, online monitoring, and how a regression is caught |
| Failure modes | Provider outages, bad outputs, loops, timeouts: retries, fallbacks, budgets, circuit breakers |
| Safety and security | Prompt injection, tool permissions, approvals for risky actions, data isolation, PII |
| Scale and cost | A back-of-the-envelope estimate of tokens, cost and capacity; where caching and routing help |
| The twist | Adapted the design rather than starting over, and explained the trade-off |
| Communication | Drove the conversation, checked in with the interviewer, managed time, summarised at the end |

**Bar:** 14+ with no zero in Evaluation or Failure modes. Those two are where most candidates lose the round.

**Self-review questions after listening:** Did I state numbers or just say "large"? Did I mention evals
before being asked? Did I spend more than 5 minutes on one component? Did I explain *why* for each choice?

---

## Round 2: practical coding (60 minutes)

**Interviewer script.** Use the multi-part format from [dsa-for-ai-engineers.md](dsa-for-ai-engineers.md#the-practical-multi-part-round).
Reveal each part only when the previous one works and has a test. Don't help unless the candidate is
stuck for more than 3 minutes, then give the smallest hint.

Suggested sequences (pick one):

1. **LLM response cache:** get/put → TTL with an injectable clock → LRU bound → single-flight for
   concurrent misses → (discussion) multiple replicas.
2. **Streaming handler:** parse SSE events → accumulate tool-call fragments by index → stop sequences across
   chunk boundaries → partial JSON preview of arguments.
3. **Mini agent loop:** one tool with a fake LLM → several tool calls per turn → token budget with a stop
   reason → interruption, and repairing the history so the next call is valid.
4. **Rate limiter:** sliding window per user → token-based limits with estimate-then-settle → debt for
   overruns → (discussion) distributed version.

**Rubric (max 16).**

| Area | 2 points looks like |
|---|---|
| Clarifying | Asked about inputs, edge cases and scale before writing code |
| Correctness | Each part works; edge cases handled (empty, duplicates, concurrency, boundaries) |
| Tests | Wrote a test per part, including at least one edge case, without being asked |
| Code quality | Readable names, small functions, types where useful, no dead code |
| Design for change | Later parts didn't require rewriting earlier ones; time and randomness injectable |
| Complexity | Stated time and space complexity and the trade-off made |
| Communication | Talked through the approach, said when unsure, used hints well |
| Progress | Reached part 3 or beyond with working code |

**Bar:** 11+ and at least part 3 working.

---

## Round 3: LLM fundamentals and depth (45 minutes)

**Interviewer script.** Ask 8–10 questions from [questions.md](questions.md), mixing sections. For each one,
ask at least one "why" follow-up and one "how would you measure that". Pick at least two ⭐ questions and
at least one from §14. Good chains:

- Attention → KV cache → why is decode memory-bound? → how does batching help? → what's the batch size
  limit? (§1, §12, lesson 41)
- Embeddings → hybrid search → how do you evaluate retrieval? → what if recall is fine but answers are
  wrong? (§4)
- Fine-tuning vs RAG vs prompting → LoRA → when would you use RL instead? → what's reward hacking? (§9, §14)
- Reasoning models → empty answers → cost control → how do you evaluate the effort setting? (§14)

**Rubric per question (0–2):** 0 = wrong or vague; 1 = correct textbook answer; 2 = correct, *with* a
concrete example or number from your own work ("in my run, the prefix cache hit rate went from 93% to 0%
when..."), and an honest "I'm not sure, but here's how I'd find out" where needed.

**Bar:** an average of 1.3 or more, and no confidently wrong answers. Saying "I don't know, but here's how
I'd reason about it" scores better than bluffing.

---

## Round 4: project deep dive (45 minutes)

Use your own project, which can be one built on this course's code, a course exercise you extended, or an
open-source contribution. The interviewer goes deep on one part until you reach the edge of what you
know.

**Interviewer script.** "Walk me through something you built." Then, in order:

1. "Draw the architecture." (2 minutes)
2. Pick the most interesting component: "How does that work, exactly?"
3. "Why did you do it that way? What else did you consider?"
4. "How do you know it works?" Ask for numbers.
5. "What breaks first at 100× scale?"
6. "What's the worst bug you hit?"
7. "What would you change if you started again?"

**Rubric (max 14).**

| Area | 2 points looks like |
|---|---|
| Clarity | Explained the purpose and architecture in under 2 minutes |
| Depth | Could go three "how exactly" levels deep on at least one component |
| Decisions | Named alternatives and the reason for each choice |
| Evidence | Quoted real measurements: eval scores, latency, cost, before/after |
| Scale | Identified the real bottleneck, not a generic one |
| Honesty | Clear about what they did vs. what existed; admitted gaps without being defensive |
| Reflection | A specific, credible "I'd do this differently" |

**Bar:** 10+, and a 2 on Honesty is required. Overclaiming is the most common reason a deep dive fails.

---

## Round 5: behavioural (30–45 minutes)

**Interviewer script.** Ask 5–6 questions from [behavioural.md](behavioural.md), at least one from each of:
problem solving, collaboration or conflict, failure, and AI-specific judgement. After each answer, ask two
follow-ups: "What exactly did *you* do?" and "What would you do differently?"

**Rubric per story (max 10).**

| Area | 2 points looks like |
|---|---|
| Structure | Clear situation and task in under 30 seconds; most time on actions |
| Ownership | "I" statements; their decisions are clear |
| Specificity | Concrete details and at least one number |
| Judgement | Explained a trade-off or decision point |
| Reflection | A genuine lesson, ideally applied since |

**Bar:** an average of 7+. Stories must survive the follow-ups. Vagueness under "what exactly did you do"
is a red flag.

---

## A full mock loop

Once you're through Part 12, schedule one full loop in a single day, with breaks, as you'd get at an
onsite or a virtual onsite:

| Time | Round |
|---|---|
| 09:30 | Round 2: practical coding (60 min) |
| 10:45 | Round 1: system design (45 min) |
| 12:30 | Round 3: fundamentals (45 min) |
| 14:00 | Round 4: project deep dive (45 min) |
| 15:00 | Round 5: behavioural (30 min) |

Afterwards, write a one-page debrief: scores, the three weakest moments, and one drill for each. Repeat
the loop two weeks later with different prompts and compare.

## Tracking your progress

Keep a simple log. Improvement on the same rubric over time is the best evidence you're ready.

| Date | Round | Prompt | Score | Weakest area | Drill for next time |
|---|---|---|---|---|---|
| | | | | | |
