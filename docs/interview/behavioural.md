# Behavioural rounds: building an honest story bank

Behavioural rounds decide more offers than candidates expect, especially at startups and AI labs, where
the questions probe judgement, ownership, learning speed and how you think about the impact of what you
build. This page helps you build a bank of **true** stories from work you've actually done. That
includes this course, if you did it properly, and much of what's below is designed so the course gives
you real material.

**The one rule: never claim work you didn't do.** Interviewers dig ("what was the exact error?", "what did
your teammate think?", "what would you do differently?"), and invented details fall apart within two
follow-ups. A modest true story told well beats an impressive one told vaguely. If something was a
learning exercise, say so. *"While working through an agent course, I reproduced..."* is a perfectly
strong opening.

## The format: STAR, weighted towards A and R

- **Situation** (2 sentences): the context and why it mattered.
- **Task** (1 sentence): what *you* were responsible for.
- **Action** (most of the time): what you did, in order, with the reasoning. Say "I", not "we". Include
  one decision where you weighed alternatives.
- **Result** (with a number if you have one): what changed. Then **what you learned**, or what you'd do
  differently. Senior candidates always close with this.

Aim for 90 seconds to 2 minutes, then stop and let them ask. Prepare 8–10 stories; each can answer
several questions.

## Turning your course work into stories

Do these and keep notes as you go: dates, numbers, what surprised you. The notes are what make the
stories specific.

| Course activity | Story it gives you | Questions it answers |
|---|---|---|
| The re-break drill on 3+ bugs in [bug-stories.md](bug-stories.md) | Reproducing and fixing a hard bug, with a test | hardest bug, attention to detail, debugging process |
| Running the eval suite on two models and writing up the results (lessons 20–21) | A decision backed by measurement, maybe one where the result contradicted your expectation | data-driven decision, being wrong, influencing with evidence |
| An open-source PR from Part 7 (lessons 28–35) | Working in an unfamiliar codebase, handling review feedback, maybe a rejected approach | feedback, collaboration, learning fast, disagreement |
| The red-team suite against a real model (lesson 73) | Finding a safety problem and weighing safety against usefulness | safety judgement, trade-offs, ethics |
| The scaling and load-testing CLIs (lessons 36–45) | Discovering your measurement was wrong (coordinated omission) | rigour, questioning assumptions |
| A course exercise that took far longer than planned | Scoping, asking for help, cutting scope | failure, time management, prioritisation |
| Your own project built on the course code | Ownership end to end: scope, build, evaluate, ship | ownership, ambiguity, impact |

Your previous jobs, studies and projects outside this course count just as much. Mine them with the same
questions below.

## The questions, grouped by what they test

### Ownership and impact
- Tell me about something you built that you're proud of.
- Tell me about a time you went beyond what was asked.
- Describe a project where you had to make decisions with incomplete information.

**What they want:** you chose what to do, not just how; you cared about the outcome after the code was
merged (did it work for users?); you made a judgement call and can defend it.

### Problem solving and rigour
- What's the hardest bug you've worked on?
- Tell me about a time your data or measurement turned out to be wrong.
- Describe a technical decision you'd make differently now.

**What they want:** a systematic process (reproduce → isolate → hypothesise → test), a root cause rather
than a workaround, and a generalisable lesson. Bug stories #1, #5, #9 and #12 are built for this.

### Learning and adaptability
- Tell me about a time you had to learn something quickly.
- How do you keep up with a field that changes this fast?

**What they want for the second:** a real system, not "I read Twitter". For example: *"I read release notes
and papers for the parts I use, and when something matters I reproduce it. When structured outputs
changed, I wrote a test against the real API before trusting it. I keep a short list of open questions and
check whether new results answer them."* Then name something specific you learned recently, and how.

### Collaboration and conflict
- Tell me about a disagreement with a teammate or reviewer. How was it resolved?
- Tell me about feedback that was hard to hear.
- Describe a time you had to convince people without authority.

**What they want:** you argued with evidence, listened, changed your mind when the evidence said so (or
disagreed and committed), and kept the relationship. An open-source review where a maintainer asked for a
different approach is excellent material here.

### Failure
- Tell me about a time you failed.
- Tell me about a project that didn't go as planned.

**What they want:** a real failure (not *"I worked too hard"*), your share of it owned plainly, what you did
next, and what you now do differently, ideally with evidence that you've done it since.

### AI-specific judgement (very common at AI companies)
- When would you *not* use an LLM?
- Tell me about a time a model behaved in a way you didn't expect.
- How do you decide an LLM feature is good enough to ship?
- A customer wants to use your system for something you think is risky. What do you do?
- How do you think about the safety of the systems you build?

**What a strong answer contains:**

- **Not using an LLM:** deterministic logic, strict correctness requirements with no verifier, cheap
  high-volume classification where a small model works (lesson 53's TF-IDF baseline), and latency budgets
  under ~100 ms. Give an example where you chose the simpler tool.
- **Unexpected behaviour:** a specific case from your own runs, such as reward hacking in the GRPO lab, an
  injection that worked in the red-team suite, or an eval where the "better" model scored worse, and what you
  changed because of it.
- **Good enough to ship:** an eval set that represents real use, a bar agreed in advance, failure analysis
  of what remains, guardrails for the worst failures, monitoring after launch, and a rollback plan.
- **Risky use or safety:** take the concern seriously, find out what's actually intended, consider who could
  be harmed, involve the right people (policy, legal, safety), and prefer mitigations you can measure. At AI
  labs, interviewers look for genuine, specific engagement with safety and misuse, not slogans.

### Motivation
- Why this company? Why this role? Why AI engineering?

Be specific to the company: their product, a paper or blog post of theirs you read and what you thought of
it, or a problem they work on that you've touched in this course. *"I built a red-team suite for an agent
and found that ASR alone was misleading, and your team's work on agent evaluation is the part of the field I
want to work on"* lands much better than general enthusiasm.

## A worked example, from the course, told honestly

> **Q: Tell me about a time you found a problem others had missed.**
>
> *"While working through an AI engineering course, I was studying its quiz bank, 224 multiple-choice
> questions, and I noticed I was getting questions right without fully reading them. I measured it: the
> correct option was the longest of the four in 206 of the 224 questions, because the wrong options were
> throwaways. So 'always pick the longest' scored about 92%, which meant the quiz wasn't measuring
> understanding. I rewrote the weakest distractor in each biased question as a plausible misconception,
> fixed a biased shuffle in the site, and added a CI test that fails if the length or position
> distributions drift back. What I took from it is the same thing that matters in LLM evals: benchmarks leak
> answers through artifacts like position and length, models and LLM judges pick up on them, so you always
> compare against a dumb baseline."*

It's specific, has a number, a decision, a check that prevents regression, and a lesson that connects to
the job. Notice it says *"while working through a course"*. There's no need to hide that.

**This example shows the shape; it's only your story once you've done the work.** The quiz fix was made
during this course's review. To make it genuinely yours, check out the version before the fix
(`git show fd358a0:site/course.json > /tmp/old.json`), write the audit script yourself without looking at
`tests/test_quizzes.py`, and see what you find. The same goes for every bug story: do the re-break drill
first, then tell it.

## Your story bank template

Copy this into a private notes file and fill one in per story. Review the whole bank the day before each
interview.

```markdown
## <Short title>
- Answers: <which question types>
- Situation (2 sentences):
- Task (1 sentence, "I was responsible for..."):
- Actions (3–5 bullets, each with the why):
- The decision point (what alternatives, why this one):
- Result (number if possible):
- What I learned / would do differently:
- Likely follow-ups and my answers:
- Evidence I could show (PR link, eval results, commit):
```

## Questions to ask them

Ask two or three. Good questions show judgement and help you decide whether to join:

- How do you evaluate LLM features before and after launch? What happened the last time an eval and user
  feedback disagreed?
- What does the path from prototype to production look like here? Who owns an LLM feature once it's live?
- What's the hardest unsolved problem on this team right now?
- How do you balance model capability with safety or reliability when they conflict?
- What would make someone successful in this role in their first 90 days?
