# Lesson 75: The forward deployed engineer

**Part 14: Forward deployed engineering** · lessons 75-86 · **Code:** [`hermes_lite/fde/`](../hermes_lite/fde/) · **Tests:** `tests/test_fde.py`

Parts 1-13 taught you to build and scale an AI system. Part 14 is about the job of putting one to
work **inside a specific customer's business**: their data, their systems, their rules and their
people. That job is called forward deployed engineering. It's one of the fastest-growing roles in
AI: model companies and AI startups hire FDEs because the hardest part of selling AI turns out to
be making it work in a customer's environment, not building the model.

## What an FDE does

The term comes from Palantir, where "forward deployed" engineers sat with customers (originally
government agencies) and built on the company's platform for that customer's mission, instead of
building the product back at headquarters. AI companies adopted the model because enterprise AI
has the same shape: a general platform, and a specific problem that only becomes clear on site.

An FDE is a software engineer who:

- **Finds the right problem.** Customers arrive with "we want AI". You turn that into one workflow,
  one unit of work, one number to move (lesson 76).
- **Builds the solution on the customer's data**: messy exports (77), personal data (78), their
  databases (79), their documents (80).
- **Integrates it with their systems**: webhooks, APIs, SSO, their CRM or claims system (81).
- **Deploys it where they need it**: their cloud, their VPC, sometimes an air-gapped data centre (82),
  through their security review (83).
- **Gets people to use it**: demos (84), pilots with success criteria, status reports, adoption (85).
- **Feeds what they learn back** to the product team: the feature three customers needed, the
  failure mode that keeps recurring.

You write production code, often a lot of it, in someone else's environment, under deadlines set
by a business outcome rather than a sprint.

## How it differs from nearby roles

| role | builds production code? | owns the customer outcome? | typical output |
|---|---|---|---|
| Software engineer (product) | yes | no (owns the product) | features for all customers |
| **Forward deployed engineer** | **yes** | **yes, for a few customers** | **working deployments, integrations, prototypes** |
| Solutions / sales engineer | demos and proofs of concept | before the sale | demos, technical answers, POCs |
| Solutions architect | designs, some code | advises | reference architectures |
| Consultant | sometimes | yes | recommendations, sometimes builds |
| Customer success / support | rarely | after the sale | adoption, tickets |

The FDE sits where these overlap: an engineer's standards, a consultant's ownership of the outcome,
and a sales engineer's comfort in front of a customer. Titles vary: "forward deployed engineer",
"applied AI engineer", "AI deployment engineer", "solutions engineer (AI)", "member of technical
staff, applied". Read the job description, not the title: if it says you'll write production code
and own customer deployments, it's this job.

## The engagement lifecycle

Most engagements follow the same arc, and Part 14 follows it too:

```
discover ──> scope ──> prototype ──> pilot ──> production ──> expand
 (76)        (76)      (77-80, 84)   (85)      (81-83)        (85)
 "what hurts?" "what will we   "show it on     "prove it with   "make it      "the next
               prove, and how?" their data"     real users"      reliable"     workflow"
```

Things that go wrong at each stage, and the lesson that prevents them:

| stage | classic failure | lesson |
|---|---|---|
| discover | solving the problem the loudest person described, not the costly one | 76 |
| scope | no baseline measured, so success can never be shown | 76, 85 |
| prototype | great on clean samples, useless on the real export | 77 |
| prototype | blocked for months by "where does our data go?" | 78, 83 |
| pilot | nobody agreed what success means; it never ends | 85 |
| pilot | users don't trust it, so they redo the work | 80, 85 |
| production | works on your laptop, fails behind their proxy | 82 |
| production | a retried webhook files every claim twice | 81 |

## The skills, and where this course covers them

| skill | where |
|---|---|
| Build agents, RAG, extraction | Parts 1, 3, 4, 9; lessons 79-80 |
| Prove quality to a skeptic | lessons 19-21, 80, 85 |
| Security and compliance | lessons 22, 49, 73, 78, 83 |
| Production engineering and scale | Parts 3, 6, 8, 10; lessons 81-82 |
| Customer data pipelines and fine-tuning | Parts 11-12; lesson 77 |
| Work in unfamiliar code fast | lesson 29 |
| Discovery, scoping, business cases | lesson 76 |
| Demos and communication | lessons 84-85 |
| The whole thing, once, end to end | lesson 86 (the Harbor Mutual capstone) |

## A week in the life

A realistic week mid-engagement:

- **Monday:** standup with the customer's team; you learn the claims system API rate-limits at
  10 requests a second. Rework the sync to batch.
- **Tuesday:** two hours in their security review answering the questionnaire (lesson 83); the
  afternoon fixing an extraction failure a handler reported (lesson 80), with a new eval case.
- **Wednesday:** demo the new SQL assistant to the claims director (lessons 79, 84). He asks for
  a question it can't answer; you write it down as a requirement, not a promise.
- **Thursday:** deploy to their staging VPC; preflight fails on DNS (lesson 82). Ticket to their IT.
- **Friday:** weekly status report to the sponsor (lesson 85). Write up for your product team the
  integration three customers have now asked for.

Notice how little of it is "prompt engineering", and how much is engineering, judgment and
communication.

## The FDE mindset

1. **Outcomes over output.** Nobody cares how elegant the pipeline is if handle time didn't drop.
2. **Measure first.** No baseline, no proof. No eval set, no improvement.
3. **The customer's data is the truth.** Their exports, their edge cases, their language. Your demo
   data is not.
4. **Say no, and say what instead.** "We can't promise 99% on every claim; we can promise 99% on
   the 60% we automate and send the rest to your team."
5. **Leave it running without you.** Documentation, runbooks, monitoring, a customer team that can
   operate it. A deployment that needs you forever isn't finished.
6. **Be the customer's voice at home.** Every recurring workaround is product feedback.

## Interview questions

1. What's the difference between a forward deployed engineer and a solutions engineer?
2. Walk me through how you'd run the first two weeks of a new customer engagement.
3. Tell me about a time you had to say no to a customer (or a stakeholder). What did you offer instead?
4. A customer's pilot has run for three months and nobody can say if it worked. What went wrong,
   and how would you rescue it?
5. Why do AI companies need FDEs at all? Why not just ship a better product?

## Exercises

1. Find three FDE or applied AI job postings. List the skills they ask for and map each one to a
   lesson in this course. Which skill appears in all three that you feel weakest at?
2. Pick a workflow you know (from a job, a club, a family business). Write the "discover" notes:
   who does it, how long it takes, what goes wrong, what one number would show improvement.
3. Read the Harbor Mutual brief (`hermes-lite fde case ~/harbor`, then `~/harbor/README.md`).
   Before reading lesson 76: what are the first five questions you'd ask the COO?

Next: [Lesson 76: Discovery, scoping and the business case](76-discovery-scoping.md)
