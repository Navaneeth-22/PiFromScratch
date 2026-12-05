# Forward deployed engineer: interview guide

FDE interviews test the same engineering as other AI roles, plus two things most candidates don't
prepare for: **turning a vague business problem into a plan**, and **working with customers**. This
guide covers both, with worked cases, a question bank, and a study plan built on Part 14 (lessons
75-86) and the rest of the course.

## What the loop looks like

Companies differ, but most FDE / applied AI loops draw from these rounds:

| round | what it tests | prepare with |
|---|---|---|
| recruiter / hiring manager screen | motivation, customer-facing experience, travel/location fit | "why FDE" story (below) |
| coding | solid general coding; often practical (parse this file, call this API, fix this bug) rather than puzzles | [coding drills](coding-drills.md), lesson 77 normalisers, lesson 81 webhooks |
| **case / decomposition** | take an ambiguous customer problem to a scoped plan with metrics | the framework and cases below |
| technical deep dive / system design | design a deployed system *for a customer*: data, integration, security, evaluation | [system design](system-design.md) + the "customer constraints" layer below |
| **customer simulation** | an interviewer plays a difficult customer: discovery, pushback, bad news | lessons 76, 84, 85; practise out loud |
| project deep dive / presentation | something you built, end to end, and how you knew it worked | the Harbor Mutual capstone (lesson 86) |
| behavioural | ownership, ambiguity, conflict, communication under pressure | STAR stories below |

Some companies give a take-home ("here's a dataset and a customer brief; build something and present
it"). Treat it exactly like lesson 86: scope, data memo, a measured prototype, a short readout.

## The case framework

Use this in any "a customer wants X" question. Say the steps out loud; interviewers grade the
structure as much as the answer.

1. **Clarify the business problem.** Who is the customer, what workflow, what volume, what does it
   cost today, why now? "Who uses this and what do they do today?" is always a good first question.
2. **Find the unit of work and the metric.** One repeated task; one number that shows improvement
   (handle time, cost per unit, error rate, backlog). Ask how it's measured today (baseline).
3. **Map the workflow** and mark each step: automate, assist, or leave to people (judgment,
   liability, regulation).
4. **Propose an MVP**: one workflow, one input, one output, human in the loop. State what's out of
   scope.
5. **Data and integration**: where inputs come from, what format and quality, where outputs go, who
   owns those systems. Name the likely data problems (lesson 77).
6. **Evaluation**: a gold set from their experts, per-field or per-task metrics, how confidence
   routes work, how you'd prove quality to them (lessons 80, 20-21).
7. **Risks and constraints**: PII and compliance, security review, deployment location, adoption,
   failure modes (prompt injection, wrong actions) and mitigations.
8. **Business case and pilot plan**: rough ROI (lesson 76), success criteria, duration, users,
   decision point (lesson 85).
9. **Next steps**: what you'd do Monday.

A one-line mnemonic: **problem → metric → workflow → MVP → data → evals → risks → ROI → pilot.**

## Worked case 1: "We want AI for customer support"

*A mid-size e-commerce company, 40 support agents.*

- **Clarify:** 60k tickets/month across email and chat; 8 min average handle time; agents cost
  ~$35/h loaded; CSAT 82%; top complaint is response time on weekends.
- **Unit and metric:** a ticket; handle time and first-response time; guard metric CSAT.
- **Workflow:** read ticket → look up order → find policy → write reply → tag. Order lookup and
  drafting are assistable; refunds over $X need a human (policy and fraud).
- **MVP:** draft replies for the top 5 intents (where's my order, returns, address change, cancel,
  damaged item), which are maybe 60% of volume; agent approves every reply; nothing sent automatically.
- **Data/integration:** helpdesk API (Zendesk-style) for tickets and posting drafts; order system
  API read-only; policy docs for RAG (lessons 17-19). Messy: macros out of date, policies in PDFs.
- **Evals:** 200 historical tickets with the replies senior agents rate as good; rubric judge
  calibrated against two agents' ratings (lesson 21); measure draft acceptance rate in the pilot.
- **Risks:** hallucinated policy (cite the policy passage; refuse when not found), PII in tickets
  (redact before logging), injection in customer messages (no actions without approval), agents
  feeling replaced (involve team leads early).
- **ROI:** if drafting saves 3 min on 60% of tickets: 60k × 0.6 × 3 / 60 × $35 ≈ $63k/month
  before costs; model cost ~$0.01-0.03/ticket is negligible (lesson 76).
- **Pilot:** 8 agents, 4 weeks, criteria: −25% handle time on covered intents, CSAT not lower,
  ≥70% draft acceptance; decide at week 4 whether to expand intents or enable auto-send for one intent.

## Worked case 2: "Let our analysts ask questions of our data warehouse"

*A retailer, 300-table warehouse, 25 analysts and 200 business users.*

Key moves (lesson 79): start with **one subject area** (sales) and the 30 questions business users
ask most, written with the BI team as gold SQL; a **read replica and a SELECT-only role** with
column privileges (no customer PII columns); a **semantic layer or data dictionary** for the
chosen tables, because codes and business definitions ("net sales" excludes returns? includes
tax?) decide accuracy; **execution-match evals**; answers always show the SQL, the data freshness,
and a "this is wrong" button that feeds the eval set. Success: % of questions answered correctly
(execution match on a held-out set), BI ticket volume for the pilot group, adoption. The big risk is
confidently wrong numbers in an exec deck: mitigate with visibility of SQL, restriction to vetted
tables, and refusing when a business definition is ambiguous.

## Worked case 3: "Automate our invoice processing"

*A manufacturer, 50k supplier invoices/year, AP team of 6.*

Key moves (lesson 80): unit = invoice; metrics = touchless rate (STP) and cost per invoice, guard =
payment errors. Extraction to a schema (supplier, invoice number, dates, line items, totals, PO
number), **validation rules** that do most of the work (line items sum to the total, PO exists and
matches, supplier bank details unchanged since last invoice: that last one is a fraud control),
**three-way match** with PO and goods receipt in the ERP. Per-field evals on 300 labelled invoices;
STP threshold chosen with a lower confidence bound; everything else to a review queue designed for
speed. Integration: ERP API, idempotent posting keyed on supplier + invoice number (duplicate
invoices are a real fraud vector). Pilot on the top 20 suppliers by volume (they're consistent);
long-tail suppliers later.

## Worked case 4: the customer simulation

*Interviewer, as the customer's CTO:* "Your pilot accuracy is 91%. Your sales rep promised 99%.
I'm not happy."

What a strong answer does:

1. **Acknowledge without defending or blaming sales**: "I understand. 91% isn't what you were
   expecting, and I want to make sure we're measuring the same thing."
2. **Get specific**: 91% of what? Per field or per document? On which document types? Which errors
   cost money? Often the costly fields are at 98% and the 91% is dragged down by a field nobody uses.
3. **Offer the trade-off honestly**: "We can get 99% on the 60% of documents where the system is
   confident, and route the rest to your team. That's where most of the savings are."
4. **Commit to a plan with dates**: error analysis by Friday, the top three fixes in next week's
   release, a re-measure on the same gold set in two weeks.
5. **Follow up in writing.**

Practise this round out loud with a friend playing the customer; it's the one candidates most
often under-prepare.

## Customer constraints: the FDE layer on system design

In a system design round for an FDE role, after the usual architecture, add the layer that shows
you've deployed things for real customers:

- **Where it runs**: their VPC? model via their cloud account (Azure OpenAI / Bedrock / Vertex)? air-gapped? (lesson 82)
- **Data**: PII categories, residency, retention, what reaches the model, pseudonymisation (lesson 78)
- **Identity**: SSO, roles from their IdP groups, who the agent acts as (lesson 81)
- **Integration**: webhooks with signatures, idempotency, their API's rate limits and auth (lesson 81)
- **Audit**: who did what, tamper-evident, retention (lesson 83)
- **Rollout**: pilot group, success criteria, feedback loop from corrections to evals (lesson 85)
- **Operations without access**: preflight, support bundle, runbook, versioned upgrades (lesson 82)

## Question bank

Short answers; each links to where you built the thing. Answer out loud with an example from your work.

### Role and approach
1. **What does an FDE do differently from a product engineer?** Owns the outcome for a few customers;
   builds on their data and systems; feeds recurring needs back to the product. (75)
2. **First two weeks of an engagement?** Discovery and shadowing, measured baseline, data access and
   a profile, a one-page scope with success criteria, a first prototype on their data. (76-77)
3. **How do you prioritise between two customers' urgent requests?** By impact and commitments,
   transparently: tell both what you're doing and when; escalate to your manager if it's a real conflict.
4. **What do you send back to the product team?** Repeated workarounds, integration requests,
   failure modes, with counts and customer names. (75)

### Discovery and business
5. **How do you find the right problem?** Ask about the last real instance, volumes and minutes,
   costs of errors; shadow someone; find the unit of work. (76)
6. **How do you build a business case?** Cost per unit before and after with loaded costs; break-even
   automation rate; sensitivity on the shakiest input; agreed with their finance team. (76)
7. **Why is model cost usually irrelevant?** Human review minutes dominate; $0.04 of tokens vs $5 of
   labour per unit. Optimise review time. (76)
8. **How do you say no?** "Not in this phase because X; here's Y that gets most of the value; we'll
   revisit at the review." (76)

### Data
9. **First thing you do with a customer's export?** Profile it: encoding, types, nulls, formats,
   variants, duplicates, PII; send a findings memo. (77)
10. **How do you handle ambiguous dates?** Detect proven orders per value (a part > 12); if the column
    proves both or none, ask the customer. Never guess silently. (77)
11. **Where do you normalise data?** At the boundary, once, keeping the raw value; unknown categories
    fail loudly. (77)

### Privacy and security
12. **How do you keep PII from a model provider?** Pseudonymise consistently, restore after; or use
    the model via the customer's own cloud tenant; contractual ZDR and no training. (78)
13. **How do you detect card numbers without false positives?** Pattern + Luhn checksum. (78)
14. **How do you defend against prompt injection in customer documents?** Spotlighting, policy in
    code, least-privilege tools, validation rules on outputs, human approval for consequential
    actions; no single layer suffices. (22, 80)
15. **How do you make an audit log tamper-evident?** Hash chain with HMAC; anchor the head in
    append-only storage; log redacted arguments and result hashes. (83)
16. **What's in a security review for an AI product?** Data flow, providers and retention, SSO,
    encryption, audit, AI threats, subprocessors, certifications. (83)

### Building
17. **How do you make text-to-SQL safe?** Read-only replica and role, engine-level authorization
    (column privileges / authorizer), row and time limits, untrusted output. Not regexes. (79)
18. **How do you evaluate text-to-SQL?** Execution match against gold queries; watch for accidental
    matches and ambiguous definitions. (79)
19. **How do you evaluate document extraction?** Per-field precision and recall after normalisation;
    error analysis table; document-level exactness for STP. (80)
20. **How do you decide what to automate?** STP curve; threshold whose automated band meets the target
    accuracy at a lower confidence bound; customer picks the point. (80)
21. **Why not use the model's own confidence?** Poorly calibrated; use self-consistency, validation
    rules and logprobs; rules catch confident errors. (80)

### Integration and deployment
22. **How do you receive webhooks safely?** Verify HMAC over raw body, constant-time compare,
    timestamp tolerance, multiple secrets for rotation; ack fast, enqueue. (81)
23. **Why idempotency keys?** At-least-once delivery means duplicates; dedupe on event id with
    states for running and failed. (81)
24. **Intermittent 401s under load?** Token expiry mid-flight or a refresh stampede; refresh early,
    single flight, retry once on 401. (81)
25. **Deploying into a customer VPC?** One image, config by env, no secrets baked in, non-root,
    health checks, their model endpoint; preflight; runbook. (82)
26. **What breaks air-gapped?** Anything that downloads at runtime: packages, models, tokenizers,
    telemetry, CDNs. (82)

### Pilots and communication
27. **What makes a good pilot?** Hypothesis, measured baseline, success criteria, skeptics in the
    group, instrumentation, independent quality audit, a decision date. (85)
28. **Usage is low. Why?** Not in their workflow, wrong on cases they care about, slow review UI,
    team lead not bought in; sit with users. (85)
29. **How do you report bad news?** Early, specific, with a plan and dates; never hide a red. (85)
30. **How does the system improve during a pilot?** Corrections become gold examples; every change
    is tested against the growing eval set. (85)

## Behavioural stories to prepare (STAR)

Have one concrete story for each; the Harbor capstone and your own projects can supply several.

| prompt | what they're looking for |
|---|---|
| A time you dealt with an ambiguous problem | you created structure: questions, a scope, a metric |
| A time you said no to a stakeholder | you offered an alternative and kept the relationship |
| A time you delivered bad news | early, honest, with a plan |
| A time you learned a new domain fast | method: shadowing, reading their docs, asking experts |
| A time something you built failed in production | ownership, root cause, the fix, what changed after |
| A time you had to influence without authority | evidence, empathy for their constraints, persistence |
| Why FDE rather than product engineering? | you like customers and outcomes, not just code; specific examples |

Structure: **Situation** (one sentence), **Task** (your responsibility), **Action** (what *you*
did, specifically, most of the time here), **Result** (a number if possible), plus **what you'd do
differently**.

## Pitching your work for an FDE role

The [project pitch](project-pitch.md) frames Hermes Lite as an engineering project. For FDE roles,
lead with the customer story instead, using the Harbor Mutual capstone (lesson 86):

> "I ran a simulated deployment for an insurer's claims intake team: 9,000 emails a month at 14
> minutes each. I profiled their claims export and found the data problems before building, wrote
> the business case and pilot criteria, built extraction with per-field evals and a review
> threshold, plus a read-only SQL assistant with engine-level restrictions on PII columns, shipped it
> as a container with a preflight check for their environment, and wrote the week-4 pilot report:
> handle time down 47%, accuracy amber because the audit sample was too small to confirm 95%."

Every number in that pitch must come from your own run (the honesty rule in the project pitch).

Resume bullets in the FDE style (outcome, method, evidence):

- *Built an end-to-end AI intake pipeline for a simulated insurance engagement: data profiling,
  PII pseudonymisation, schema extraction with per-field evals and confidence-based routing; raised
  fully-correct documents from 42% to N% across K prompt/validation iterations.*
- *Designed safe text-to-SQL for business users: read-only connections with engine-level column
  restrictions, row/time limits and execution-match evals (N/M questions correct).*
- *Packaged the system for customer-hosted deployment (Docker, air-gapped compose with a local
  model) with a preflight checker and a tamper-evident audit log.*

## A 4-week FDE plan (on top of the main plan)

If you've done Parts 1-6 (or the [6-week plan](README.md)), add:

| week | build / read | practise |
|---|---|---|
| 1 | lessons 75-78; create the Harbor case; write the scope, business case and data memo | worked cases 1-2 out loud, 20 minutes each |
| 2 | lessons 79-81; extraction v1→v3 and the SQL assistant | questions 9-24; one coding drill a day |
| 3 | lessons 82-84; deploy, security note, demo recording | system design with the customer-constraints layer; customer simulation with a friend |
| 4 | lessons 85-86; status report; polish the portfolio | full mock: case + simulation + project deep dive; behavioural stories |

Next: back to the [interview prep plan](README.md)
