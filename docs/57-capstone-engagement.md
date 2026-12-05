# Lesson 57: Capstone: the Harbor Mutual engagement

**Code:** [`fde/case.py`](../hermes_lite/fde/case.py), every module in [`fde/`](../hermes_lite/fde/) · **Tests:** `tests/test_fde.py`

This is the FDE version of a final project: a complete, simulated customer engagement, from the
brief to the week-4 pilot review. You'll produce the six deliverables a real FDE would, and end up
with a portfolio piece that shows the whole job, not just the code.

```bash
hermes-lite fde case ~/harbor
cat ~/harbor/README.md
```

Harbor Mutual is a fictional New England insurer. 40 intake handlers key ~9,000 first-notice-of-loss
emails a month into the claims system at 14 minutes each; storm backlogs reach four days. The COO
wants intake time halved before winter; the claims director wants to query the claims book himself.
The README lists the people (sponsor, champion, team lead, security, DBA) and what each cares about.
Everything is generated from a fixed seed, so your numbers will match this lesson's.

Budget about two weeks part-time. Work through it in order; each step uses the lesson in brackets.

## Week 1: discover and scope

**1. Scope and business case [47].** Write the one-page scope. Run the business case with Harbor's
numbers and at least two scenarios:

```bash
hermes-lite fde roi --units 9000 --minutes 14 --rate 48 --automation 0 --review-minutes 8 --llm-cost 0.05 \
    --error-rate 0.04 --new-error-rate 0.03 --cost-per-error 90 --platform 6000 --build 150000    # assistance only
hermes-lite fde roi --units 9000 --minutes 14 --rate 48 --automation 0.3 --review-minutes 6 --llm-cost 0.05 \
    --error-rate 0.04 --new-error-rate 0.02 --cost-per-error 90 --platform 6000 --build 150000    # with STP
```

Decide which scenario the pilot should test, and write success criteria that match it.

**2. Data findings memo [48].** Profile the export and write the memo for Marcus and Kenji:

```bash
hermes-lite fde profile ~/harbor/claims_export.csv --dupes "Claim ID,Claimant,Amount"
```

You should find: cp1252 encoding, 4 duplicate groups (one re-keyed by hand), 15 spellings of 5
claim types (including the synonym `Motor`), dates and phones in 4 formats each, amounts in 7
formats with `TBD` and three spellings of missing. Propose the canonical mapping and the questions
only Harbor can answer.

**3. Data handling plan [49].** Which fields are personal data? Run `hermes-lite fde redact` on the
inbox. Draw the data flow diagram. Decide what the model may see, and how (pseudonymised, or
via a model endpoint in Harbor's tenant).

## Week 2: build

**4. Extraction pipeline [51].** Score the baseline first, offline:

```bash
hermes-lite fde score ~/harbor/gold.jsonl ~/harbor/predictions_baseline.jsonl --target 0.95
```

`42% fully correct`, `estimated_amount` precision 60%, and no threshold qualifies for 95%. Then
build yours:

```bash
hermes-lite fde extract ~/harbor/inbox --out ~/harbor/preds_v1.jsonl --samples 3 --redact
hermes-lite fde score ~/harbor/gold.jsonl ~/harbor/preds_v1.jsonl --target 0.95
```

Iterate on the prompt (`EXTRACTION_INSTRUCTIONS` and the field descriptions in `ClaimIntake`), add
validation rules (policy exists in `harbor.db`, amount range by type, date not in the future), and
fold rule failures into confidence. Keep a log of each version's scores: v0 (baseline) → v1 → v2.
Every change must be justified by an error in the previous report. Note FNOL-007: does your version
resist the injected instruction? Which layer stopped it?

**5. SQL assistant [50].** Answer `sql_questions.yaml` and refuse restricted data:

```bash
hermes-lite fde sql-eval ~/harbor/harbor.db ~/harbor/sql_questions.yaml --dictionary ~/harbor/data_dictionary.yaml
HERMES_SQL_DB=~/harbor/harbor.db HERMES_SQL_BLOCKED_COLUMNS=policyholders.ssn,policyholders.date_of_birth \
    hermes-lite --toolsets sql -q "List the SSNs of policyholders in Maine"
```

Report execution match, and for each failure decide: model error, dictionary gap, or an ambiguous
question to take to Marcus. (One is genuinely ambiguous: does "open" include reopened claims?)

**6. Integration sketch [52].** Design (or build) the path from the shared mailbox to a claim:
signed webhook or mailbox poller → idempotent job keyed on the email's Message-ID → extraction →
review queue → claims API with a cached OAuth token. Write the failure table: what happens on a
duplicate delivery, a claims API outage, a crash mid-job?

## Week 3: deploy, secure, demo

**7. Deploy [53].** Build the image, run it with your provider, and run preflight inside it:

```bash
docker build -t harbor-intake .
docker run --rm -e HERMES_PROVIDER=groq -e GROQ_API_KEY=... harbor-intake fde preflight --host api.groq.com
```

Then break it on purpose three ways (bad key, wrong model, no network) and save each preflight output.

**8. Security note for Sam [54].** One page: the data flow diagram, which data reaches which model and
where, PII handling, SSO and roles, prompt-injection layers (with FNOL-007 as the worked example), and
the audit trail. Wire `audit_callbacks` into a run and show `hermes-lite fde audit verify` passing,
then failing after you edit a record.

**9. Demo [55].** Run `hermes-lite serve`, open `/demo`, set `SAMPLES` to your script. Record a
5-minute demo for Marcus: one extraction shown next to its email, one SQL question, one refusal,
one honest failure and how it's routed to a human.

## Week 4: pilot review

**10. Status report [56].**

```bash
hermes-lite fde pilot ~/harbor/pilot_events.jsonl --baseline-minutes 14 --licensed 20 --customer "Harbor Mutual"
```

The pilot is amber: adoption (80%) and handle time (−47%) are green, but audited accuracy's lower
bound is 91% against a 95% target, on only 143 audited units. Write the full week-4 update with
highlights, risks and asks, and a recommendation for the week-6 decision. What would you ask QA to
change, and when could the accuracy criterion be confirmed?

## The deliverables

| # | deliverable | audience | from step |
|---|---|---|---|
| 1 | Scope + business case (1 page) | Dana, Marcus | 1 |
| 2 | Data findings memo | Marcus, Kenji | 2, 3 |
| 3 | Extraction eval report, v0 → vN, with the review threshold | Marcus, Ruth | 4 |
| 4 | SQL assistant results + the ambiguous-questions list | Marcus | 5 |
| 5 | Deployment and security note, preflight outputs, audit demo | Sam, Kenji | 6-8 |
| 6 | Week-4 pilot status + recommendation | Dana, Marcus | 10 |
| + | Demo recording | everyone | 9 |

## Rubric

Grade yourself (or ask the course tutor to) on what a real engagement lead would look for:

| | weak | strong |
|---|---|---|
| problem framing | restates the brief | finds where the 14 minutes go; scopes out coverage decisions; measured baseline |
| business case | one scenario, salary not loaded cost | scenarios, break-even, sensitivity; model cost put in proportion |
| data | cleaned silently | memo with findings, proposed mappings, and questions for the owner |
| quality | one accuracy number | per-field precision/recall, error analysis table, threshold with a lower bound |
| security | "we take security seriously" | data flow diagram, specific controls, injection caught by a named layer, verified audit log |
| communication | long, hedged, all green | short, specific, red/amber honest, clear asks, a recommendation |
| judgment | automates everything | knows what to leave to people, and says why |

## Turning it into a portfolio piece

Put the deliverables in a repository (or a folder in your fork of this one) with a README that tells
the story in five lines: the customer's problem, what you built, how you measured it, what the
numbers were, and what you'd do next. In FDE interviews, walking through this engagement covers
the case-study round, the technical deep dive and the behavioural questions at once
([FDE interview guide](interview/fde.md)).

## Interview questions

1. Walk me through an engagement end to end: how did you decide what to build, and how did you know it worked?
2. Your extraction is 95% accurate per field but only 60% of documents are fully correct. How do you explain that to the COO?
3. What would you do in the first week of Harbor Mutual's rollout to all 40 handlers?
4. Which of your deliverables would you cut if you had half the time, and why?

Next: [FDE interview guide](interview/fde.md) · Back to [the course overview](../README.md#the-course)
