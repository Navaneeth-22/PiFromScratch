# Lesson 76: Discovery, scoping and the business case

**Code:** [`fde/roi.py`](../hermes_lite/fde/roi.py), `hermes-lite fde roi` · **Tests:** `tests/test_fde.py`

The most expensive mistake in a customer engagement is building the right thing for the wrong
problem. This lesson covers the first two weeks: finding the problem worth solving, agreeing what
"done" means, and putting a number on it.

## Discovery: find the unit of work

Customers describe solutions ("we need a chatbot", "can you summarise our documents?"). Your job is
to find the **unit of work**: one repeated task with a clear start and end, done many times, by
people whose time costs money. Claims, tickets, invoices, contract reviews, loan files, prior
authorisations, RFP answers.

Questions that find it, in roughly this order:

1. **"Walk me through the last one you did."** Not "how does it work": the last real one. People
   describe the official process when asked in general, and the real one when asked about Tuesday.
2. **"How many a month? How long does each take? Who does it?"** Volume × minutes × cost per hour.
3. **"What goes wrong, and what does it cost when it does?"** Errors, rework, delays, penalties.
4. **"Where does the input come from, and where does the output go?"** Systems, formats, owners.
5. **"How would you know if this got better?"** Their metric, not yours.
6. **"What have you tried before?"** Previous failed attempts are full of constraints nobody will
   volunteer otherwise.
7. **"Who has to say yes?"** Budget owner, security, legal, the team lead whose people will use it.

Then **watch someone do it** (sit with them, or a screen share). You'll learn more in an hour of
shadowing than in a week of meetings: the second monitor with the policy lookup, the spreadsheet
nobody mentioned, the sticky note with the exceptions.

### Map the workflow

Write the steps, the time each takes, and where judgment happens:

```
Harbor Mutual FNOL intake (14 min average)
 1. open email, read it                         2 min
 2. find policy (search by name if no number)   4 min    <- lookup: automatable
 3. decide claim type, check coverage           2 min    <- judgment: assist, don't automate yet
 4. key 12 fields into the claims system        5 min    <- extraction: automatable
 5. route to an adjuster team                   1 min    <- rules: automatable
```

This tells you where the minutes are (steps 2 and 4: 9 of 14 minutes), what to automate first, and
what to leave to people. It's also the diagram that makes executives nod.

## Scoping: what will we prove, and how?

A scope document fits on one page. A template:

<!-- figures: illustrative -->
> **Illustrative.** Filled in with the fictional Harbor Mutual numbers.

```markdown
# <Customer>: <workflow> pilot

Problem      9,000 FNOL emails/month take 14 min each to key in; storm backlogs reach 4 days.
Goal         Cut intake handling time 30%+ with no drop in accuracy.
In scope     Email FNOLs for auto and property; extraction + policy lookup; human approves every claim.
Out of scope Phone and portal claims; coverage decisions; payments; writing back to the claims system (phase 2).
Baseline     14.0 min/claim (time study, 200 claims, week of Oct 5); 4% keying errors (QA sample).
Success      ≥30% lower handle time; audited accuracy ≥ baseline; ≥70% of pilot users active weekly.
Pilot        6 weeks, 20 handlers, read-only access to claims DB, email via shared mailbox export.
Data & security  No PII leaves Harbor's Azure tenant; audit log of every AI action; SSO.
Team         Marcus Bell (champion), Ruth Adeyemi (team lead), Sam Ortiz (security), Kenji Mori (DBA), you.
Decision     Week 6 steering meeting: roll out, extend, or stop.
Risks        Mailbox export delayed by IT; handlers distrust automation; storms during the pilot.
```
<!-- /figures -->

Every line prevents a failure from lesson 75's table. In particular:

- **"Out of scope"** is the most valuable section. It's what you point at in week 4 when someone asks
  for "just one more thing".
- **"Baseline"** must be *measured before you start*. Afterwards, nobody remembers how long it took,
  and everyone remembers it took less.
- **"Decision"** turns a pilot into an experiment with an end. Pilots without a decision date become
  zombie projects (lesson 85).

## The business case

Customers buy cost per unit, not tokens. `fde/roi.py` puts the numbers side by side:

```bash
hermes-lite fde roi --units 9000 --minutes 14 --rate 48 \
    --automation 0.3 --review-minutes 6 --llm-cost 0.04 \
    --error-rate 0.04 --new-error-rate 0.02 --cost-per-error 90 \
    --platform 6000 --build 150000
```
<!-- result: lesson76 | synthetic -->
> **Synthetic data.** Harbor Mutual's volumes, minutes and costs are assumptions for a fictional customer; the arithmetic is `fde/roi.py`'s.

```
today        9,000 units/month x 14 min at $48/h = $133,200/month ($14.80/unit)
with AI      30% automated, 6 min on the rest, $0.04 LLM/unit, $6,000/month platform = $52,800/month ($5.87/unit)
savings      $80,400/month · 1,470 staff hours/month
payback      1.9 months on a $150,000 build · 3-year net $2,744,400
break-even   automation rate 0% (at these review minutes and costs)
note         model cost is 1% of the new cost: optimise human minutes, not tokens
```
<!-- /result -->

Three things to take from this output:

1. **Model cost is a rounding error** in most enterprise workflows: $360 of LLM spend against
   $30,000 of human review time. Engineers instinctively optimise tokens; the money is in the review
   minutes. A better review UI that saves 1 minute per claim is worth more than a model 10x cheaper.
2. **Break-even automation rate** (`breakeven_automation_rate`): how much must go straight through
   with no human before the project saves anything. Here it's 0% because assisted review (6 min instead
   of 14) pays on its own. If review barely got faster, break-even might be 60%, and your prototype's
   40% would mean "not viable as automation; maybe viable as assistance".
3. **Sensitivity** (`sensitivity(b, s, "automation_rate", [...])`): which assumption the case
   hinges on. If savings go negative when review takes 10 minutes instead of 6, the pilot must
   measure review time carefully.

Use **loaded cost** (salary + benefits + overhead, typically 1.3-1.5x salary), and get the customer's
finance team to agree the inputs. A business case built on numbers *they* supplied is one they'll
defend to their CFO.

### Value isn't only cost

Some projects are justified by speed (claims paid faster → retention), quality (fewer errors →
less leakage), capacity (absorb storm volume without temps), or risk (every decision audited).
Write these down too, but put a number on at least one: "4-day storm backlog → same day" is
concrete; "improved customer experience" is not.

## Saying no well

You will be asked for things that are out of scope, infeasible, or unwise. The pattern:

> "We can't do X in this pilot because Y. What we can do is Z, which gets you most of the value.
> Let's add X to the phase 2 list and revisit it at the week 6 review."

Examples: "fully automate coverage decisions" (no: liability and regulation; assist the adjuster
instead), "99.9% accuracy on all claims" (no: offer 99% on the automated share, humans on the rest,
lesson 80), "connect to all 14 systems" (no: one input, one output for the pilot).

## Interview questions

1. A bank says "we want to use AI for customer service". What do you do in your first meeting?
2. How do you measure a baseline for a workflow nobody has ever timed?
3. In a hypothetical deployment the model costs $0.04 per document and human review costs $4. Where do you focus optimisation?
4. What's a break-even automation rate, and why does it change how you pitch the project?
5. A stakeholder keeps adding requirements mid-pilot. How do you handle it without damaging the relationship?
6. Estimate the annual value of automating invoice processing for a company with 50,000 invoices a year.

## Exercises

1. Write the one-page scope for Harbor Mutual using the template, from the README's facts.
2. Run `hermes-lite fde roi` with Harbor's numbers and `--automation 0 --review-minutes 12`. Is the
   project viable as pure assistance? What review time makes it break even?
3. Use `roi.sensitivity` to find which single input moves Harbor's monthly savings most when
   varied ±25%. That's the number your pilot must measure most carefully.
4. Role-play: ask a friend to be a claims director who "wants AI". Run 20 minutes of discovery
   using the seven questions. What did shadowing questions reveal that general ones didn't?

Next: [Lesson 77: Messy customer data](77-messy-data.md)
