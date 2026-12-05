# Lesson 85: Pilots, adoption and stakeholders

**Code:** [`fde/pilot.py`](../hermes_lite/fde/pilot.py), `hermes-lite fde pilot` · **Tests:** `tests/test_fde.py`

Most enterprise AI projects that fail don't fail on the model. They fail because nobody agreed what
success meant, nobody measured it, the people who were supposed to use the tool didn't, or the pilot
never ended. A pilot is an **experiment with an exit decision**, and running one well is a core
FDE skill.

## Design the pilot

Set these at kickoff, in writing (the scope doc from lesson 76), with the sponsor:

<!-- figures: illustrative -->
> **Illustrative.** The fictional Harbor Mutual pilot design: the targets are the ones agreed at kickoff in the case.

| element | Harbor example | why |
|---|---|---|
| hypothesis | "AI-assisted intake cuts handle time ≥30% without lowering accuracy" | a pilot tests a claim |
| baseline | 14.0 min/claim, 4% errors, measured before the pilot | no baseline, no proof |
| success criteria | adoption ≥70% weekly active; handle time −30%; audited accuracy ≥95% (lower bound) | the exit decision |
| users | 20 handlers from 2 teams, including skeptics | champions alone give rosy numbers |
| duration | 6 weeks | long enough to get past novelty, short enough to decide |
| instrumentation | every unit emits an event (below) | measure, don't survey |
| quality audit | QA re-checks a random 10% | quality must be measured independently of the tool |
| decision | week 6 steering meeting: roll out, extend with changes, or stop | pilots without an end become zombies |
| roles | sponsor (Dana), champion (Marcus), team lead (Ruth), you | someone must own each thing |
<!-- /figures -->

**Include skeptics.** If the pilot group is only enthusiasts, results won't hold at rollout, and the
skeptics will say so. Their objections in week 2 are free requirements.

## Instrument everything

The product emits one event per unit of work:

```json
{"ts": "2026-11-03T14:02", "user": "adj-07", "unit": "CLM-1042", "outcome": "edited",
 "handle_minutes": 6.5, "reviewed_correct": true, "corrections": {"estimated_amount": 1800}}
```

`outcome` is the key field: **automated** (no human touch), **accepted** (approved as is),
**edited** (human fixed something), **rejected** (human did it by hand). The mix tells you more
than any survey: a rising rejection rate means people have stopped trusting it, even if they say
it's fine.

## The scorecard and the status report

```bash
hermes-lite fde pilot ~/harbor/pilot_events.jsonl --baseline-minutes 14 --licensed 20 --customer "Harbor Mutual"
```
<!-- result: lesson85 | synthetic -->
> **Synthetic data.** Four weeks of generated pilot events from the fictional Harbor Mutual case (`pilot_events.jsonl`).

```markdown
# Pilot status: Harbor Mutual

**Overall: 🟡 AMBER** · 1,609 units · 16/20 users active this week · 175 staff hours saved so far

## Success criteria
| criterion | target | now | status |
|---|---|---|---|
| Weekly active users ≥ 70% of licensed | 70% | 80% | 🟢 |
| Handle time down ≥ 30% vs baseline | 30% | 47% | 🟢 |
| Audited accuracy ≥ 95% (lower 95% bound) | 95% | 91% | 🟡 |

Audited quality: 137/143 correct = 95.8% (95% CI lower bound 91.1%; audit more units to tighten it).
Outcomes: automated 21%, accepted 46%, edited 27%, rejected 6%

## Trend
| week | units | active users | accepted | avg minutes |
|---|---|---|---|---|
| 2026-W45 | 393 | 8 | 54% | 10.1 |
| 2026-W46 | 411 | 12 | 64% | 7.9 |
| 2026-W47 | 419 | 15 | 75% | 6.4 |
| 2026-W48 | 386 | 16 | 76% | 5.5 |
```
<!-- /result -->

How to read it, and what you'd say to Dana and Marcus:

- **Adoption is measured on the latest week**, not "ever used it": someone who tried it once in
  week 1 isn't adopted. 16 of 20 is above target.
- **Handle time is down 47%** in this synthetic case: that's the headline. Note what's included (automated units count at
  0.5 min), and that week 1 was slower while people learned the tool.
- **Quality is amber, not red, and it's an evidence problem.** 95.8% observed, but 143 audited units
  only support "at least 91%" at 95% confidence (the Wilson bound from lesson 80). The fix isn't
  the model; it's auditing more units. Recommend raising the audit rate to 20% for two weeks. This
  is the kind of honest, specific statement that earns trust with a COO.
- **Edited at 27%** is the improvement backlog: which fields get corrected most?

### The weekly status update

Send it every week, same day, same format, even when nothing changed. `status_report` produces the
skeleton; add three short sections by hand:

```markdown
## Highlights
- Storm on Nov 18: 412 claims in 2 days handled with no backlog (previous storm: 3-day backlog).
## Risks and mitigations
- Night shift (4 users) hasn't logged in: training session booked Thursday with Ruth.
- Audited sample too small to confirm accuracy target: QA audit rate raised to 20% for 2 weeks.
## Asks
- Kenji: read access to the policy endorsements table by Friday (blocks auto-fill of coverage).
```

Red/amber/green against criteria everyone agreed on makes the conversation about the plan,
not about opinions. **Never hide a red.** A sponsor surprised by bad news at week 6 stops trusting
every earlier green.

## Adoption is a design problem

When people don't use the tool, it's almost always one of:

| symptom | likely cause | fix |
|---|---|---|
| low logins | not in their workflow (another tab, another login) | embed in the system they already use; SSO |
| high rejection | wrong on cases they care about | error analysis on rejected units; fix those first |
| high editing on one field | systematic error | targeted fix + eval cases (below) |
| "faster to do it myself" | review UI is slow | lesson 76: review minutes are the cost |
| one team uses it, another doesn't | their team lead isn't bought in | involve them; their objections are requirements |

**Sit with users in week 1 and week 3.** Watching someone use your tool for an hour beats any dashboard.

## Close the loop: corrections become evals

Every **edited** unit is a free, high-value label: a human told you the right answer on exactly the
kind of input the system gets wrong. `corrections_to_gold` turns them into gold examples:

```python
gold = corrections_to_gold(events, predictions)   # accepted → confirms the prediction, edited → applies the fix
```

Add them to the extraction eval set (lesson 80) every week. Over a pilot the eval set grows from 20
hand-labelled documents to hundreds drawn from real traffic, weighted toward the hard cases, and
every prompt or model change is tested against them before it ships (lessons 20-21). This loop
is the single biggest reason pilots improve week over week.

## Stakeholders

| person | wants | give them |
|---|---|---|
| executive sponsor | the outcome, the money, no surprises | the weekly status, the business case, early warning of reds |
| champion | the project to succeed, credit | wins to share upward, a voice in priorities |
| team lead / users | their job made easier, not harder | responsiveness: their reported issue fixed by Friday |
| IT / security | no incidents, no extra work | precise answers, preflight output, documentation |
| your own company | a reference customer, product feedback | a case study, the list of repeated requests |

The underrated skill: **responsiveness to users**. A handler who reports a bug on Monday and sees it
fixed on Wednesday becomes your advocate. Fix the small things fast.

## Ending the pilot

At the decision meeting, present: criteria vs results, what you learned, the cost and plan for
rollout (lesson 76's numbers, now measured rather than assumed), the risks, and a recommendation.
"Extend with changes" is a legitimate outcome; "stop" is too, and stopping a project that doesn't
work, cleanly and with clear reasons, builds more long-term trust than dragging it on.

## Interview questions

1. Design the success criteria for a 6-week pilot of an AI assistant for a customer support team.
2. Users say they love the tool but usage is flat. What do you investigate?
3. In a hypothetical pilot, accuracy is 96% on 100 audited cases and the target is 95%. Is it met?
4. How do you turn user corrections into a better system without retraining a model?
5. Tell me about a time a project you worked on was in trouble. How did you communicate it?
6. The sponsor wants to extend the pilot "a bit longer" for the third time. What do you do?

## Exercises

1. Write the week-4 status report for Harbor Mutual with highlights, risks and asks.
2. Add per-field correction counts to the scorecard: which field gets edited most each week?
3. Add a `weeks_to_target(criterion)` projection from the trend: at this rate, when will the
   accuracy lower bound reach 95% if the audit rate doubles?
4. Use `corrections_to_gold` to add the edited units to an eval set, and write the weekly job
   (lesson 39's queue) that does it automatically.

Next: [Lesson 86: Capstone: the Harbor Mutual engagement](86-capstone-engagement.md)
