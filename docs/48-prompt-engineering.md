# Lesson 48: Prompt engineering and prompt management

**Code:** [`prompts.py`](../hermes_lite/prompts.py), [`prompt_library/intent_classifier.yaml`](../hermes_lite/prompt_library/intent_classifier.yaml), [`datasets.py`](../hermes_lite/datasets.py) · **Tests:** `tests/test_prompts.py` · **Run:** `uv run python -m hermes_lite.prompts`

Every lesson so far has written prompts: system prompts for the agent, summarisation prompts for compression,
judge prompts for evals. This lesson treats prompts the way a job treats them. A prompt is code that a model
runs. It gets version control, review, tests and measurement, and a change to it is shipped like any other
change: compared on an eval set, rolled out gradually, and able to be rolled back.

Interviewers rarely ask "write me a clever prompt". They ask how you know a prompt change is an improvement,
how you'd manage fifty prompts across a team, why a prompt that worked last month broke after a model upgrade,
and when few-shot examples help. Those are engineering questions, and this lesson answers them with
measurements.

## What you'll learn

- The parts of a production prompt, and the techniques that reliably help.
- Versioned templates and a registry: immutable versions, content hashes, diffs, variable checks.
- How to measure a prompt change: accuracy, parse failures, prompt size, and whether the difference is real.
- Few-shot examples: how many, chosen how, and what happens on inputs unlike your examples.
- Automatic prompt optimisation, and the winner's curse that comes with it.
- Reasoning prompts and reasoning models, and when asking for reasoning helps.
- Prompts in production: caching, model upgrades, ownership and rollout.

## 1. What a production prompt contains

Most production prompts have the same parts, roughly in this order:

| Part | Example | Why it's there |
|---|---|---|
| Role and context | "You classify support tickets for an online shop." | Sets vocabulary and defaults |
| Task | "Classify the ticket into one of these intents:" | The one thing the model must do |
| Definitions | "billing: charges, refunds, invoices, ..." | Removes ambiguity the model can't resolve alone |
| Constraints | "If two intents apply, choose the one the customer wants solved first." | Decides the edge cases you have seen |
| Output format | "Answer with only the intent name." or a JSON schema | So code can parse the answer |
| Examples | "Ticket: ... Intent: billing" | Shows the mapping instead of describing it |
| Input | "Ticket: {ticket}" | The variable part, clearly delimited |

A few techniques help across models, and the model providers' own guides recommend them:

- **Be specific and explicit.** State the audience, the length, the format and what to do in the edge cases. A
  model can't read your mind, and a new colleague couldn't either. A good test: would a smart contractor with
  no context produce what you want from this text alone?
- **Give the reason behind a rule.** "Never use ellipses because a text-to-speech engine will read this" works
  better than "NEVER use ellipses", because the model can generalise from the reason.
- **Delimit inputs.** Put documents, tickets and user text in clearly marked sections (headings, `Ticket:` lines
  or XML-style tags), so the model can tell your instructions from the data. This matters for security too
  (lesson 22): text inside the data section is data.
- **Long documents first, question last.** With long context, putting the documents at the top and the
  instructions and question at the end tends to give better answers.
- **Say what to do, not only what not to do.** "Write in flowing paragraphs" beats "don't use bullet points".
- **Use the system prompt for the role and stable rules**, and the user turn for the task and its inputs.
- **Split complex tasks into steps** (prompt chaining, lesson 46), rather than writing one prompt that does five
  things and checking none of them.

None of these is guaranteed to help on your task with your model. That is the point of the rest of the lesson:
you write a candidate, then you measure it.

## 2. Prompts as versioned artifacts

The prompt library is a YAML file per prompt, checked into the repository:

```yaml
name: intent_classifier
versions:
  - version: 3
    note: strict output format so a plain parser works
    text: |
      Classify the customer support ticket into one of these intents:
      {label_descriptions}
      Answer with only the intent name, nothing else.

      Ticket: {ticket}
      Intent:
```

`PromptRegistry.from_dir()` loads every file. Four rules make it safe to change prompts:

1. **Published versions are immutable.** `register` raises if version 3 is registered again with different text.
   To change a prompt you add version 5. Otherwise a log line saying "v3" could mean two different prompts.
2. **Callers pin a version.** `reg.get("intent_classifier", 3)` in production; `reg.get("intent_classifier")`
   (latest) only in experiments. Moving production from v3 to v4 is a reviewed one-line change that can be
   rolled back.
3. **Every call logs the prompt's hash.** `t.sha` is the first 10 hex digits of SHA-256 of the text. Put it in
   the trace (lesson 16) with the model name, so when an output looks wrong you can tell exactly which prompt
   produced it, even if someone edited a file without bumping the version.
4. **Rendering checks the variables.** `render` raises on a missing variable *and* on an unexpected one. The
   second check catches typos: `render(tikcet=...)` would otherwise leave `{ticket}` unfilled, or with some
   template engines silently insert nothing, and the model would classify an empty ticket.

`reg.diff("intent_classifier", 2, 3)` gives a unified diff, which is what a reviewer should see in a pull request:

```diff
--- intent_classifier@v2
+++ intent_classifier@v3
@@ -1,5 +1,6 @@
 Classify the customer support ticket into one of these intents:
 {label_descriptions}
+Answer with only the intent name, nothing else.
```

**Repository or prompt platform?** Keeping prompts in the repository means they are reviewed, tested in CI and
deployed with the code that parses their output, which is usually what you want. Prompt management platforms
(LangSmith, Langfuse, PromptLayer, Humanloop-style tools) let non-engineers edit prompts and change them
without a deploy, with versioning and evaluation built in. The trade-off is that a prompt change can then
break the code that parses the output without any code review. If you use one, keep the same rules: immutable
versions, pinned labels such as `production` that move only after an eval passes, and the version logged on
every call.

## 3. Measuring a prompt

<!-- lesson-results: simulated -->
> **Simulated.** Every number from here on comes from `InContextModel`, a stand-in classifier, on generated tickets.
> The numbers show how prompt changes behave and how to measure them. They are not scores of a real LLM; don't quote
> them as findings. Run the same experiment on a real model to get numbers you can use.

To measure prompts offline we need a model whose behaviour depends on the prompt. `InContextModel` is a
transparent stand-in for an LLM doing classification. It can only use what the prompt contains:

- **Zero-shot**, it compares the ticket with each label line (`- billing: charges, refunds, ...`), so better
  label descriptions help.
- **With examples**, it takes a similarity-weighted vote of the 3 examples most similar to the ticket, so which
  examples you show matters.
- **Without an explicit format instruction** it answers in a sentence ("The intent of this ticket is billing."),
  like a chatty model.

Real models are far stronger and noisier than this, but they respond to the same three levers, so the
measurements below show the shape of real effects. The data is `support_tickets()` from `datasets.py`: 600
generated tickets in 5 uneven classes (technical 163, billing 140, account 131, shipping 91, cancellation 75),
with distracting sentences from other topics in 35% of them ("I was charged $12 last month." inside a
cancellation ticket). It is split 360 / 120 / 120 into an example pool, a dev set and a test set.

`evaluate_prompt(model, template, data, ...)` renders the template for each ticket, calls the model, parses the
reply, and reports accuracy, the parse-failure rate, per-class accuracy and the average prompt size:

<!-- result: prompts | simulated | ignore=5 -->
> **Simulated.** The "model" is a transparent stand-in classifier and the tickets are generated, so these numbers show
> how the levers behave, not how a real LLM scores. Run the experiment on a real model before quoting a figure.

| Version | Change | Accuracy (strict parser) | Parse failures | Accuracy (lenient parser) | Prompt tokens |
|---|---|---|---|---|---|
| v1 | bare label names | 0.000 | 100% | 0.208 | ~58 |
| v2 | describe each label | 0.000 | 100% | 0.700 | ~174 |
| v3 | "Answer with only the intent name" | 0.700 | 0% | 0.700 | ~186 |
| v4 | + 5 examples chosen per ticket | 1.000 | 0% | 1.000 | ~311 |
<!-- /result -->

Read it row by row:

- **v1 → v2: definitions.** With bare names, the model is at chance (0.208 with 5 classes is about 1 in 5). The
  ticket "Stop renewing my membership" shares no word with `cancellation`. Describing each label ("cancelling or
  ending a subscription or plan, closing the account, stopping renewals") lifts it to 0.700. Real models know
  what "cancellation" means, so the gain is smaller for them, but descriptions still decide the cases your
  labels leave ambiguous. Is "I want to close my account" `account` or `cancellation`? Only your definition
  says.
- **v2 → v3: the output format.** v2 was right 70% of the time and still scored 0.000, because every reply was a
  sentence and the strict parser expects exactly a label. A lenient parser (accept a reply mentioning exactly one
  label) recovers it, but lenient parsing breaks in its own ways: "This is billing, not shipping" mentions two
  labels. The fix is in the prompt, or better, in the API: structured outputs with an enum schema (lesson 14)
  make an invalid label impossible.
- **v3 → v4: examples.** Five examples, picked as the most similar tickets in the pool, reach 1.000, at 1.7× the
  prompt tokens. The next section shows why that number is too good to believe.

**Always report parse failures separately.** "Accuracy fell from 0.70 to 0.00" and "the model got worse" are
different diagnoses. The first one is fixed by a parser or a format instruction, not by a better model.

## 4. Few-shot examples: how many, and which

`FewShotSelector(pool, k, strategy)` chooses examples for each input:

- `random`: k random examples from the pool, the same distribution every time.
- `similar`: the k pool examples most similar to the input (Liu et al., 2022, "What Makes Good In-Context
  Examples for GPT-3?", showed nearest-neighbour selection beating random).
- `mmr`: Maximal Marginal Relevance: similar to the input but not to each other, scoring each candidate as
  0.7 × similarity to the input − 0.3 × its highest similarity to an example already chosen.
- `balanced`: the most similar example from each class, so every label is shown once.

Accuracy on the 120 test tickets with v4:

<!-- result: prompts | simulated -->
> **Simulated.** The "model" is a transparent stand-in classifier and the tickets are generated, so these numbers show
> how the levers behave, not how a real LLM scores. Run the experiment on a real model before quoting a figure.

| k | Prompt tokens | random | similar | mmr | balanced |
|---|---|---|---|---|---|
| 0 | ~185 | 0.700 | | | |
| 1 | ~209 | 0.425 | 0.992 | 0.992 | 0.992 |
| 3 | ~257 | 0.358 | 1.000 | 0.992 | 1.000 |
| 5 | ~306 | 0.450 | 1.000 | 0.992 | 1.000 |
| 10 | ~438 | 0.467 | 1.000 | 1.000 | 1.000 |
<!-- /result -->

Two findings:

1. **Bad examples are worse than none.** Random examples dropped accuracy from 0.700 to 0.358–0.467. In the
   stand-in this happens because the vote over irrelevant examples outweighs the label descriptions. Real models
   are more robust, but they show the same family of effects: Zhao et al. (2021, "Calibrate Before Use") found
   models biased toward the label that appears most often in the examples and the label that appears last, and
   Lu et al. (2022, "Fantastically Ordered Prompts") found accuracy swinging from near-chance to strong just by
   reordering the same examples. Examples are powerful, which is exactly why they can hurt.
2. **Each example costs tokens on every call.** About 25 tokens per example here, often hundreds for real tasks.
   At 1 million calls a month, 10 examples of 100 tokens each is a billion input tokens a month. Prompt caching
   (lesson 26) only helps if the examples are the same for every call, and per-input selection makes them
   different. Static examples cache, dynamic examples don't.

### The honest test: wording the pool has never seen

The 1.000 above is too good, and the reason matters. The generator builds tickets from 8 phrasings per class,
so almost every test ticket has a near-twin in the pool, and "most similar example" means "the same ticket with
a different order number". Production traffic isn't like that: new products, new complaints and new phrasings
arrive every week.

`support_tickets(templates=(0, 6))` builds the pool from 6 phrasings per class, and `templates=(6, 8)` builds 200
test tickets from the other 2 (a test checks that the two share no ticket). The same comparison:

<!-- result: prompts | simulated -->
> **Simulated.** The "model" is a transparent stand-in classifier and the tickets are generated, so these numbers show
> how the levers behave, not how a real LLM scores. Run the experiment on a real model before quoting a figure.

| Prompt | Accuracy on unseen wording |
|---|---|
| v3 zero-shot | 0.410 |
| v4, 5 random examples | 0.260 |
| v4, 5 most similar examples | 0.410 |
| v4, 5 balanced examples (one per class) | 0.495 |
<!-- /result -->

Everything drops, and the ranking changes. "Most similar" no longer helps, because the most similar examples
are no longer similar. One example per class does best, because covering every label matters more than
closeness. The general lessons:

- **Build the test set to resemble future traffic, not the example pool.** If examples and test items come from
  the same source, deduplicate near-twins or split by time or by template. Lesson 53 measures the same
  leakage effect on a trained classifier.
- **Measure on the slice you're worried about.** An overall score can hide a collapse on new phrasings.

## 5. Is the difference real?

Every number above comes from 120 or 200 items, so each has noise. With paired results (both prompts run on the
same tickets), use the paired bootstrap from lesson 20. For v3 vs v4 on the test set:

<!-- result: prompts | simulated -->
> **Simulated.** A paired bootstrap on the stand-in model's answers to generated tickets.

```text
diff +0.300, 95% CI (+0.225, +0.383), significant True
```
<!-- /result -->

That difference is real. Most prompt tweaks are not like this. A typical change moves accuracy by 1 to 3
points, and on 120 items one item is 0.8 points, so the confidence interval is several points wide and a
"+2 points" result is often noise. Rules of thumb:

- Report a confidence interval with every comparison, and read it before the point estimate.
- Use paired comparisons on the same items: they remove the item-difficulty noise and need far fewer items.
- For a real model, run each item several times or at temperature 0, and report variance across runs (lesson 20).
- Decide the metric and the eval set before you start changing the prompt.

## 6. Automatic prompt optimisation and the winner's curse

If you can score a prompt, you can search for a better one. The simplest optimiser, `search_fewshot`, tries 30
random sets of 5 static examples, scores each on a small dev set (40 tickets) and keeps the best. Tools such as
DSPy (Khattab et al., 2023) do a smarter version of the same thing: they propose instructions and choose
examples (often from the model's own successful runs) to maximise a metric on a training set.

The result:

<!-- result: prompts | simulated -->
> **Simulated.** Stand-in model, generated tickets: the winner's curse shows up in any model, these exact numbers don't.

```text
dev accuracy of candidates: worst 0.175, best 0.475
the winner on the test set: 0.383   (average candidate on test: 0.363)
```
<!-- /result -->

The winner looked 0.475 on dev and was 0.383 on unseen data. Most of its apparent lead was noise: on 40 items,
the standard error of an accuracy near 0.4 is about √(0.4 × 0.6 / 40) ≈ 0.077, so among 30 candidates some will
score 1 to 2 standard errors above their true value by luck, and picking the maximum picks the luckiest. This is
the **winner's curse**, and it applies to any search: prompts, hyperparameters, model choices, A/B tests run many
times.

The defences are the same everywhere:

1. **Three splits.** Optimise on train, choose on dev, report on a test set touched once. Never report the score
   the search maximised.
2. **Bigger dev sets for bigger searches.** The more candidates you compare, the more luck the best one has.
3. **Expect regression to the mean.** A gain found by searching will shrink on fresh data. Plan for it.

## 7. Reasoning: chain-of-thought and reasoning models

Asking a model to reason before answering ("think step by step", or a scratchpad section before the answer)
improves multi-step tasks such as maths, logic and multi-hop questions (Wei et al., 2022, chain-of-thought
prompting). Reasoning models (lesson 44) do this by default with trained internal reasoning, and you control the
budget with a setting rather than a prompt.

Practical rules:

- **Use reasoning for multi-step tasks, not lookups.** For classification of short tickets it adds tokens and
  latency for little gain. Measure, as always.
- **Separate reasoning from the answer.** Ask for the reasoning in one section and the final answer in another
  (or in a structured field), and parse only the answer. Don't show raw reasoning to users.
- **With reasoning models, prompt for the goal, not the steps.** Detailed step-by-step instructions written for
  older models can make reasoning models worse. Give the goal, the constraints and the output format.
- **Self-consistency** (sample several reasoning paths and take the majority answer) is lesson 46's `vote`, and
  it is test-time compute (lesson 44): more calls for more accuracy.
- **Reasoning isn't an explanation.** The stated reasoning may not be what produced the answer. Don't use it as
  an audit trail for a decision that must be justified.

## 8. Prompts in production

- **Put the stable part first.** Prompt caching (lesson 26) reuses a prefix that is identical across calls, so
  order prompts as: system prompt, tool definitions, static examples, then the variable parts. A timestamp at
  the top of the system prompt breaks caching for every call.
- **Prompts are tied to a model.** A prompt tuned for one model often loses accuracy on another, and a model
  upgrade is a prompt change in disguise. Pin model versions the way you pin prompt versions, and re-run the
  prompt evals before switching. Keep the eval sets from section 3 for exactly this.
- **Roll out like code.** Run the new version as a shadow or canary on a slice of traffic, compare the metrics,
  then move the `production` pin (lesson 52 covers the experiment design).
- **Watch prompt length.** Every rule added after an incident stays forever unless someone removes it.
  Long prompts cost tokens on every call, and contradictory rules accumulate. Review prompts like code: delete
  rules that no eval needs.
- **Templates are an injection surface.** User text inserted into a prompt can contain instructions. Delimit it
  and never let it into the system prompt (lesson 22; lesson 49 builds detectors).
- **Own the prompt.** Each prompt needs an owner, an eval set and a changelog. "Someone edited it in the UI" is
  how silent regressions happen.

## Common mistakes

- **Changing a prompt without an eval set.** "It looked better on the three examples I tried" is how most prompt
  regressions ship.
- **Reporting accuracy without parse failures.** A format problem looks like a model problem.
- **Editing a published version in place.** Logs and experiments that say "v3" now mean two prompts.
- **Testing on items that look like the examples.** Few-shot prompts score near-perfect on near-duplicates
  (1.000 with the stand-in) and much lower on new wording (0.495).
- **Assuming more examples is better.** Bad or unbalanced examples hurt (0.700 → 0.358 with random examples
  for the stand-in), and every example costs tokens on every call.
- **Reporting the score that was optimised.** In the stand-in experiment, the best of 30 candidates scored
  0.475 on dev and 0.383 on test.
- **Carrying prompts across model upgrades untested.** The upgrade changes every prompt at once.
- **Putting variable content at the start of the prompt.** It defeats prompt caching.
- **Writing rules in capitals instead of explaining why.** The model follows the reason better than the shouting.

## Key takeaways

- A prompt is code: versioned, reviewed, tested, measured, rolled out and rolled back.
- Published versions are immutable, callers pin versions, and every call logs the prompt's hash.
- Measure each change on a fixed eval set, report parse failures separately, and use paired confidence
  intervals.
- Label definitions and an output format fix the most common failures. Structured outputs fix format for good.
- Few-shot examples are powerful in both directions. Which examples matters as much as how many, and the test
  set must contain inputs unlike the examples.
- Optimising a prompt against a metric overfits that metric's dataset. Keep a test set you touch once.
- Reasoning helps multi-step tasks and costs tokens. Reasoning models want goals, not step-by-step recipes.

## Interview questions

1. **How do you know a prompt change is an improvement?** Run old and new versions on the same fixed eval set
   that resembles production traffic, compare with a paired test and a confidence interval, check parse failures
   and per-class or per-slice results separately, and watch cost and latency. Then canary it on live traffic.
   A few hand-tried examples are not evidence.
2. **How would you manage prompts for a team with dozens of LLM features?** A registry with immutable versions,
   pinned versions in production, hashes in every trace, diffs in code review, an owner and an eval set per
   prompt, CI that runs the evals on change, and a rollout process (shadow, canary, promote, rollback).
3. **When do few-shot examples help, and how do you choose them?** When the mapping is easier to show than to
   describe: formats, styles, unusual labels. Retrieve examples similar to the input, or cover every class, and
   watch for label-frequency and order bias. Test on inputs unlike the examples, and remember examples cost
   tokens on every call and dynamic ones defeat prompt caching.
4. **Your classifier's accuracy fell sharply (in the lesson's stand-in, from 70% to 0%) after a prompt change. What happened?** Almost certainly the
   output format: the model now answers in a sentence and the strict parser rejects it. Check the parse-failure
   rate first. Fix with a format instruction, a more robust parser, or better, structured outputs with an enum.
5. **What is the winner's curse in prompt optimisation?** Picking the best of many noisy candidates picks the one
   that got luckiest on the selection set, so its score overstates its true quality (0.475 on dev, 0.383 on test
   with the stand-in). Optimise on train, select on dev, report on an untouched test set, and use larger dev sets for larger
   searches.
6. **Should you use chain-of-thought prompting?** For multi-step reasoning, usually yes, measured against the
   cost. For lookups and simple classification, often no. With reasoning models, set the reasoning budget and
   prompt for the goal. Parse only the final answer, and don't treat the reasoning as a faithful explanation.
7. **You're upgrading to a newer model. What could go wrong with your prompts?** Accuracy, format compliance,
   verbosity, refusal behaviour and tool-calling style can all change. Pin both versions, re-run every prompt's
   evals, compare per slice, fix prompts that regressed, and canary the switch.
8. **Repository or prompt management platform?** The repository gives code review, CI and deploying prompts with
   the code that parses them. A platform lets non-engineers iterate without deploys. Either way: immutable
   versions, pinned production labels promoted only after evals, and version logging.

## Exercises

1. Add a v5 that asks for JSON (`{"intent": ...}`), parse it with `json.loads`, and compare parse failures with v3.
   Then change `InContextModel` to wrap its answer in a Markdown code fence half the time and see what your parser
   does.
2. Write a `PromptTemplate` linter that warns when a variable appears before static text longer than 200
   characters (bad for caching), and when the text contains capitalised words such as NEVER or MUST.
3. Order the 5 balanced examples so the correct class always comes last, then first, and measure accuracy on the
   unseen-wording set. Is the stand-in sensitive to order? Explain why or why not from its code.
4. Repeat the winner's-curse experiment with dev sets of 20, 40 and 120 tickets. Plot the gap between the winner's
   dev score and its test score against dev size.
5. Point `evaluate_prompt` at a real model through `ResilientLLM` (lesson 15) and run v1 to v4. Which of the
   stand-in's effects appear, which are smaller, and which are bigger?

Next: [Lesson 49: Guardrails, PII and responsible AI](49-guardrails.md)
