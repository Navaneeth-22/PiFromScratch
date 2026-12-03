# Lesson 21: LLM-as-judge

**Code:** [`evals/judge.py`](../hermes_lite/evals/judge.py) · used by the `judge` check in `evals/runner.py` · **Tests:** `tests/test_quality_safety.py`

Some qualities have no `assert`: is this explanation correct and clear? Is this summary faithful?
Is answer A better than answer B? An LLM with a rubric can grade them at scale. It's also a
measuring instrument with known biases, and you have to **calibrate it before trusting it**.

## Three judge patterns

**1. Rubric (pointwise)**: `rubric_judge(task, answer, rubric, reference=None)`

```python
class RubricVerdict(BaseModel):
    reasoning: str   # FIRST: the model reasons before committing to a score (lesson 14)
    score: int       # 1-5, anchored: 1 fails, 3 partial, 5 fully meets
    passed: bool
```

Write rubrics as **specific, checkable criteria** ("says it re-raises on the last attempt"), not
vibes ("is the explanation good?"). Prefer binary pass/fail per criterion: graders agree far
more on binary decisions than on 1-10 scales.

**2. Pairwise**: `pairwise_judge(task, a, b)`. Relative judgments ("which is better?") are more
reliable than absolute scores, and they're what you need when comparing two prompts or models.
We run it **twice with the order swapped**: if the verdicts disagree, it's a tie. The test uses a
judge that always picks the first answer, and the swap turns that bias into "tie" instead of a
fake win.

**3. Faithfulness (claim-level)**: `faithfulness(answer, passages)`. Extract atomic claims, then
check each against the retrieved passages. Score = supported / total. The standard RAG
hallucination metric (RAGAS-style), and far more precise than "is this answer faithful? 1-5".

## Known biases and mitigations

| Bias | Mitigation |
|---|---|
| **Position**: favours first (or second) answer | swap order, require agreement |
| **Verbosity**: favours longer answers | rubric says length isn't merit; compare length-matched |
| **Self-preference**: favours its own model family | judge with a different model than the one under test |
| **Leniency / central tendency**: everything is 4/5 | anchored levels, binary criteria, reasoning before score |
| **Format sensitivity**: rewards confident tone, markdown | rubric targets substance; strip formatting |

## Calibrate against humans: Cohen's κ

Label 50-100 examples yourself, run the judge on the same ones, and compute agreement. Raw
agreement misleads: if 90% of answers pass, a judge that always says "pass" agrees 90% of the time
while knowing nothing. **Cohen's kappa** corrects for chance:

```
κ = (p_observed − p_chance) / (1 − p_chance)
```

The test shows exactly that case: 90% agreement, κ = 0. Rough guide: κ > 0.6 substantial,
> 0.8 strong. Below that, fix the rubric (usually ambiguity) or the judge model before using the
numbers. Re-check after changing judge models or prompts.

## Cost and practice

- Judges cost an LLM call per item (several for faithfulness and pairwise). Use programmatic checks
  first and judges only where needed.
- Use a strong model as judge: the judge must be better at evaluating than the system at doing.
- Save the judge's reasoning in results. When a score looks wrong, the reasoning shows whether the
  rubric or the judge is at fault.
- In production, a cheap judge on a sample of live traffic gives an online quality signal; alert on
  drops.

## Interview questions

1. How do you evaluate open-ended outputs like summaries or explanations?
2. What biases do LLM judges have, and how do you mitigate each?
3. How do you know your LLM judge is trustworthy? (Human labels + κ.)
4. How would you detect hallucinations in a RAG system automatically?
5. Pairwise or pointwise, and when?

## Exercises

1. Label 20 agent answers from an eval run by hand and compute κ against `rubric_judge`.
2. Add a "reference-guided" mode with a gold answer and compare κ with and without the reference.
3. Measure position bias: how often does `pairwise_judge` return a tie on identical answers?
