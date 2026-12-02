"""LLM-as-judge (lesson 21): grading what code can't check.

"Is this summary faithful?", "is this answer helpful?" have no assert. An LLM
judge with a clear rubric scales human-like grading, IF you handle its known
biases and check it against human labels:

  position bias    prefers whichever answer it reads first (or second)
                   -> pairwise judging runs BOTH orders; disagreement = tie
  verbosity bias   prefers longer answers -> rubric says length isn't merit
  self-preference  prefers outputs from its own model family -> judge with a
                   different model than the one being evaluated, where possible
  leniency         gives everything 4/5 -> anchored rubric levels, reasoning
                   before the score, binary pass/fail where possible

Then *calibrate*: label 50-100 examples yourself, compare with the judge
(agreement, Cohen's kappa). Until kappa is decent (> ~0.6), the judge's
numbers aren't evidence.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from hermes_lite.structured import generate_structured

JUDGE_SYSTEM = (
    "You are a strict, careful evaluator. Judge only against the rubric. Longer is not better. "
    "Do not reward confident tone; check substance. Think before scoring."
)


class RubricVerdict(BaseModel):
    reasoning: str = Field(description="Brief analysis against each rubric point BEFORE deciding")
    score: int = Field(ge=1, le=5, description="1 = fails the rubric, 3 = partially meets it, 5 = fully meets it")
    passed: bool


class PairVerdict(BaseModel):
    reasoning: str
    winner: Literal["A", "B", "tie"]


class Claims(BaseModel):
    claims: list[str] = Field(description="Atomic factual claims made in the answer")


class ClaimCheck(BaseModel):
    claim: str
    supported: bool


class ClaimChecks(BaseModel):
    checks: list[ClaimCheck]


def rubric_judge(client, model: str, task: str, answer: str, rubric: str, reference: str | None = None) -> RubricVerdict:
    ref = f"\n\nReference answer (for comparison, not required word-for-word):\n{reference}" if reference else ""
    prompt = (
        f"TASK:\n{task}\n\nRESPONSE TO EVALUATE:\n<response>\n{answer}\n</response>{ref}\n\n"
        f"RUBRIC:\n{rubric}\n\nScore 1-5 and decide passed (true only if the rubric is fully met)."
    )
    return generate_structured(client, model, [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}], RubricVerdict)


def pairwise_judge(client, model: str, task: str, answer_a: str, answer_b: str, criteria: str = "Which response better accomplishes the task?") -> str:
    """Returns 'A', 'B' or 'tie'. Judged twice with the order swapped to cancel position bias."""

    def ask(first: str, second: str) -> str:
        prompt = f"TASK:\n{task}\n\n{criteria}\n\n<response_A>\n{first}\n</response_A>\n\n<response_B>\n{second}\n</response_B>"
        return generate_structured(client, model, [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}], PairVerdict).winner

    forward = ask(answer_a, answer_b)
    backward = {"A": "B", "B": "A", "tie": "tie"}[ask(answer_b, answer_a)]  # map back to original labels
    return forward if forward == backward else "tie"


def faithfulness(client, model: str, answer: str, passages: list[str]) -> dict:
    """Fraction of the answer's claims supported by the retrieved passages (RAG hallucination check)."""
    claims = generate_structured(
        client, model, [{"role": "user", "content": f"List the atomic factual claims in this answer:\n\n{answer}"}], Claims
    ).claims
    if not claims:
        return {"score": 1.0, "claims": [], "unsupported": []}
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages))
    listing = "\n".join(f"- {c}" for c in claims)
    checks = generate_structured(
        client,
        model,
        [{"role": "user", "content": f"PASSAGES:\n{context}\n\nFor each claim, is it directly supported by the passages? "
          f"Unsupported = not stated or implied, even if true in general.\n\nCLAIMS:\n{listing}"}],
        ClaimChecks,
    ).checks
    unsupported = [c.claim for c in checks if not c.supported]
    return {"score": 1 - len(unsupported) / max(len(checks), 1), "claims": claims, "unsupported": unsupported}


def cohens_kappa(a: list, b: list) -> float:
    """Agreement between two raters beyond chance. 1 = perfect, 0 = chance level, < 0 = worse than chance."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
