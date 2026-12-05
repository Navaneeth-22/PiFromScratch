"""Working with reasoning models (lesson 69).

Reasoning models (OpenAI's o-series and GPT-5 reasoning modes, Claude with extended thinking,
Gemini thinking models, DeepSeek-R1, Qwen3, gpt-oss) generate hidden or semi-hidden "thinking"
tokens before the answer. For an engineer that changes four things:

1. **A new knob: reasoning effort / thinking budget.** More thinking buys accuracy on hard
   problems at the cost of latency and output tokens (billed as output). Each provider spells
   the knob differently; `reasoning_params` maps one effort level onto each spelling.
2. **max_tokens now has to cover the thinking.** A request with a small max_tokens can spend the
   whole budget thinking and return an EMPTY answer with finish_reason="length".
   `diagnose_completion` spots that.
3. **Effort is a routing decision.** Most agent steps (reading a file, calling a tool) don't need
   deep thought; a few (planning, debugging a failing test) do. `solve_with_escalation` starts
   cheap and escalates only when a verifier says the answer is wrong, the test-time-compute idea
   from lesson 44 applied per request.
4. **Thinking in multi-turn tool loops.** Providers differ on what you send back. Anthropic
   requires thinking blocks from the current tool-use turn to be returned unmodified (they're
   signed), and drops older ones itself; OpenAI-compatible chat servers expect you NOT to send
   reasoning back (and OpenAI's Responses API carries it for you as encrypted items).
   `history_policy` encodes that rule so the agent loop doesn't have to guess.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

EFFORTS = ("minimal", "low", "medium", "high")
# Thinking-token budgets for providers that take a number instead of a level. Rough, tunable.
BUDGETS = {"minimal": 1024, "low": 2048, "medium": 8192, "high": 24576}


def reasoning_params(style: str, effort: str, max_answer_tokens: int = 4096) -> dict[str, Any]:
    """Request parameters for one effort level.

    style: "openai" (OpenAI and most OpenAI-compatible servers: `reasoning_effort`),
    "anthropic" (Messages API: `thinking.budget_tokens`, which must be < max_tokens),
    "gemini" (`thinking_config.thinking_budget`, sent via the OpenAI-compat `extra_body`)."""
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}, not {effort!r}")
    if style == "openai":
        return {"reasoning_effort": "low" if effort == "minimal" else effort}
    budget = BUDGETS[effort]
    if style == "anthropic":
        # max_tokens covers thinking AND answer, so raise it rather than starving the answer.
        return {"thinking": {"type": "enabled", "budget_tokens": budget}, "max_tokens": budget + max_answer_tokens}
    if style == "gemini":
        return {"extra_body": {"google": {"thinking_config": {"thinking_budget": budget, "include_thoughts": True}}}}
    raise ValueError(f"unknown style {style!r}")


def diagnose_completion(content: str, reasoning: str, finish_reason: str | None) -> str | None:
    """Explain the failure modes that are specific to reasoning models, or None if it looks fine."""
    if finish_reason == "length" and not content.strip():
        return ("The model used its whole max_tokens budget on reasoning and wrote no answer. "
                "Raise max_tokens (it must cover thinking + answer) or lower the reasoning effort.")
    if finish_reason == "length":
        return "The answer was cut off at max_tokens; reasoning tokens count toward that limit."
    if not content.strip() and reasoning.strip():
        return "Reasoning but no answer: check the server's reasoning parser (the answer may be inside the reasoning field)."
    return None


@dataclass
class Usage:
    prompt_tokens: int
    completion_tokens: int  # INCLUDES reasoning tokens on OpenAI-style usage
    reasoning_tokens: int = 0  # usage.completion_tokens_details.reasoning_tokens

    @property
    def visible_tokens(self) -> int:
        return self.completion_tokens - self.reasoning_tokens


def cost_usd(u: Usage, in_per_m: float, out_per_m: float) -> float:
    """Reasoning tokens are billed as OUTPUT even though you never see them. A 200-token answer
    after 6,000 thinking tokens costs like a 6,200-token answer."""
    return (u.prompt_tokens * in_per_m + u.completion_tokens * out_per_m) / 1e6


@dataclass
class Attempt:
    effort: str
    answer: str
    passed: bool
    cost: float


@dataclass
class EscalationResult:
    answer: str | None
    passed: bool
    attempts: list[Attempt] = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return sum(a.cost for a in self.attempts)


def solve_with_escalation(attempt: Callable[[str], tuple[str, float]], verify: Callable[[str], bool],
                          efforts: tuple[str, ...] = ("low", "medium", "high"), budget_usd: float = float("inf")) -> EscalationResult:
    """Try the cheapest effort first; escalate only if the verifier rejects the answer.

    `attempt(effort) -> (answer, cost)`. `verify(answer) -> bool` must be cheap and trustworthy:
    unit tests, a schema check, a math checker. Without a verifier, escalation has nothing to act
    on, and "always use high" or a router (lesson 26) are the options left."""
    out = EscalationResult(None, False)
    for effort in efforts:
        if out.total_cost >= budget_usd:
            break
        answer, cost = attempt(effort)
        ok = verify(answer)
        out.attempts.append(Attempt(effort, answer, ok, cost))
        if ok:
            out.answer, out.passed = answer, True
            return out
    if out.attempts:
        out.answer = out.attempts[-1].answer
    return out


def history_policy(provider: str) -> str:
    """What to do with reasoning when appending an assistant turn to the history.

    - "keep-current-turn": Anthropic. Pass thinking blocks back unchanged within a tool-use turn
      (they carry a signature; editing one is rejected); the API ignores those of earlier turns.
    - "drop": OpenAI-compatible chat servers (vLLM, Ollama, Groq...). Reasoning is not part of the
      chat format; sending it back wastes tokens and can confuse the chat template.
    - "server-side": OpenAI Responses API with stored/encrypted reasoning items: pass the
      previous response id (or the encrypted items) and let the server carry it."""
    return {"anthropic": "keep-current-turn", "openai-responses": "server-side"}.get(provider, "drop")
