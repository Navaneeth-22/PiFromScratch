# Lesson 56: Reasoning models in production

**Code:** [`reasoning.py`](../hermes_lite/reasoning.py) · [`llm.py`](../hermes_lite/llm.py) (`Completion.reasoning`) · **Tests:** `tests/test_frontier.py` (reasoning tests) · **Try:** `HERMES_REASONING_EFFORT=low uv run hermes-lite`

Lesson 44 explained *why* spending compute at inference time buys accuracy (best-of-n, verifiers, sequential
thinking). Lesson 48 §7 covered how to *prompt* reasoning models. This lesson is about operating them: the
parameters, the failure modes, the costs and the agent-loop details that differ between providers, which is
where teams actually lose time.

A reasoning model generates a long internal chain of thought ("thinking tokens") before its answer. The
models were trained to do this with reinforcement learning on problems with checkable answers (lesson 59
builds that algorithm). Since late 2024 every frontier lab has shipped one: OpenAI's o-series and the
reasoning modes of GPT-5, Claude with extended thinking, Gemini's thinking models, and open-weight ones such as
DeepSeek-R1, Qwen3 and gpt-oss. For an engineer, four things change.

## What you'll learn

- The reasoning-effort knob, and how each provider spells it.
- Why `max_tokens` has to cover the thinking, and the empty-answer failure.
- How thinking tokens are billed, and what they do to latency.
- Effort as a routing decision, and escalation driven by a verifier.
- What to send back in multi-turn tool loops, which differs by provider.
- How to evaluate a reasoning model: the cost/accuracy frontier.
- Reasoning on self-hosted models: parsers and chat templates.

## 1. The effort knob

Every provider lets you trade thinking for speed and cost, but the knob looks different:

| API | Parameter | Values |
|---|---|---|
| OpenAI (and most OpenAI-compatible servers) | `reasoning_effort` | `minimal` / `low` / `medium` / `high` (model-dependent) |
| Anthropic Messages | `thinking: {"type": "enabled", "budget_tokens": N}` | a token budget; must be below `max_tokens` |
| Gemini | `thinking_config.thinking_budget` | a token budget (0 turns thinking off on some models) |
| open models (Qwen3 and others) | chat-template switches, or `/think` and `/no_think` in the prompt | on / off |

`reasoning_params` maps one effort level onto each:

```python
reasoning_params("openai", "high")      # {"reasoning_effort": "high"}
reasoning_params("anthropic", "medium") # {"thinking": {"type": "enabled", "budget_tokens": 8192}, "max_tokens": 12288}
reasoning_params("gemini", "low")       # {"extra_body": {"google": {"thinking_config": {"thinking_budget": 2048, ...}}}}
```

Hermes Lite sends `reasoning_effort` when `HERMES_REASONING_EFFORT` is set, and nothing otherwise:

```python
if getattr(self.cfg, "reasoning_effort", ""):   # only when asked: many servers reject unknown parameters
    kwargs["extra"] = reasoning_params("openai", self.cfg.reasoning_effort)
```

"Only when asked" is the important part. An OpenAI-compatible server that doesn't support a parameter may
return a 400 for it, and the whole agent stops working because of a setting it didn't need. The test checks
both cases.

A budget is a ceiling, not a target. Models often think less than the budget on easy problems. Hard problems
show the effect: on competition maths, accuracy keeps rising with the thinking budget over a wide range; on
lookups and simple tool calls it barely moves.

## 2. `max_tokens` must cover the thinking

On most APIs thinking tokens count toward the output limit. A request with `max_tokens=500` to a model
that decides to think for 2,000 tokens returns:

```json
{"content": "", "finish_reason": "length"}
```

An empty answer, a successful HTTP status, and a bill for 500 output tokens. Agents built for older models
hit this constantly, because `max_tokens=512` used to be a sensible cap for a short reply. `diagnose_completion`
recognises the pattern:

```python
diagnose_completion(content="", reasoning="Let me think...", finish_reason="length")
# "The model used its whole max_tokens budget on reasoning and wrote no answer.
#  Raise max_tokens (it must cover thinking + answer) or lower the reasoning effort."
```

That's why `reasoning_params("anthropic", ...)` sets `max_tokens` to budget plus answer room: the API
rejects a thinking budget that isn't smaller than `max_tokens`, and an answer squeezed into the remainder gets
cut off. A third failure: reasoning but no content, with `finish_reason="stop"`. On self-hosted servers this
usually means the server's reasoning parser put the answer inside the reasoning field (§7).

## 3. What thinking costs

Thinking tokens are **billed as output tokens** even when you never see them. Output tokens typically cost
4-8 times as much as input tokens. So:

```python
u = Usage(prompt_tokens=1000, completion_tokens=6200, reasoning_tokens=6000)
u.visible_tokens                 # 200
cost_usd(u, in_per_m=1.0, out_per_m=10.0)   # $0.063: the 200-token answer is billed like 6,200 tokens
```

On OpenAI-style usage, `completion_tokens` already *includes* reasoning tokens; the split is in
`usage.completion_tokens_details.reasoning_tokens`. Track it separately in your cost dashboards (lesson 16):
a prompt change that makes the model think twice as long doubles cost with no visible change in the answers.

**Latency** changes shape too. Time to first *visible* token now includes all the thinking, often several
seconds and sometimes minutes. Lesson 43's TTFT SLOs need re-deriving for reasoning models. UX patterns that
help: stream a reasoning *summary* if the provider offers one ("Checking the test output…"), show progress
for tool calls, and set a time budget per request rather than letting a hard question run unbounded.

## 4. Effort is a routing decision

Most steps of an agent task don't need deep thought: reading a file, running a command, calling a tool with
obvious arguments. A few do: planning the approach, diagnosing a failing test, designing a schema. Paying
high effort on every step is like routing every request to the biggest model (lesson 26). Three strategies,
cheapest first:

1. **Fixed effort per step type.** Low for tool-calling steps, high for the first planning step and for
   steps after a failure. Simple, and it captures most of the savings.
2. **A router.** A cheap classifier (or rules on features: length, presence of code, previous failures)
   picks the effort. Lesson 26's `ModelRouter` with effort levels instead of models.
3. **Escalation with a verifier.** Try low; if a cheap, trustworthy check fails, try again higher.

`solve_with_escalation` implements the third:

```python
def solve_with_escalation(attempt, verify, efforts=("low", "medium", "high"), budget_usd=inf):
    for effort in efforts:
        if total_cost >= budget_usd:
            break
        answer, cost = attempt(effort)
        if verify(answer):
            return answer          # stop at the first verified answer
    return last answer, unverified
```

With a verifier, most requests stop at `low`, and only the hard ones pay for `high`. In the test, `low`
answers 41 (wrong, $0.01), `medium` answers 42 (verified, $0.05), and `high` is never called: $0.06 instead of
$0.30. Everything depends on the verifier: unit tests for code, a schema and business rules for
extraction, a checker for maths. Without one, escalation has nothing to act on and you're back to routing.
This is lesson 44's test-time compute applied per request: spend compute where checking shows it's needed.

## 5. Prompting, briefly

Lesson 48 §7 has the rules. The ones that bite in practice:

- **Give the goal and the constraints, not the steps.** Step-by-step scripts written for older models often
  make reasoning models worse; they reason better about *what* than about following *how*.
- **Don't ask for chain-of-thought** ("think step by step"). The model already does it; asking adds visible
  tokens and sometimes conflicts with its trained behaviour.
- **Few-shot examples help less** and can anchor the model to the examples' approach. Try zero-shot first,
  and measure.
- **Use structured outputs for the answer** (lesson 14) and parse only that, never the reasoning.

## 6. Thinking inside an agent loop

An agent turn is many model calls with tool results between them. What happens to the thinking from call 1
when you make call 2? Providers differ, and getting it wrong causes rejected requests or quietly worse
agents. `history_policy` encodes the rule:

| Provider | Policy | Why |
|---|---|---|
| Anthropic | `keep-current-turn` | Thinking blocks from the current tool-use turn must be sent back *unmodified* (they're signed; edited ones are rejected). The API drops thinking from earlier turns itself. |
| OpenAI Responses API | `server-side` | Reasoning is carried for you, by `previous_response_id` or as encrypted reasoning items you pass back without reading them. |
| OpenAI-compatible chat servers (vLLM, Ollama, Groq…) | `drop` | Reasoning isn't part of the chat format; sending it back wastes tokens and can confuse the chat template. |

Hermes Lite talks the chat format, so it stores reasoning in `Completion.reasoning` for display and logging
and leaves it out of `to_message()`: the `drop` policy.

Two more details:

- **Interleaved thinking.** Newer models can think *between* tool calls in the same turn ("the test output
  shows X, so next I should…"), not just once at the start. That's a big part of why reasoning models are
  better agents: they re-plan after each observation. Some APIs need it switched on explicitly.
- **Caching.** On some providers, changing thinking parameters between requests invalidates cached prefixes.
  Choose the effort per task, not per step, unless you've measured that the savings beat the cache misses
  (the same rule as tool selection in lesson 55).

## 7. Self-hosted reasoning models

Open reasoning models emit their thinking as text, usually between `<think>` and `</think>` tags. The
serving stack has to separate it:

- **The server's reasoning parser.** vLLM and SGLang have per-model-family parsers
  (`--reasoning-parser deepseek_r1`, `qwen3`, …) that move the thinking into a separate `reasoning_content`
  field. Wrong or missing parser: the thinking ends up in `content` and the user sees it, or the answer ends up
  in the reasoning field.
- **The client.** `llm.py` reads both spellings of that field, because servers disagree:

  ```python
  reasoning=_extra(msg, "reasoning", "reasoning_content")
  ```

- **The chat template.** Most templates strip earlier turns' thinking from the history automatically. If you
  build prompts by hand, strip it yourself, or the context fills with old thinking.
- **Capacity.** Lesson 41's arithmetic applies with a twist: outputs are 5-50× longer, so decode dominates.
  KV cache per sequence grows with the thinking, fewer sequences fit, and tokens per second per user matter
  more than prefill speed. Speculative decoding (lesson 41 §8) pays off especially well on long outputs.

## 8. Evaluating reasoning models

Accuracy at one setting isn't enough. The decision is a trade-off, so measure the curve:

| Effort | Pass rate | Tokens per task | Cost per task | p95 latency |
|---|---|---|---|---|
| low | measured | measured | measured | measured |
| medium | … | … | … | … |
| high | … | … | … | … |

Then compute **cost per solved task** (cost / pass rate). It often favours a middle setting: `low` fails too
often (and failures cost retries and human time), `high` thinks expensively about problems `medium` already
solves. Run several trials (lesson 20): reasoning models sample long chains, and the variance between runs
is large enough that single-trial comparisons mislead.

**Is the reasoning trustworthy?** Not as an explanation: lesson 48 notes that stated reasoning may not be what
produced the answer. But it's a valuable *monitoring* signal. Labs have reported that reading chains of
thought catches reward hacking and misbehaviour that the final answers hide, and have argued against training
directly on the chain of thought so that it stays readable. For you, that means: log reasoning (with the same
privacy controls as other user data), sample it in reviews of failures, and never show raw reasoning to users
as if it were a justification.

## Common mistakes

- **Old `max_tokens` caps** on reasoning models: empty answers with `finish_reason="length"`.
- **Sending provider-specific parameters to every server**, so a server that doesn't know them returns 400.
- **High effort everywhere.** Most agent steps don't need it; cost and latency multiply.
- **Dropping Anthropic thinking blocks mid tool-loop**, or editing them: rejected requests.
- **Counting only visible tokens** in cost estimates; thinking is billed as output.
- **Comparing efforts with one trial each**; the variance hides the difference.
- **Treating the reasoning as an audit trail.** It's a signal for monitoring, not a faithful explanation.

## Key takeaways

- Reasoning effort is a cost/latency/accuracy knob; every provider spells it differently. Send it only to
  servers that support it.
- `max_tokens` must cover thinking plus answer; watch for empty answers with `finish_reason="length"`.
- Thinking tokens are billed as output and add to time to first visible token.
- Treat effort as routing: low by default, high where it's needed, escalation where a verifier exists.
- In tool loops, follow the provider's rule for thinking: keep (Anthropic, unmodified), server-side (OpenAI
  Responses) or drop (chat-format servers).
- Evaluate on the cost/accuracy curve with several trials; optimise cost per solved task.

## Interview questions

1. **When would you use a reasoning model, and when not?** Use one for multi-step problems with checkable
   structure: planning, debugging, maths, complex extraction with rules, agent steps after a failure. Avoid it
   for lookups, classification of short texts, simple tool calls and latency-critical paths such as voice.
   Decide by measuring pass rate, cost per solved task and latency at each effort on your own eval set.
2. **Your reasoning-model integration sometimes returns empty answers. Why?** `max_tokens` too low: the model
   spent the budget thinking, so `finish_reason` is "length" and the content is empty. Raise `max_tokens` to
   cover thinking plus answer, lower the effort, and alert on empty answers with that finish reason. On a
   self-hosted server, also check the reasoning parser.
3. **How do you control the cost of a reasoning-model agent?** Effort per step type (low for tool calls, high
   for planning and after failures); escalation behind verifiers; a per-task token budget (lesson 42) that
   counts reasoning tokens; caching with stable parameters; and dashboards that track reasoning tokens
   separately.
4. **What do you send back to the model after a tool call when using extended thinking?** It depends on the
   API. Anthropic: the thinking blocks from the current tool-use turn, unmodified, together with the tool_use
   block. OpenAI Responses: the previous response id or the encrypted reasoning items. Chat-format servers:
   don't send reasoning back.
5. **Can you trust a reasoning model's chain of thought?** As an explanation, no: it may not reflect what
   produced the answer. As a monitoring signal, it's useful: it can reveal reward hacking, misunderstanding or
   injected instructions. Log it with privacy controls, review it on failures, and don't present it to users
   as a justification.
6. **How does serving a reasoning model change capacity planning?** Outputs are much longer, so decode
   dominates GPU time; KV cache per sequence grows, so fewer sequences fit; per-user decode speed sets latency.
   Plan on output tokens per request at the chosen effort, consider speculative decoding, and re-derive SLOs
   for time to first visible token.

## Exercises

1. Run five eval tasks with `HERMES_REASONING_EFFORT` set to low, medium and high on a provider that supports
   it (3 trials each). Fill in the table in §8 and compute cost per solved task. Which setting wins?
2. Add a check in `AIAgent._run_turn`: if `diagnose_completion` returns a message, log it and retry once with
   twice the `max_tokens`. Test it with the fake LLM returning `{"content": "", "finish_reason": "length"}`.
3. Implement effort per step type: low by default, high for the first call of a turn and for the call after
   a tool error. Count reasoning tokens per task before and after.
4. Write `to_anthropic_thinking(history)` that keeps thinking blocks only for the current tool-use turn, and
   a test that a modified block is detected (compare a hash of each block).
5. With a local reasoning model in Ollama or vLLM, send a request with and without the reasoning parser.
   Where does the thinking end up in each case, and what does `Completion.reasoning` contain?

Next: [Lesson 57: Computer-use and browser agents](57-computer-use-agents.md)
