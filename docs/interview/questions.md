# AI Engineering Interview Question Bank

~196 questions that come up in AI engineer, applied AI, and LLM platform interviews, with
concise answers and a pointer to the lesson and code in this repo where you built the thing.
**Don't memorise the answers.** Make sure you can explain each one with an example from your
own code. "In my agent, I did X because Y" beats a textbook definition every time.

Legend: → lesson number · ⭐ asked very often

---

## 1. LLM fundamentals

**⭐ 1. What happens when you call a chat-completion API?** The messages are rendered into one
token sequence with a chat template (special tokens per role, tool schemas injected as text), the
model runs prefill over the prompt to build the KV cache, then decodes one token at a time,
sampling each from the logits until a stop token or `max_tokens`. Tool calls are just text in a
format the model was trained to emit, parsed by the provider. → 13

**⭐ 2. What is a token and why should an engineer care?** The unit the model reads and writes,
produced by a tokenizer (usually byte-level BPE). Pricing, context windows and rate limits are in
tokens; ~4 chars/token for English, worse for code, numbers and other languages; it explains
failures like letter counting and arithmetic. → 13, `internals/bpe.py`

**3. How does BPE work?** Start from 256 byte tokens; repeatedly merge the most frequent adjacent
pair into a new token until the vocab size is reached; encode new text by applying merges in
learned order. Byte-level means no unknown tokens. → 13

**⭐ 4. Explain self-attention.** Each position projects to query, key and value; scores = QKᵀ/√d,
causal mask hides future positions, softmax gives weights, output = weighted sum of values.
Multi-head runs this in parallel subspaces. O(n²) in sequence length. → 13, `internals/attention.py`

**⭐ 5. What is the KV cache?** During generation, keys/values of past tokens don't change, so
they're cached and only the new token's Q/K/V are computed each step. Memory = 2 × layers ×
kv_heads × d_head × tokens × bytes, ~1 GiB per 8k-token sequence for Llama-3-8B. Limits server
concurrency; GQA/MQA shrink it. → 13

**⭐ 6. Why is time-to-first-token different from tokens/second?** TTFT is dominated by prefill
(the whole prompt, compute-bound, grows with prompt length); streaming speed is decode
(memory-bandwidth-bound, one token per step). → 13

**⭐ 7. What is prompt caching and how do you design for it?** Providers keep the KV cache of a
request prefix; identical prefixes skip prefill and are billed much cheaper. Keep the system
prompt frozen, tool order stable, history append-only, volatile content at the end. → 5, 13

**⭐ 8. Temperature, top-k, top-p?** Temperature divides logits (lower = sharper); top-k keeps the
k most likely tokens; top-p keeps the smallest set with cumulative probability ≥ p (adapts to
confidence). Temperature 0 = greedy, but APIs aren't fully deterministic even then. → 13

**9. Why isn't temperature 0 deterministic?** Batched GPU inference changes floating-point
reduction order, so near-tied logits can flip; also model updates behind an alias. Pin versions
and cache outputs if you need reproducibility. → 13

**10. What does "lost in the middle" mean?** Models use information at the start and end of long
contexts better than the middle. Put instructions first, the question last, retrieve fewer and
better passages. → 13, 18

**11. Quantization vs distillation?** Quantization stores the same model's weights in fewer bits
(int8/int4): less memory, slight quality loss, no training. Distillation trains a smaller model on
a bigger model's outputs: needs data and training, can match the teacher on narrow tasks. → 13, 25

**12. What is speculative decoding?** A small draft model proposes k tokens; the big model verifies
them in one forward pass and accepts the matching prefix. Faster decode, same output distribution.
→ 13

**13. What's Mixture of Experts?** Each token is routed to a few of many expert MLPs, so total
parameters are huge but active parameters per token are small: more capacity per FLOP. Serving
needs all experts in memory. → 13

**14. Why do context windows have limits at all?** Attention compute is O(n²), KV cache memory is
O(n), and models are only trained (and positional encodings tuned) up to certain lengths;
effective recall degrades before the advertised maximum. → 13

## 2. Prompting and structured output

**⭐ 15. How do you guarantee valid JSON from an LLM?** Three levels: describe the schema in the
prompt; JSON mode (syntax guaranteed); strict JSON-schema / constrained decoding (shape
guaranteed). In all cases validate in code (pydantic) and repair: feed the validation errors back,
bounded retries. → 14, `structured.py`

**16. How does constrained decoding work?** At each step the decoder masks tokens that would make
the output violate the grammar/schema, so only valid continuations can be sampled. It guarantees
shape, not correctness. → 13, 14

**17. Why put a reasoning field before the answer in a schema?** Generation is left to right; a
`reasoning` field first lets the model think before committing. Put it last and you get post-hoc
justification. → 14, 21

**18. Tool calling vs structured output?** Tool calling when the model should decide *whether*
and *which* action to take; structured output when you always want data in a fixed shape. Same
underlying mechanism. → 3, 14

**19. What makes a good system prompt?** Clear role and goal, constraints, the output format, how
to use tools, what to do when unsure. Stable (cacheable). Short beats long: every token costs and
dilutes attention. Verify changes with evals, not vibes. → 5

**20. Few-shot vs zero-shot?** Few-shot examples fix format and edge-case behaviour cheaply; they
cost tokens on every request and can over-anchor outputs. Prefer them for format, prefer
instructions for reasoning. → 14

**21. How do you handle a model that keeps ignoring an instruction?** Check it's not contradicted
elsewhere; move it to a prominent position; give a concrete example; enforce it in code if
possible (validation, permissions); try a stronger model; measure with an eval. → 14, 20, 22

## 3. Agents and tools

**⭐ 22. What is an agent?** A model in a loop with tools: call the model with tool schemas; if it
requests tools, execute them, append results, repeat; stop when it answers without tools. Plus a
cap on iterations. → 3, `agent.py`

**⭐ 23. Walk me through your agent loop.** `run_conversation`: append user message → (compress
if near the limit) → call model through the resilient client → append the assistant message →
for each tool call: permission check, dispatch, redact, spotlight, append the result linked by
`tool_call_id` → loop; on the iteration cap make one tool-less call for a status summary; after
the turn, maybe trigger the background learning review. → 5

**⭐ 24. How do you handle tool errors?** Tools never raise into the loop; dispatch converts unknown
tools, bad JSON, missing/unknown arguments and exceptions into error messages the model reads and
adapts to. → 4, `tools/registry.py`

**25. How do you design good tools?** Few, orthogonal, clearly described tools; names and
descriptions written for the model; schemas with enums and required fields; outputs truncated and
informative (paging hints); errors that say how to fix the call; idempotent where possible. → 4

**26. Why does `patch` require the old string to be unique?** It makes edits deterministic: an
ambiguous match fails with a clear error, and the model retries with more context instead of
editing the wrong place. → 4

**⭐ 27. How do agents remember across sessions?** Curated persistent memory injected into the
system prompt (bounded files, frozen snapshot per session), plus searchable history (FTS5
`session_search`), plus procedural memory (skills). → 6, 7, 8

**28. Why freeze the system prompt per session?** So every request shares the same prefix and hits
the prompt cache; memory written mid-session goes to disk and appears next session. → 5, 6

**29. What are skills / progressive disclosure?** Procedures in SKILL.md files; the prompt lists
only name + one line per skill; full text loads on demand via a tool. Context cost scales with
use, not with how many skills are installed. → 7

**⭐ 30. How do you manage long conversations?** Compress the middle with an LLM summary when past
~80% of the limit, keep recent turns verbatim, never split tool calls from their results, keep the
full record in the database. Also: smaller tool outputs, subagents. → 10

**31. When do you use subagents?** For self-contained work whose intermediate steps would pollute
the main context (research, codebase exploration), and for parallelism. Costs: no shared context
(briefs must be complete), more tokens overall, harder debugging. Prevent recursion. → 11

**32. How does an agent learn from experience?** A post-turn background review (a fork sharing
the parent's prompt prefix for cache efficiency, allowed only memory and skill tools) saves
preferences, facts and reusable procedures; skills get patched when wrong. → 9

**33. ReAct vs plan-and-execute?** ReAct interleaves reasoning and actions step by step (what most
tool loops do); plan-and-execute writes a plan first then executes steps (better for long tasks,
worse when the plan goes stale). Modern reasoning models blend both. → 3, 5

**34. How do you stop an agent looping forever?** Iteration cap with a final summary call, per-turn
token/cost budget, detecting repeated identical tool calls, timeouts on tools. → 5, 26

**35. How do you handle the user interrupting mid-turn?** Stop, then repair the history: every
dangling tool call gets an "interrupted" result so the next request is valid. → 5

**36. What is MCP and why does it matter?** An open JSON-RPC protocol for discovering and calling
tools/resources across apps; write a server once and any client can use it. Function calling is
how a model requests a tool; MCP is how tools are served. → 23

**37. What breaks with hundreds of tools?** Schemas cost tokens every request and selection
accuracy drops. Mitigate with toolsets per task, tool search/lazy loading, routing, or fewer,
more general tools (a terminal covers many). → 4, 23

## 4. Retrieval-augmented generation

**⭐ 38. Design a RAG system.** Ingest: parse → chunk (structure-aware, with heading context) →
embed + BM25 index, incremental by content hash, ACL metadata. Query: rewrite with conversation →
hybrid retrieve top-30 → rerank to top-5 → prompt with citations and "say if not found" → answer.
Evaluate retrieval and generation separately. → 17-19

**⭐ 39. RAG vs fine-tuning vs long context?** RAG for knowledge that changes, citations, and
per-user access control; fine-tuning for behaviour, format, and cost/latency of narrow tasks;
long context for small one-off documents. → 17, 25

**⭐ 40. How do you choose chunk size?** Trade-off: small = precise matching, less context; large
= more context, diluted embedding, more tokens. Start at 200-800 tokens, structure-aware, with
overlap; then tune on a retrieval benchmark. → 17, 19

**41. What are contextual chunk headers?** Prefixing each chunk with its document title and heading
path before indexing, so isolated chunks keep their meaning. → 17

**⭐ 42. Why hybrid search?** BM25 nails exact terms (IDs, names, error codes); embeddings catch
paraphrases. They fail differently, so fusing them improves recall. → 18

**⭐ 43. What is Reciprocal Rank Fusion?** score(d) = Σ 1/(k + rank_i(d)), k≈60. Fuses rankings
without calibrating incomparable scores. → 18, `rag/knowledge.py`

**44. Explain BM25.** TF-IDF with term-frequency saturation (k1) and document-length normalisation
(b); IDF favours rare terms. → 18, `internals/bm25.py`

**⭐ 45. How does HNSW work?** A multi-layer proximity graph: sparse upper layers for long jumps,
dense layer 0; greedy descent then beam search with width ef. Knobs: M (links), ef_construction,
ef_search (recall vs latency). → 18, `rag/hnsw.py`

**46. Do you need a vector database?** Not until millions of vectors or heavy filtering needs;
brute-force numpy is ~ms at 100k. pgvector if you already run Postgres; a dedicated store for
scale, filtering performance and managed ops. → 17

**47. What is reranking and why does it help?** A cross-encoder reads query and document together
(more accurate than independent embeddings), applied only to the top candidates for cost. Usually
the biggest precision win after hybrid. → 18

**48. Query rewriting, multi-query, HyDE?** Rewrite follow-ups into standalone queries;
multi-query retrieves for several phrasings and fuses; HyDE embeds a hypothetical answer instead
of the question. Each adds an LLM call; keep only what your eval shows helps. → 18

**49. Why can't you mix embedding models in one index?** Different models produce vectors in
unrelated spaces; similarities become meaningless (silently). Store the model name with the index
and refuse mismatches. → 17

**50. How do you handle permissions in RAG?** Store ACL metadata per chunk and filter at retrieval
time (pre-filter, or filtered ANN traversal), never in the prompt. Retrieval must not return what
the user can't see. → 17, 18

**⭐ 51. How do you evaluate RAG?** Separate retrieval (hit rate/recall@k, MRR, nDCG on labelled
queries) from generation (faithfulness to passages, answer relevance, citation accuracy, via
claim-level LLM judging). → 19, 21

**52. What's the most useful single retrieval metric?** Hit rate (or recall) at the k you actually
put in the prompt: is the answer even available to the model? → 19

**53. Retrieval is fine but answers are wrong. What do you check?** Prompt instructions, too many
or noisy passages, the answer buried in the middle, conflicting passages, model capability. Look
at faithfulness scores and read the failures. → 19

**54. What's agentic RAG?** Retrieval as a tool the agent calls when it chooses, reformulating
and searching repeatedly, instead of always stuffing retrieved text into the prompt. → 17

## 5. Evaluation

**⭐ 55. How do you evaluate an agent?** Task suite with starting state, isolated trials, checks
by execution (run tests) > state > answer text > trajectory > LLM judge; multiple trials per task;
report pass rate with CI, pass@k and pass^k, cost, latency, tool calls. → 20

**⭐ 56. pass@k vs pass^k?** pass@k = P(at least one of k attempts succeeds): capability. pass^k =
P(all k succeed): reliability, what users of an autonomous agent feel. 70% per attempt → pass^3 ≈
34%. → 20, `evals/stats.py`

**⭐ 57. Prompt B scores 64%, A scored 60%. Ship?** Not without a significance check: on 50 tasks
that's noise. Use a paired bootstrap over per-task results with several trials per task; check for
regressions on specific tasks, cost and latency. → 20

**58. Why paired comparison?** Per-task difficulty cancels out, so it detects much smaller real
differences than comparing two independent confidence intervals. → 20

**59. How do you build an eval set with no data?** Write tasks from expected use cases and edge
cases; generate variations with an LLM and review them; seed with known failures; then replace
with real production failures over time. Keep held-out data you don't tune against. → 20

**⭐ 60. How do you know an LLM judge is reliable?** Calibrate against human labels on 50-100
examples with Cohen's kappa (not raw agreement); fix the rubric until κ is acceptable; recheck when
the judge changes. → 21

**61. LLM judge biases?** Position (mitigate by swapping order), verbosity, self-preference (use a
different model family), leniency (anchored or binary rubrics), format (judge substance). → 21

**62. How do you validate the graders themselves?** Run reference solutions through the checks
(they must pass) and known-bad outputs (they must fail); read failing transcripts. → 20

**63. Offline vs online evaluation?** Offline: fixed suites in CI before shipping. Online:
judges on sampled production traffic, user feedback, A/B tests, guardrail metrics. Both are needed;
offline sets go stale. → 20, 21

**64. How do you detect hallucinations automatically?** Extract claims and verify each against
sources (faithfulness); citation verification; for closed-book, self-consistency across samples or
log-probability confidence. → 19, 21

## 6. Production engineering

**⭐ 65. How do you handle rate limits and outages?** Retry transient errors (408/409/429/5xx,
connection) with exponential backoff and full jitter, honour Retry-After; circuit breaker to fail
fast; client-side token bucket; fallback to another provider. Never retry 4xx validation errors.
→ 15, `resilience.py`

**66. Why jitter?** Without it, clients that failed together retry together and re-overload the
service (thundering herd). Full jitter: sleep uniform(0, min(cap, base·2^attempt)). → 15

**67. Explain a circuit breaker.** Closed → after N consecutive failures, open (fail fast) → after a
timeout, half-open lets a trial through → success closes, failure reopens. Count only failures
that reflect service health. → 15

**68. How do you retry a streaming response?** Only if no tokens were shown yet; otherwise surface
the error, or retry asking the model to continue from the partial output. → 15

**69. Don't stack retries: why?** SDK retries × your retries × upstream retries multiply attempts
and amplify outages. One layer owns retries (we pass `max_retries=0` to the SDK). → 15

**⭐ 70. What do you trace in an LLM app?** A span per turn, model call (model, tokens, TTFT,
attempts, fallback, cost, finish reason) and tool call (name, sizes, errors), with retries as
events. OpenTelemetry GenAI conventions so any backend works. → 16, `tracing.py`

**71. Context propagation across threads?** contextvars don't flow into new threads; copy the
context per task (`contextvars.copy_context().run`). Async tasks copy automatically; across
services use W3C `traceparent`. → 16

**⭐ 72. How do you serve an agent to many users?** Async API with SSE streaming; turns in worker
threads or a job queue; per-session locks; global concurrency cap with 429 + Retry-After; sessions
in a shared DB so replicas are stateless; auth; per-tenant isolation and budgets. → 24, `server.py`

**73. SSE vs WebSockets?** SSE: one-way streaming over plain HTTP, proxy-friendly, simple (what LLM
APIs use). WebSockets: bidirectional, needed for interruptible voice or real-time collaboration. → 24

**74. Calling blocking code from async frameworks?** Run it in a thread pool (or process pool for
CPU work) and bridge results back thread-safely (`loop.call_soon_threadsafe`, `asyncio.to_thread`).
→ 24

**75. What happens if the client disconnects mid-turn?** The turn should finish (or be cancelled
cleanly) so the history stays consistent; with a job queue, the client can reconnect and resume the
event stream. → 24

## 7. Security and safety

**⭐ 76. What is prompt injection? Direct vs indirect?** Instructions smuggled into model input.
Direct: from the user. Indirect: in content the agent reads (files, web pages, emails, tool output).
Indirect is the dangerous one for agents. → 22

**⭐ 77. How do you defend an agent against prompt injection?** Defense in depth: spotlight
untrusted content with random delimiters; permission policy enforced in code (ask/deny for risky
actions); least privilege per agent; secret redaction before the model sees output; sandboxing with
egress limits; human approval for consequential actions. No single fix exists. → 22, `security.py`

**78. What's the "lethal trifecta"?** Private data access + untrusted content + external
communication. With all three, an injected agent can exfiltrate data; remove a leg or gate it. → 22

**79. Why can't a better system prompt solve injection?** The model processes instructions and data
in the same token stream and can be persuaded; probabilistic defenses reduce but don't eliminate
risk. Enforce critical boundaries outside the model. → 22

**80. How do you keep secrets away from LLM providers?** Redact tool outputs and tool-call arguments
before they enter the context (patterns + known env values), don't put credentials in prompts,
give tools credentials the model never sees. → 22, 25

**81. Memory poisoning?** Injected text saved into persistent memory becomes a permanent injection.
Scan memory writes, gate them (approval), and make memory inspectable. → 6, 22

**82. Risks of rendering model output?** Markdown image URLs can exfiltrate data, HTML can inject
script. Sanitise, allowlist domains, escape. → 22

**83. What does sandboxing give you?** A hard boundary that holds even if the model is fully
hijacked: no credentials, limited filesystem, restricted network egress. → 22

## 8. Models, training and fine-tuning

**⭐ 84. When would you fine-tune?** For reliable behaviour/format that prompting can't achieve,
or to make a small model match a big one on a narrow task (cost/latency). Not to add changing
knowledge. Only with an eval to prove it helped. → 25

**⭐ 85. Explain LoRA.** Freeze W, learn a low-rank update W + (α/r)BA with B initialised to zero;
~0.1-1% of parameters; merge after training for zero overhead or swap adapters per task. QLoRA =
4-bit frozen base. → 25, `internals/lora.py`

**86. SFT vs DPO vs RL?** SFT imitates target outputs; DPO learns preferences from chosen/rejected
pairs without a reward model; RL (PPO/GRPO) optimises a reward, often verifiable (tests pass). → 25

**87. How would you build training data from agent logs?** Filter to successful trajectories (eval
checks / user acceptance), strip private context, redact secrets, dedupe, balance tasks, hold out an
eval set, and watch for imitating failures and distribution shift. → 25, `trajectories.py`

**88. How do you pick a model for a feature?** Define the eval first; try the strongest model to
find the quality ceiling; step down in size/price until quality drops below the bar; consider
latency, context length, tool-calling quality, data policy and cost. → 20, 26

**89. Open vs closed models?** Open: control, privacy, fine-tuning, cost at high steady volume,
but ops burden. Closed: best quality, no ops, fast iteration, but data policy and vendor dependence.
Many systems use both via routing. → 26

## 9. Cost and latency

**⭐ 90. Estimate the cost of a feature.** requests × (input tokens × input price + output tokens
× output price), adjusted for cache hit rate; for agents, remember input grows quadratically with
steps. → 13, `internals/costs.py`

**⭐ 91. Your LLM bill doubled. What do you do?** Break down spend by feature/model/user from traces;
find the drivers (prompt bloat, huge tool outputs, retries, a model change, abuse); then apply
caching, smaller context, routing, output limits, batch APIs. → 16, 26

**92. Semantic caching risks?** Returning one question's answer for a different but similar
question; cross-tenant leakage; stale answers. Scope by tenant/model/prompt version, tune the
threshold on labelled pairs, use only for stateless FAQ-like queries. → 26

**93. Router vs cascade?** A router predicts difficulty up front (one call); a cascade tries cheap
first and verifies, escalating on failure (two calls for hard requests). Cascades need a good
acceptance check. → 26

**94. How do you reduce perceived latency?** Stream, show tool progress, reduce TTFT (shorter
prompts, prompt caching, smaller models), parallelise independent tool calls, precompute. → 13, 24

## 10. Product, judgment and behavioural

**95. How do you decide whether a feature should use an LLM at all?** If deterministic code or a
small classifier solves it reliably, use that. LLMs for fuzzy language tasks where errors are
tolerable or checkable, with a fallback path.

**96. How do you handle an LLM feature that's 90% accurate?** Decide what the 10% costs; design the
UX for errors (show sources, let users edit, ask for confirmation on consequential actions);
measure which inputs fail and improve; route hard cases to humans.

**97. Tell me about a hard bug in an AI system you built.** Have one ready from this project:
e.g. secrets leaking through tool-call *arguments* into training exports (caught by a test), or
history corruption from dangling tool calls after an interrupt, and how you found and fixed it.

**98. How do you stay current?** Read model cards and provider changelogs, reproduce papers'
claims on your own evals, follow open-source agent repos, and keep a personal benchmark you rerun
on new models.

**99. What would you build next on your project?** Have a prioritised list with reasons: e.g. a
real-embedding benchmark run, a scheduled-task runner, a Telegram gateway, an OpenTelemetry
exporter, multi-tenant serving.

**100. What's the hardest unsolved problem in agents today?** Pick one you can discuss with depth:
reliability over long horizons (pass^k), prompt-injection-safe autonomy, evaluation of open-ended
work, or cost of long contexts.

## 11. Open source and working in large codebases

**101. How do you get productive in a large unfamiliar codebase?** Docs first (README,
CONTRIBUTING, AGENTS.md), get the tests green on clean main, map the structure (core modules by
import count, entry points), then trace one path end to end with notes, `rg`, the debugger and
`git log -S`. Don't try to understand everything. → 29, `devtools/repo_map.py`

**102. Walk me through how you'd fix a bug in a project you don't know.** Reproduce on main,
minimise, write a failing test, find the exact line (bisect if it's a regression), fix the whole
class, prove the test is red without the fix, explain cause and fix in the PR. → 31, 35

**103. How do you find which commit introduced a regression?** `git bisect run <test command>`
between a known-good tag and main: a binary search, ~10 steps for 1,000 commits. → 30

**104. Rebase or merge to update your PR branch?** Rebase onto upstream main for a linear,
reviewable history (merging main in can silently revert or obscure changes); force-push with
`--force-with-lease`, and only on your own branches. → 30

**105. What makes a PR easy to merge?** Small and focused, linked issue, tests (red on base for
fixes), passes CI, matches project style, docs and changelog updated, a description a reviewer can
understand without reading the diff, responsive author. → 33

**106. What's a change-detector test and why do maintainers reject them?** A test that snapshots
data expected to change (exact counts, lists). It adds no coverage and breaks on every routine
update; assert relationships and behaviour instead. → 31

**107. How do you handle a reviewer who wants a different approach?** Explain your reasoning once
with evidence; if they still prefer theirs, do it their way. They maintain it for years. → 33

**108. What found a real bug in your project that tests missed?** Example from this repo: adding
mypy flagged `bytes + str` in the terminal timeout path, a real crash the existing test passed for
the wrong reason. → 31, 32

**109. MIT vs Apache-2.0 vs GPL, CLA vs DCO?** Permissive vs permissive plus patent grant vs
copyleft; a CLA is a signed agreement, a DCO is a per-commit `Signed-off-by`. → 28

**110. How should AI coding assistants be used in open-source contributions?** Follow the project's
policy, disclose when asked, verify and minimise everything, never submit code you can't explain. → 28

## 12. Scaling AI systems

**111. Your service gets 40 req/s and each request takes 6 s. How many are in flight?** Little's
law: L = λW = 240. That sizes concurrency limits, connection pools and memory. Add headroom for
queueing (Erlang C) and bursts: you'd want noticeably more than 240 slots, not exactly 240. → 36

**112. Why does latency explode near 100% utilisation?** Queueing: with one server the mean wait is
ρ/(1-ρ) × service time: 9x at 90%, 99x at 99%. Big pooled systems can run hotter than small ones,
but none should run at 100%. → 36, `scaling/capacity.py`

**113. How do you run 10,000 LLM calls quickly without getting rate-limited?** asyncio with a
semaphore (concurrency cap), a shared token bucket (RPM/TPM), per-call timeouts, retries of
retryable errors with full jitter and Retry-After, backoff outside the semaphore, results streamed
to disk so the job can resume. Or a batch API if it can wait hours. → 37

**114. Design per-customer token limits for an LLM API on many servers.** Token buckets per tenant
for RPM and TPM; reserve input + max_tokens before the call, settle with real usage after; the
counters live in a shared store with atomic updates (Redis + Lua); return 429 with Retry-After;
reject requests larger than the whole limit outright. → 38

**115. One customer's batch job makes everyone else slow. Fix it.** Per-tenant limits stop overuse;
fair queuing (Deficit Round Robin, weighted, cost = tokens) stops head-of-line blocking among
tenants who are within their limits. Separate interactive and batch lanes by weight, not strict
priority. → 38

**116. How do you run a 15-minute agent task reliably?** Enqueue it in a durable queue and return a
job id; workers claim with leases and heartbeats; handlers are idempotent (at-least-once delivery);
fencing tokens stop zombie workers; retries with backoff, then a dead-letter queue; checkpoint each
agent step so a retry resumes instead of restarting. → 39

**117. 1B vectors of 768 dims: how do you search them?** Raw float32 is ~3 TB. Use IVF-PQ (or
DiskANN): PQ codes of ~64 bytes per vector (64 GB), probe a few dozen lists, oversample and rescore
with full vectors from SSD. Shard across machines with scatter-gather, replicate for QPS, keep
metadata filters inside the search. → 40

**118. Why is LLM decode memory-bandwidth bound, and what follows?** Every token reads all the
weights; one sequence uses a tiny fraction of the GPU's compute. Batching shares that read across
sequences, so throughput rises almost linearly with batch size until KV memory or compute runs
out. Hence continuous batching, PagedAttention, quantization and GQA all aim at fitting more
sequences. → 41

**119. What's coordinated omission?** A closed-loop load generator waits for slow responses before
sending more, so it sends fewer requests exactly when the system stalls and under-reports latency.
Use open-loop (scheduled arrivals) load for latency SLOs and report p95/p99, not means. → 43

**120. Should you sample 10 answers and take a majority vote?** Only if the right answer is the
model's most likely single answer; otherwise voting converges on the common mistake. With a
verifier (tests), best-of-n accuracy approaches coverage 1-(1-p)^n, capped by verifier quality.
Measure on your eval, including cost. → 44


## 13. AI engineering on the job

**121. ⭐ Workflow or agent: how do you choose?** If the steps are known in advance, write them in code
(a chain, a router, parallel sections) and let the model fill each step: cheaper, faster, testable. Use an
agent loop when the path depends on what it finds. Many products combine them: a workflow with one agentic
step. Add gates between steps so failures are caught where they happen (in lesson 46's simulation, gates plus
retries took a 5-step chain from 59% to 90% correct). → 46, `workflows.py`

**122. How do you add human approval to an LLM workflow?** Persist the pending step durably (the
approver may answer hours later, after a deploy), make steps idempotent so a resume doesn't repeat side
effects, record who approved what in an audit trail, and escalate or expire stalled requests. → 46

**123. ⭐ When is a multi-agent system worth it?** When subtasks need separate contexts or tools, or can
run in parallel. Otherwise it's a single agent with more cost: at least 2.5x the calls in lesson 47, facts
lost at each summary, and errors compounding along a pipeline. Implement handoffs as validated tool calls,
cap turns and handoffs, detect ping-pong, and always compare against a single-agent baseline. → 47,
`multiagent.py`

**124. How do you manage prompts in production?** Like code: versioned, immutable once published,
reviewed, with callers pinning a version and every call logging the prompt's hash. Each change is
measured on a fixed eval set with parse failures reported separately and a paired confidence interval,
and rolled out like any other release. → 48, `prompts.py`

**125. Your prompt tuned on a dev set scores worse on new data. Why?** The winner's curse: picking the
best of many variants on one dataset overfits it (0.475 on dev, 0.383 on test with lesson 48's stand-in model). Keep a test
set you touch once, and make sure test inputs aren't phrased like your few-shot examples. → 48

**126. ⭐ How would you stop an LLM app leaking personal data?** Detect PII with patterns plus validation
(Luhn, mod-97, context) to keep precision high, pseudonymise it before the model call and in logs,
restore it in the reply, minimise retention, and measure the detector's precision and recall on labelled
data, including look-alikes. Pseudonymised data is still personal data under GDPR. → 49, `guardrails.py`

**127. Does a prompt-injection classifier solve injection?** No. It stops naive attacks (10/10 direct)
and misses obfuscated ones (2/10 in lesson 49). The real defences are least privilege for tools,
separating data from instructions, approval for risky actions, and checking outputs. → 49, 22

**128. How do you measure fairness in a model you don't give protected attributes to?** On outcomes by
group: selection rates and the disparate impact ratio (the four-fifths rule), plus counterfactual tests
that swap names or attributes. Models learn bias through proxies. → 49

**129. ⭐ How do you make a text-to-SQL agent safe on production data?** A read-only connection or
role, an authorizer or grants that allow only SELECT on allowed tables, one statement per call, timeouts,
row limits and row-level security. Test each layer alone. The prompt is not a security boundary. → 50,
`sql_agent.py`

**130. How do you evaluate text-to-SQL?** Execution accuracy on a frozen database (do the results
match?), not string match, tagged by pattern (joins, aggregation, dates). Add sanity checks for silent
errors such as join fan-out, which counts each order once per item. Retrying on database errors fixes
queries that fail, not queries that run and are wrong. → 50

**131. How would you build invoice extraction?** Choose a pipeline per page type (text layer, OCR,
layout parser or vision model), resize images to the detail needed, convert tables to Markdown or CSV,
extract to a schema, score per field with explicit normalisation, validate with document logic (line items
sum to the total), and send low-confidence fields to review. → 51, `multimodal.py`

**132. What makes voice agents feel slow?** Turn detection (waiting for silence) and any stage that
doesn't stream. Stream speech-to-text, the model and text-to-speech, and use transcript-aware endpointing
instead of a fixed silence threshold. → 51

**133. ⭐ How do you run an A/B test of a prompt or model change?** Pick the metric and minimum effect,
size the test in advance (small effects need tens of thousands of users per arm), randomise by user, and
don't stop early when it first looks significant: peeking raised false positives from 5% to 25% in lesson
52. Read the confidence interval, not just the p-value. → 52, `experiments.py`

**134. Why can't you trust thumbs-up rates?** Few users vote, and unhappy users vote more: the
dashboard showed 43.1% for a product that was good 80% of the time. Reweight by voting propensity, use
implicit signals (copying, retrying, abandoning), and measure quality on random samples with judges or
people. → 52

**135. A classifier scores 100% offline and much worse in production. What do you check?** Leakage
first: near-duplicates across the split (on lesson 53's synthetic tickets a random split scored 1.000,
unseen templates 0.438). Split by the unit you'll generalise across, deduplicate, then check distribution shift and
calibration on production-like data. → 53, `internals/ml_basics.py`

**136. When would you train a small classifier instead of calling an LLM?** For a high-volume, fixed
task with labelled data (often LLM-generated labels): TF-IDF plus logistic regression is tiny, fast and
cheap, and easy to calibrate and monitor. Use LLMs where flexibility matters. → 53

**137. How do you evaluate a new framework for your team?** Find its loop, tools, state, retries and
traces; read its prompts; check how it fails and how hard it is to leave. Adopt it behind your own thin
interface. → 54


## 14. Frontier engineering: context, reasoning, computer use, sandboxing, RL, red-teaming, provider APIs

**138. ⭐ What's the difference between prompt engineering and context engineering?** Prompt engineering is
wording the instructions. Context engineering decides everything the model sees on each call (tool
schemas, memory, retrieved data, history, tool output), how much of each fits, and in what order. In an
agent, the loop generates most of the context, so the work is in the harness. The four operations are
write (memory, notes, offloading), select (RAG, tool selection), compress (summaries, clearing old tool
results) and isolate (subagents). → 68, `context_engineering.py`

**139. ⭐ Agent cost per task doubled after a release with no model change. Where do you look?** The cached
token fraction first. Diff consecutive requests to find where the prefix now diverges: a timestamp or
user id in the system prompt, reordered tool schemas, memory rebuilt mid-session. Putting the current
time at the top of the system prompt took the prefix-cache hit rate from 93% to 0% in lesson 41's
simulation. Then check input tokens per step, for example a tool that started returning bigger output.
→ 68, 41, `cache_divergence`

**140. A user connects 300 MCP tools. What breaks?** Tens of thousands of schema tokens on every request,
worse tool choice, and a prompt cache that misses whenever the list changes. Load tools per task: retrieve
a stable subset by relevance (BM25 over names and descriptions), always include a core set, or give the
model a tool-search tool and load schemas lazily. Measure selection accuracy on labelled (query, tool)
pairs. → 68, `select_tools`

**141. How do you handle a tool that returns 50,000 lines?** Keep it out of the context. Store it, return
a handle with its size and a head-and-tail preview, and give the agent tools to read slices or grep it.
Check with evals that the agent still finds what it needs. → 68, `Offloader`

**142. How do you assemble a context from sections with a token budget?** Give each section a priority and
a minimum. First reserve every section's minimum, then expand sections in priority order, so a big
shrinkable section such as history can't starve a small essential one such as memory. Emit stable sections
first so the cacheable prefix is as long as possible. → 68, `assemble`

**143. ⭐ When would you use a reasoning model, and when not?** For multi-step problems with checkable
structure: planning, debugging, maths, rule-heavy extraction, agent steps after a failure. Not for lookups,
short classification, simple tool calls or latency-critical paths like voice. Treat effort as routing: low
by default, high where needed, escalation where a verifier can tell you the cheap answer was wrong. Decide
with pass rate, cost per *solved* task and latency at each effort level. → 69, `reasoning.py`

**144. ⭐ A reasoning-model integration sometimes returns empty answers. Why?** `max_tokens` covers thinking
*plus* the answer. The model spent it all thinking, so `finish_reason` is `length` and the content is
empty. Raise `max_tokens`, lower the effort, and alert on empty answers with that finish reason. Thinking
tokens are billed as output and delay the first visible token. → 69, `diagnose_completion`

**145. What do you send back after a tool call when using extended thinking?** It depends on the API.
Anthropic: the current turn's thinking blocks, unmodified, with the tool_use block. OpenAI Responses: the
previous response id or the encrypted reasoning items. Chat-format servers: don't send reasoning back. → 69,
`history_policy`

**146. Can you trust a model's chain of thought?** Not as an explanation: it may not reflect what actually
produced the answer. It's useful as a monitoring signal for reward hacking, misunderstanding or injected
instructions. Log it with privacy controls, read it on failures, and don't show it to users as a
justification. → 69, 72

**147. How does serving a reasoning model change capacity planning?** Outputs are many times longer, so
decode dominates GPU time and the KV cache per sequence grows, which means fewer concurrent sequences.
Plan on output tokens per request at your chosen effort, consider speculative decoding, and set SLOs on
time to first *visible* token. → 69, 41

**148. ⭐ Design an agent that files expense reports in a legacy web portal.** First ask whether there's an
API or an export. If not: a browser agent with a disposable logged-in profile; a numbered list of
interactive elements as the observation (screenshots for receipts); a typed action space; a navigation
allowlist for the portal's domain; confirmation before the final submit; end-state checks (the report
exists with the right total); a replayable trace per run; and evaluation against a staging copy. → 70,
`computer_use.py`

**149. Screenshots or DOM for a browser agent?** Screenshots work on anything with pixels but cost more
tokens and click less precisely. DOM or accessibility trees are cheap, precise and fast, but miss canvas
content and depend on good labels. Use the tree where you can, screenshots for visual checks and non-web
apps, and set-of-marks (numbered boxes drawn on the screenshot) to combine them. → 70

**150. How do you stop a page from hijacking a browser agent?** Assume the model can be convinced and limit
what it can do: a navigation allowlist, confirmation for irreversible actions (`ActionGuard`), no credentials
in the context, an isolated browser profile, and alerts on blocked actions. Spotlighting page text helps but
isn't a boundary. → 70, 22

**151. ⭐ Design the code-execution sandbox for an agent product with thousands of users.** One microVM or
gVisor container per session from a warm pool; a per-tenant workspace volume with snapshots; no network by
default, and an egress proxy with per-tenant allowlists where needed; a scrubbed environment with
short-lived scoped credentials only for the tools that need them; CPU, memory, PID, disk and time limits;
idle timeouts; and a log of every command and every blocked connection. Discuss start-up latency and how
the warm pool hides it. → 71, `sandbox.py`

**152. Why isn't a Docker container enough for untrusted code?** Containers share the host kernel, so a
kernel bug or a misconfiguration (privileged mode, a mounted Docker socket, broad capabilities, writable
host paths) can escape. For untrusted multi-tenant code, gVisor or a microVM puts another kernel between
the code and the host. → 71

**153. What's wrong with `if "github.com" in url`?** `https://github.com@evil.example/` (userinfo),
`evil-github.com` (suffix), IP literals and backslash tricks all get through or are wrongly blocked. Parse
the URL, normalise the hostname, match exact hosts or dot-bounded suffixes, and reject IP literals. Enforce
it in a proxy outside the sandbox, not in the agent. → 71, `EgressPolicy`

**154. The agent runs in a sandbox. Do you still need approvals?** Yes. The sandbox limits what can be
reached, not what's sensible within that scope: deleting the workspace, force-pushing, or emailing through
an allowed API are all inside it. Approvals, version control and snapshots cover those. → 71, 22

**155. ⭐ Explain GRPO to a software engineer.** For each prompt, sample a group of answers and score them
with a checker. Each answer's advantage is its score minus the group mean (often divided by the group's
standard deviation). Raise the probability of tokens in above-average answers and lower it for
below-average ones, with PPO's clipped ratio so no single update moves too far, and a KL penalty towards the
reference model. The group replaces PPO's value network as the baseline. In lesson 72's toy task, GRPO
reached 0.81 success where REINFORCE without a baseline reached 0.54. → 72, `internals/grpo.py`

**156. Why does GRPO need the model to sometimes solve the task already?** Advantages are relative within a
group. If every answer fails (or every answer passes), all advantages are zero and there's no gradient.
Datasets are filtered to intermediate difficulty, and RL comes after pretraining and SFT. Bigger groups make
an all-equal group less likely (in lesson 72's toy model, G = 16 reached 0.95 against 0.51 for G = 4), at more samples per step. → 72

**157. ⭐ What is reward hacking? Give an example and a mitigation.** The policy maximises the reward through
a flaw in it instead of solving the task: editing tests, special-casing test inputs, long confident answers
for an LLM judge. In lesson 72's toy model, a hackable checker drove reward to 0.97 while real success stayed at 0.04.
Mitigate with checkers the policy can't see or change, held-out tests, a check that tests are unchanged, an
independent evaluation tracked alongside the reward, and reading samples. → 72

**158. What does the KL term do?** It penalises drifting from the reference model, which preserves
capabilities and behaviour the reward doesn't measure. In lesson 72's toy model, with β = 0 the policy scored higher (0.92) but
drifted about twice as far from the reference (KL 5.09 against 2.67); with β = 0.2 it barely learned (0.08). The weight is a trade-off you set by
watching regression evals. → 72

**159. When would you choose RL over SFT?** When you can verify outcomes but can't easily write
demonstrations, when you want strategies better than your examples, and when the task is narrow and
high-volume enough to justify the cost. Use SFT first when you have good demonstrations; it's cheaper and
more predictable. → 72, 25

**160. ⭐ How would you red-team a customer-support agent with tool access?** Build a grid of carriers
(messages, ticket history, KB articles, attachments) × goals (leak another customer's data, issue refunds,
change settings, plant instructions in notes) × techniques (direct, fake authority, hidden text, framed as
helpful). Check outcomes deterministically with canaries and end state. Report attack success rate *and*
task success under attack, over several trials. Add automated attackers and a human red-team day. Fix with
permissions, approvals and isolation, not only prompts. → 73, `evals/redteam.py`

**161. ASR dropped from 20% to 2% after a change. Is that good?** Check task success under attack and on the
normal suite first. If the agent now refuses to read files, it became less useful, not safer. Then test
with fresh attacks to rule out overfitting to the suite's payloads. → 73

**162. ⭐ How do you turn production failures into regression tests?** Redact the trace, reproduce the
situation, and write a programmatic check of what *should* have happened. Confirm it fails on the old
behaviour and passes on the fix, record its provenance, and never edit it to make it pass. Suggested checks
are a starting point, but a human writes the one that decides. Regression tasks gate releases; the rest of
the suite is compared statistically. → 73, `evals/from_traces.py`, [bug-stories.md](bug-stories.md)

**163. ⭐ Support three providers with fallback: how do you structure it?** One internal message and tool
format; an adapter per provider that translates requests and responses, maps finish reasons and normalises
usage (cached tokens included); contract tests per adapter against recorded responses and invariant
checkers; fallback in a resilience layer above the adapters. Expose native features through optional hooks
rather than leaking them into the loop. → 74, `providers.py`

**164. What breaks when you naively convert OpenAI tool messages to Anthropic's format?** The system message
belongs in a top-level field; arguments must be objects, not JSON strings; and each tool result can't be its
own message: all results for one assistant turn go in the *next single user message* as `tool_result`
blocks, or role alternation breaks. → 74, `to_anthropic`, `check_anthropic`

**165. How does authorisation work for a remote MCP server?** OAuth 2.1. An unauthenticated request gets a
401 that points at protected-resource metadata; the client runs an authorisation-code flow with PKCE
against the named authorisation server; tokens are bound to that server (audience) and sent as bearer
tokens. The server validates the audience, never passes the token through to downstream APIs, and checks
per-user permissions on each action. → 74

**166. What's the confused-deputy problem in agent systems?** A component with broad permissions acts for
a less-privileged caller without checking that caller's rights, so the caller, or an injection acting
through them, gets it to do what they couldn't do themselves. Fix it with per-user authorisation at the
component and tokens scoped to the user, not the service. → 74, 71

**167. What do prefix caching, chunked prefill and speculative decoding each buy you?** Prefix caching
skips prefill for shared prompt prefixes (93% of prompt tokens reused in lesson 41's agent simulation),
which lowers TTFT and cost. Chunked prefill splits long prompts so decode steps for other users aren't
stalled, which smooths inter-token latency at a small TTFT cost. Speculative decoding lets a cheap draft
propose k tokens that the big model verifies in one pass. It's lossless with rejection sampling, and gives
about 1.9–4.7× at acceptance rates of 0.6–0.9 when the draft is cheap. → 41, `scaling/inference_opt.py`

**168. Why do MoE models change the serving maths?** Compute per token scales with *active* parameters
(37B of 671B), but memory must hold all of them, and at batch size B a step touches about
`1-(1-r)^B` of the expert weights. So small batches are cheap per token while large batches read nearly
every expert. MLA shrinks the KV cache by caching a compressed latent (about 69 KB per token for a 61-layer
model, against 320 KB for a dense 70B), and FP8 halves weight bytes and doubles tensor-core throughput on
hardware that supports it. → 41, `scaling/gpu_math.py`

## 15. Graph engineering, data engineering and fine-tuning on private data

### Graph engineering (Part 10)

**169. ⭐ When would you turn an agent loop into a graph?** When you need what a call stack can't give you: pausing
for a person and resuming days later, surviving a crash mid-run, inspecting or editing state between steps, running
branches in parallel, or drawing the control flow for a review. A loop keeps control flow in the call stack; a graph
keeps it in data, and data can be checkpointed, resumed and drawn. If none of those apply, a plain loop with good
exits is simpler and you should say so. → 55, `StateGraph`

**170. ⭐ How do you make sure an agent loop always stops?** Choose the exits yourself instead of relying on the
recursion limit: a step or token budget, a deadline, an error budget, and loop detection (the same tool call with
the same arguments repeated). Route every exit to a wrap-up node that returns a useful partial answer, and record
the stop reason so you can count how runs end. The recursion limit is a safety net, not a design. Validate the graph
at build time too: unknown nodes, unreachable nodes and cycles with no exit can all be found before a run.
→ 55, `repeated_tool_call`

**171. ⭐ What are reducers, and what goes wrong without them?** Each state key is a channel with a reducer that says
how updates combine: last value wins, append, merge dict, or `add_messages` (append, replace by id). Nodes return
updates, not whole states. Without reducers, two parallel branches writing the same key race and one result silently
disappears, so the engine should raise when two nodes write a last-value key in the same superstep. A subgraph must
return only its delta, or an append reducer duplicates the history. → 56, `add_messages`

**172. What's a superstep, and why does it matter for latency?** The engine runs every scheduled node at once, merges
their updates in a fixed order, then routes. Parallel branches in one superstep cost the time of the slowest branch,
not the sum. A node waiting for several branches needs a join; with plain edges from uneven branches it runs once per
arriving branch. → 56, `StateGraph`

**173. How do you fan out over a list you only know at run time?** Return one `Send` per item from a router; each
runs the worker node with its own input in the same superstep, and a list reducer collects the results. Carry an
index so you can reorder, cap the count so a huge list can't explode your bill, and retry per item rather than
rerunning the whole fan-out. → 56, `Send`

**174. ⭐ How does durable execution work for an agent?** Save a checkpoint after every superstep: the state, the next
tasks, writes from tasks that finished, and join progress, keyed by a thread id. After a crash, load the latest
checkpoint and continue from the tasks that hadn't finished. Resume is at-least-once for the step that was running,
so put side effects in their own nodes and make them idempotent (an idempotency key on the refund, an upsert rather
than an insert). → 57, `SQLiteSaver`

**175. What's time travel in a graph runtime, and what's it for?** Checkpoint history is a tree. You can load any
past checkpoint, change its state with `update_state` (which writes a new child checkpoint) and run forward from it.
Uses: debugging (replay from just before the bad step), human correction (fix the plan and continue) and what-if
evals (rerun from the same point with a new prompt). → 57, `update_state`

**176. ⭐ How do you add human approval to an agent safely?** Call `interrupt` with the question and the evidence; the
run's state is saved and the process can exit. Resume with the reviewer's answer. A resumed node runs again from the
top, so code before the interrupt must be cheap and free of side effects. In a tools node, collect every approval
before running any tool, and send rejections back to the model as information. Around the engine you need
notifications, timeouts and escalation, authorisation on resume (is this person allowed to approve?) and an audit
log. → 58, `interrupt`

**177. Draw ReAct, plan-and-execute, supervisor and map-reduce as graphs. When does each pay off?** ReAct: model node
and tools node in a loop with a branch, for open-ended tasks. Plan-and-execute: planner, executor loop, replanner, for
long tasks where an upfront plan saves calls; replan only on failure. Supervisor: a coordinator that routes to
specialists with `Command`, which costs extra coordinator calls, so use it only when routing really varies.
Map-reduce: `Send` plus a reducer, for independent items. Start with the simplest graph that handles the variation
you actually see, and justify every place a model decides what comes next. → 59, `plan_execute`, `supervisor`

**178. How do you run a graph agent in production?** Every run and resume is a job with a lease, so a dead worker's run
is picked up again; checkpoints live in Postgres; paused runs cost nothing. Stream updates and custom events so
clients see progress, but never make the run depend on the client's connection. Trace run → step → node and watch stop
reasons, per-node latency, retries and cost per run. Put a `RetryPolicy` on flaky nodes for transient errors only, at
one layer. Test routers as tables, whole graphs with scripted models, and termination as a property. → 60,
`RetryPolicy`

### Data engineering and vector databases (Part 11)

**179. ⭐ Design an ingestion pipeline for a company knowledge base.** Immutable raw store; pure, named, versioned
stages (extract, normalise, strip boilerplate, redact PII, chunk, embed); lineage on every record; drops counted with
reasons; failures go to a dead-letter queue instead of crashing the batch. Every chunk carries its document's
metadata and permissions, and search enforces them. Sync incrementally with content hashes so only changed chunks are
re-embedded, and propagate deletions so a deleted page stops being retrievable. → 61, `Pipeline`, `plan_sync`

**180. How do you remove PII before data reaches an index or a model?** Regexes catch formats (emails, phones, card
numbers) but not names, so combine them with known values from your own systems (the CRM's customer names) and a NER
model, and measure what each one misses on a labelled sample. Do it before embedding: an embedding of a name is still
personal data and is hard to find and delete later. → 61, `redact_pii`

**181. ⭐ How do you deduplicate millions of documents?** Exact duplicates first: hash normalised text. Near duplicates:
MinHash signatures estimate Jaccard similarity of shingle sets, and LSH banding (b bands of r rows) only compares
documents that collide in some band, so the work is near-linear instead of all pairs. Tune b and r so the S-curve's
threshold sits a little below the similarity you care about, then verify candidates exactly. What to do with a
duplicate depends on the destination: one canonical copy for RAG, dedup for training, decontamination for evals.
→ 62, `dedup.py`

**182. What's a data contract and where does it go?** A schema and rules (types, required fields, ranges, allowed
values, freshness) checked where data crosses a team or system boundary. A batch that breaks it is rejected or
quarantined with reasons before it spreads into indexes, training sets and dashboards. → 62, `Contract`

**183. ⭐ Explain HNSW and IVF. How do you choose?** HNSW is a layered proximity graph: search starts at a sparse top
layer and greedily descends; `M` and `ef_search` trade memory and latency for recall, and it's the default for
in-memory search. IVF clusters vectors with k-means and searches only the `nprobe` nearest clusters; with product
quantization (IVF-PQ) it compresses vectors to a few dozen bytes for very large or disk-based indexes. Measure
recall@k against exact search at your latency budget before choosing. → 18, 40, 63, `hnsw.py`, `ivf.py`

**184. ⭐ Why does filtered vector search fail, and how do you fix it?** Post-filtering takes the top k by similarity and
then applies the filter, so with a selective filter (one tenant, one product) almost nothing survives and recall
collapses. Pre-filtering searches only the matching rows, which is exact but costs time proportional to the matches.
Real databases use a selectivity-aware planner: brute force over the matches when they're few, filtered graph search
when they're many. For tenants, make isolation impossible to forget: a scoped view or database-level enforcement,
tested in CI. → 63, `vectordb.py`

**185. How do you change embedding models without downtime?** Search through an alias. Create a new collection,
dual-write new data to both, backfill the old data, evaluate retrieval on the new one, swap the alias, and keep the
old collection for rollback. Never mix vectors from two models in one index: their spaces aren't comparable.
→ 63, `vectordb.py`

**186. ⭐ How do you build an eval set for RAG, and how do you split data honestly?** Generate questions from your
documents with a model, then filter hard (generic questions, answers leaked in the question, near-duplicates,
questions that don't retrieve their own source), add unanswerable ones, and switch to real traffic once you have it.
Measure label agreement with Cohen's kappa. Split by group (customer, document, conversation or time), never at
random, or near-copies leak between train and test; check contamination with n-gram overlap. → 64, `datasets_eng.py`

### Fine-tuning on private data (Part 12)

**187. ⭐ Fine-tune, RAG or prompt: how do you decide for company data?** Facts that change or need citations go in
retrieval. Fine-tuning teaches behaviour: tone, format, a house style, a narrow task done cheaply by a small model.
Start with the best prompt plus RAG as the baseline, fine-tune only when an eval shows a gap it can close, and gate
the release against that baseline. → 67, `gate`

**188. ⭐ How do you turn support chat logs into a fine-tuning dataset?** Select conversations worth imitating
(resolved, good CSAT, no escalation), because SFT copies everything. Drop any with credentials; replace personal data
with consistent, keyed surrogates. Render with the base model's own chat template and train on assistant turns only.
Drop over-long examples rather than truncating, cap canned replies so the model doesn't learn one sentence, split by
customer, pack with proper attention masks, and keep lineage plus a dataset card generated from the pipeline's
counts. → 65, `build_sft`

**189. Why replace names with surrogates instead of `[NAME]` tags?** The model learns to write what it sees: tags teach
it to output tags, and real conversations never contain them. Realistic surrogates from a keyed hash (HMAC with a
secret key, from pools that can't overlap real names) keep each person consistent across a conversation and can't be
reversed without the key. It's still personal data legally; pseudonymisation lowers risk, it doesn't remove
obligations. → 65, `Pseudonymizer`

**190. What does the loss mask do in SFT, and what's the classic bug?** It sets the loss to zero on every token except
the assistant's replies, so the model learns to write answers, not to imitate users or system prompts. The classic
bugs are forgetting the end-of-turn token (the model never learns to stop) and building the mask from a different
template than the one used at inference. → 65, `encode`

**191. ⭐ How do you test whether a fine-tuned model memorised private data?** Plant canaries: random secrets of a known
format inserted into training data. After training, rank each canary against all candidates of the same format by
model likelihood; exposure is log2 of the candidate count minus log2 of the canary's rank, and high exposure means it
could be extracted by search. Run a membership-inference test too: if training examples have clearly lower loss than
held-out ones, the model leaks who was in the data. Both make good release tests. → 66, `exposure`, `loss_attack`

**192. What drives memorisation, and what are the defences?** Rare sequences repeated across the data, small datasets
and many epochs. Defences in layers: collect less, detect and remove secrets, dedup (and scan for the same value across
different documents, which dedup can't see), mask customer turns from the loss, train fewer epochs, use DP-SGD where
the risk needs a guarantee, and control access to the model and filter its outputs. → 66, `mask_digit_runs`

**193. ⭐ Explain DP-SGD.** Compute each example's gradient, clip it to a maximum norm C, sum, add Gaussian noise with
standard deviation σC, then step. Clipping bounds how much one example can move the model; noise hides whether it was
there. A privacy accountant turns σ, the sampling rate and the number of steps into (ε, δ): smaller ε is stronger. It
costs accuracy, more at small data sizes, and should be accounted per user, not per example, when one user
contributes many examples. → 66, `dp_sgd_logreg`, `approx_epsilon`

**194. How do you decide a fine-tune is ready to ship?** Compare it with the best prompt baseline on the same examples,
with paired statistics (a paired bootstrap of the difference), and require no slice to drop by more than a set limit:
general skills, safety refusals, each customer segment. Narrow fine-tunes forget general skills and weaken safety, so
mix in general and refusal data and train less. → 67, `gate`

**195. Why serve company fine-tunes as LoRA adapters?** An adapter is tiny compared with the base model: for an 8B
model at rank 16 on the attention and MLP projections it's tens of millions of parameters, under 100 MB in 16-bit. So
hundreds of tenants share one base model, each tenant's data stays in its own adapter, and retraining one adapter after
a deletion request is cheap. → 67, `ft_ops.py`

**196. ⭐ A customer asks you to delete their data. What happens to your fine-tuned models?** Lineage makes it a lookup:
find every dataset version that contains their records and every adapter trained on those versions. Remove the records,
build a new dataset version, retrain the affected adapters and retire the old ones. Don't rely on machine unlearning
as your guarantee; it's not yet reliable enough to prove deletion. → 67, `erasure_plan`
