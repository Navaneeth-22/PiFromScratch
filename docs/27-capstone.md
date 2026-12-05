# Lesson 27: Capstone projects

Following lessons is learning; extending the system on your own is what you'll talk about in
interviews. Pick one or two of these, build them with tests, measure them with the eval harness,
and write up what you found. Each sketch says which lessons it builds on.

## 1. Real-embedding retrieval study (RAG, evals): 1 day
Run `rag.bench` with a real embedding model (Ollama `nomic-embed-text`, Gemini embeddings), add
30 labelled queries of your own, sweep chunk size and k, and add LLM reranking. Write a table: which
configuration wins, with bootstrap CIs. *Lessons 17-21.*

## 2. Scheduled tasks (cron), as Hermes has: 1-2 days
A `schedule` tool that saves `{cron, prompt, deliver_to}` to SQLite, and a `hermes-lite scheduler`
process that runs due jobs in fresh agents and stores the output (or sends it, see 3). Handle
overlapping runs, missed runs after downtime, and idempotency. *Lessons 5, 8, 15, 24.*

## 3. Messaging gateway (Telegram or Discord): 1-2 days
Map each chat to a session, stream progress as edited messages, and handle approvals with inline
buttons (finally a real UI for the `ask` permission). Per-user memory and workspaces.
*Lessons 5, 6, 22, 24.*

## 4. Sandboxed terminal backend: 1 day
Run `terminal` inside a Docker container (`docker exec`) with the workspace mounted, no
credentials, and network off or allowlisted. Re-run the injection tests: what can a hijacked model
still do? *Lessons 4, 22.*

## 5. OpenTelemetry export + dashboard: 1 day
Export spans via OTLP to Jaeger or Arize Phoenix (both free, local) and build a dashboard: p50/p95
latency, tokens per turn, retry rate, tool error rate per tool. *Lesson 16.*

## 6. Fine-tune a small model on your agent's trajectories: 2-3 days
Run the eval suite many times with `--keep-transcripts` on a strong free model, export the passing
trajectories, fine-tune a small open model (Qwen 0.5-1.5B with Unsloth on free Colab), serve it
with Ollama, and run the same evals. Did it improve over the base small model? Where does it
still fail? *Lessons 20, 25.*

## 7. Cost-aware cascade for the agent: 1-2 days
Route each turn to a small or big model with the router or cascade from lesson 26. Measure pass
rate and cost per task against always using the big model, with a paired bootstrap.
*Lessons 16, 20, 26.*

## 8. Voice or browser interface on the HTTP API: 2 days
A small web UI over `hermes-lite serve` using `EventSource` for SSE: streaming text, tool-call
cards, the trace link per turn. *Lesson 24.*

## Writing it up

For each project: a short design note (problem, approach, alternatives), tests, a measurement, and
one paragraph on what didn't work. Put the links in your README. That's what turns a course into a
portfolio.

Aiming for a forward deployed engineer role? Lesson 57's [Harbor Mutual engagement](57-capstone-engagement.md)
is a capstone shaped like a real customer deployment: scope, data memo, measured extraction, SQL
assistant, deployment, security note and a pilot report.
