# Capstone 11: A durable research agent on your own graph engine

> **After Part 11** · **Time:** 2-3 weeks part-time · **Builds on lessons** 62-67 (loops to graphs,
> state and supersteps, checkpoints, human in the loop, architectures, production graphs), plus 3, 42,
> 45 and 46-47 · **Rules:** [capstones README](README.md)

## Why this project

Every agent framework job description lists LangGraph or something like it, and every agent system-design
interview ends up at the same questions: what happens when it crashes halfway, how does a human approve the risky
step, how do you know it will stop, and is the multi-agent version worth what it costs? Most candidates answer from
a framework's documentation. You'll answer from an engine you built and an agent you measured.

You'll build two things. First a small **graph engine**: supersteps, reducers, joins, `Send`, `Command`,
checkpoints with resume and forking, and interrupts. Then a **research agent** on top of it that answers multi-hop
questions from Wikipedia, pauses for approval before it acts, and survives being killed at any step. Finally you'll
measure three architectures against each other, and against a plain loop, on a public benchmark.

## What you're building

```bash
research ask "Which university did the author of the novel that inspired the film Arrival attend?" \
    --thread t-42 --arch plan-execute
# streams: plan (3 sub-questions) -> waiting for approval ...
research approve t-42 --edit-plan plan.json      # resumes from the checkpoint, maybe hours later
research history t-42                            # every checkpoint: step, node, writes
research fork t-42 --at 3 --set prompt=v2        # time travel: rerun from step 3 with a change
research draw --arch supervisor > graph.mmd      # the graph as Mermaid
```

Parts:
- **The engine** (your own package): `StateGraph`, nodes, fixed and conditional edges, joins, reducers, `Send`,
  `Command`, a recursion limit, build-time validation, a checkpointer interface with SQLite (or Postgres) and
  in-memory implementations, `interrupt()` with resume, `get_state_history`, `update_state`, stream modes, per-node
  retry policies, and Mermaid output.
- **The agent**: tools for Wikipedia search and page reading (the public MediaWiki API, cached to disk so runs are
  reproducible), at least three architectures built on your engine (a ReAct graph, plan-and-execute, and a
  map-reduce or supervisor design), and one **action** that needs approval, such as writing the cited answer to a
  GitHub gist or an issue in a test repository.
- **A CLI or small API** with streaming progress, plus a review command or page for pending approvals.

## Rules for this capstone

- **Allowed:** an HTTP client, a model provider SDK (or your capstone 3 gateway), pydantic, sqlite3 or a Postgres
  driver, FastAPI, OpenTelemetry, pytest and hypothesis, a Mermaid renderer.
- **Not allowed:** LangGraph, LlamaIndex Workflows, CrewAI, Google ADK, the OpenAI Agents SDK, Pydantic AI graphs,
  Temporal or any other agent or workflow framework, for the engine *or* the agent. You're building the engine.
  Stretch goal 1 asks you to port the agent to LangGraph afterwards and compare, which is a great interview story.
- Models: any. A free tier (Groq, Gemini) or a local model through Ollama is enough. Report which model you used.

## Milestones

### M1: The engine core
Supersteps with parallel execution, reducers (last value with conflict detection, list append, a message reducer
with replace-by-id), fixed and conditional edges with path maps, joins, `Send`, `Command`, a recursion limit, and
build-time validation (unknown nodes, unreachable nodes, cycles with no exit).

**Done when**
- [ ] Two parallel writes to a last-value key raise an error, and a test proves the merge order is deterministic
      (the same final state across 100 runs with randomised node delays).
- [ ] A test shows that separate edges into a node with uneven branches run it twice, and a join runs it once.
- [ ] A map-reduce over N items runs all N workers in one superstep (assert the superstep count) and combines in
      index order.
- [ ] Validation rejects a cycle with no exit, with a test.

### M2: Checkpoints, resume and time travel
A checkpoint after every superstep, holding the state, the next tasks, pending writes for a partly failed step, and
join progress. Resume after a crash, history, `update_state` creating a child checkpoint, and forking.

**Done when**
- [ ] Killing the process (`kill -9`, not an exception) at a random superstep and restarting finishes the run with
      **zero** repeated model calls for completed nodes, verified by counting calls over at least 50 random kills.
- [ ] A step where two of three parallel tasks succeed and one fails resumes by running only the failed task.
- [ ] Forking from an old checkpoint leaves the original branch's history unchanged, with a test.

### M3: Human in the loop
`interrupt()` inside nodes, static `interrupt_before`, resume with an answer, parallel interrupts resumed by task id.
The agent asks for approval of its research plan and of its action. The reviewer can approve, reject with a note, or
edit.

**Done when**
- [ ] A test demonstrates the re-run rule (code before `interrupt()` runs twice) and your agent's action happens
      exactly once even when the process is killed right after the approval.
- [ ] A rejected action goes back to the model as information, and the agent responds sensibly (shown in a
      recorded run).
- [ ] Pending approvals older than a configurable timeout are escalated or auto-rejected by a scheduled command.

### M4: Loop engineering and the agent
The ReAct graph has named exits: step budget, loop detection, a cost budget, and a wrap-up node. Every run records
a `stop_reason`. Build the other two architectures on the same tools.

**Done when**
- [ ] A property test runs the ReAct graph against a random fake model at least 200 times and every run ends with a
      stop reason, never with a recursion error.
- [ ] Each architecture is drawn as Mermaid in the README, generated by your engine.

### M5: Observability
Spans for run, step and node (OpenTelemetry or your own tracer), streaming of updates and custom events to the CLI,
and a summary per run: model calls, tokens, cost, supersteps, wall time, stop reason.

**Done when**
- [ ] A trace of one run is in the repository (a screenshot or exported JSON) showing parallel research nodes and a
      retry.

## The measurement

Use a public multi-hop question set: **[FRAMES](https://huggingface.co/datasets/google/frames-benchmark)** (Google,
824 questions that need several Wikipedia articles), or HotpotQA's distractor dev set if FRAMES doesn't suit your
model. Take a fixed random sample of at least 100 questions, and commit the ids. Grade answers with exact match after
normalisation plus an LLM judge you've checked against 30 of your own labels (lesson 21), and report the judge's
agreement.

**Experiment 1: architectures.** Same model, same tools, same questions:

| Architecture | Accuracy (95% CI) | Model calls / question (mean, p95) | Cost / question | p95 latency | Stop reasons |
|---|---|---|---|---|---|
| Plain loop (lesson 3 style, no graph, step limit only) | | | | | |
| ReAct graph with loop engineering | | | | | |
| Plan-and-execute (replan on failure) | | | | | |
| Map-reduce or supervisor | | | | | |

**Experiment 2: durability.** For 50 runs, kill the process at a random superstep and resume. Report repeated model
calls for completed nodes (target: 0), extra wall time, and the calls a from-scratch restart would have needed.

**Experiment 3: loop engineering.** Turn off loop detection and the cost budget, keeping only the step limit. Report
how the mean and p95 model calls change, and how many runs ended at the limit with no useful answer.

Report confidence intervals (bootstrap or Wilson) and don't claim a difference the intervals don't support.

## Stretch goals (one is needed for Portfolio-ready)
- **Port to LangGraph.** Rebuild the best architecture in LangGraph, run the same 100 questions, and write a page
  comparing the code, behaviour and numbers with your engine: where they differ and why.
- **Async engine.** Run supersteps with `asyncio.TaskGroup`, streaming tokens from async model calls. Compare
  throughput when 20 questions run concurrently against the thread-pool version.
- **Postgres checkpointer with leases**, so several workers can process threads safely, plus a test with two workers
  racing for the same thread.
- **Graph versioning**: a checkpoint migration that renames a node, tested by pausing 20 runs on the old graph and
  resuming them on the new one.

## Where people get stuck
- Your merge is deterministic in tests but not in production. What's different about the order you apply writes in?
- After a resume, a `Send` task runs with the wrong input. Where should the payload have been stored?
- The plan-approval interrupt works, but the plan the human approved isn't the plan that ran. Why? (Hint: what runs
  again on resume?)
- The supervisor scores lower than the ReAct graph. Is that a bug, or a result? How would you tell?
- Your kill test passes 50 times. What kind of crash could it still be missing?

## Questions the review (and interviews) will ask
1. Walk through one superstep of your engine: scheduling, execution, merging, routing, checkpointing.
2. What exactly is in your checkpoint, and what breaks if each field is removed?
3. Your agent is killed right after a human approves the action. What happens, line by line, and why does the
   action happen once?
4. Which architecture won on your benchmark, and what did it cost? Would you ship it?
5. How do you know your agent always stops?
6. How would you deploy a new version of the graph while 500 runs are paused waiting for approval?
7. When would you use LangGraph, an agent SDK, or Temporal instead of your engine?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, a graph engine for LLM agents (supersteps, reducers, map-reduce, checkpoints with resume and
> time travel, human-in-the-loop interrupts) and a Wikipedia research agent on it. On **100** FRAMES questions, the
> **&lt;architecture&gt;** design reached **X%** accuracy at **Y** model calls per question, against **Z%** for a plain
> loop; **50** random process kills resumed with **0** repeated model calls.

## Getting started
1. Write the superstep loop with plain nodes and two reducers first, about 50 lines, and its tests.
2. Add checkpoints before interrupts: interrupts are just a special way of stopping with a checkpoint.
3. Build the plain-loop baseline and the benchmark harness early, so every engine feature can be measured against it.
