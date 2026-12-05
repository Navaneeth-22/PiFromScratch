# Lesson 34: Contributing to Hermes Agent

You've built a Hermes in miniature. This lesson maps it onto the real
[Hermes Agent](https://github.com/NousResearch/hermes-agent) and its contribution rules, so you
can contribute there with confidence. **Details current as of December 2026.** Projects change
fast: always re-read `CONTRIBUTING.md` and `AGENTS.md` before starting.

The previous six lessons were general. This one is specific: which file in the real project
corresponds to each thing you built, the two invariants every Hermes change is judged against (and why
each exists, in numbers), how to decide what *kind* of change to make, the development setup, and a
first-week plan. Because you built every piece in miniature, you can read the real code as "the same idea
with production concerns added", which is the fastest way into any large codebase.

## What you'll learn

- Where each Hermes Lite concept lives in Hermes Agent.
- The two review invariants, prompt-cache stability and the narrow core, and the cost reasoning behind them.
- The footprint ladder, applied to four example feature requests.
- Skill or tool: how to decide, with examples.
- Setting up a safe development environment and why their test runner is built the way it is.
- Their rules, mapped to the lessons that taught them, and a first-week plan.

## Hermes Lite → Hermes Agent

| Concept (lesson) | Hermes Lite | Hermes Agent |
|---|---|---|
| agent loop (3, 5) | `agent.py: AIAgent.run_conversation` | `run_agent.py` (facade) → `agent/conversation_loop.py`, `agent/turn_*.py` (35 turn-phase modules) |
| system prompt (5) | `prompt_builder.py` | `agent/prompt_builder.py` |
| tool registry (4) | `tools/registry.py` | `tools/registry.py` (the most imported module: 63 importers), `model_tools.py`, `tools/toolsets.py` |
| file / terminal tools (4) | `tools/files.py`, `tools/terminal.py` | `tools/file_operations*.py`, `tools/terminal_tool.py` + backends |
| dangerous command approval (4, 22) | `terminal.py: check_dangerous` | `tools/approval*.py`, `approval/gate.py` |
| memory (6) | `memory.py`, `tools/memory_tool.py` | `tools/memory_tool.py`, `tools/memory_tool_store.py`, `agent/memory_manager.py` + provider plugins |
| skills (7) | `skills.py`, `tools/skills_tool.py` | `tools/skill_*.py` (29 files), `skills/`, `optional-skills/` (820 files) |
| sessions + search (8) | `sessions.py` | `persistence/sqlite/` (126 files), `tools/session_search_tool.py` |
| learning loop (9) | `review.py` | `agent/background_review.py` |
| compression (10) | `compression.py` | `agent/context_compressor*.py` (pluggable `ContextEngine`) |
| subagents (11) | `tools/delegate_tool.py` | `tools/delegate_task_tool.py` |
| redaction (22) | `security.py: redact` | `agent/redact.py` (38 importers) |
| MCP (23) | `mcp_client.py` | `tools/mcp/` (33 files) |
| evals (20) | `evals/` | `evals/` (live-model A/B and probe harnesses) |

Run `hermes-lite repomap` on a sparse checkout of their `agent/` and `tools/` directories to see
this for yourself (lesson 29). Because you built each piece, you'll recognise what their versions
add: profiles, 25+ messaging platforms, provider adapters, approval leases, durable compression.

## The two invariants

From Hermes's root AGENTS.md, "the lens for reviewing any change":

1. **"Per-conversation prompt caching is sacred."** Don't mutate past context, swap toolsets,
   reload memories or rebuild the system prompt mid-conversation; the one exception is
   compression.
2. **"The core is a narrow waist; capability lives at the edges."** Every tool schema is sent on
   every API call, so the bar for a new core tool is high.

You've already built both ideas, so you can see *why* they're rules rather than preferences.

### Why prompt caching is sacred

Provider prompt caches match an exact prefix (lessons 13 and 26). Hermes Lite freezes the system prompt
at session start (lesson 5), injects a frozen memory snapshot rather than live memory (lesson 6), and runs
the background review as a fork that reuses the parent's prefix (lesson 9). All three exist to keep the
prefix byte-identical turn after turn.

Lesson 26's cost model puts a number on it. A 50-step agent run at $3 / $15 per million tokens costs
about **$0.62 with caching and $4.05 without**: 6.5 times more. A change that rebuilds the system prompt
mid-conversation (say, to show the current time, or to reload a memory the agent just saved) invalidates
the cache for everything after the changed byte, on every following call. One innocent-looking line can
multiply the cost of every long session by several times and slow every response, because cached prefixes
also skip prefill. That's why a PR that "just adds the date to the system prompt" gets rejected, and why
the fix is to put volatile information in the latest user message instead.

### Why the core is a narrow waist

Every core tool's schema is sent with every request (lesson 23 measured ~175 tokens per tool). Add ten
tools "that someone might find useful" and every user pays ~1,750 extra tokens per call, forever, and the
model chooses less accurately among more tools. A capability that lives at the edge (a skill loaded on
demand, a plugin, an MCP server the user opts into) costs nothing for users who don't need it.

### The footprint ladder

This is where the footprint ladder comes from. Take the highest rung that solves the problem:

```
extend existing code → CLI command + skill → service-gated tool → plugin → MCP server in the catalog → new core tool
   (most preferred)                                                                                     (last resort)
```

Applied to four hypothetical feature requests:

| Request | Rung | Why |
|---|---|---|
| "`read_file` should show line numbers for large files" | extend existing code | the tool exists; add a parameter with a compatible default |
| "help me run `git bisect` on a regression" | CLI command + skill | the agent already has a terminal; a skill teaches the procedure, costing tokens only when loaded |
| "post updates to our company's issue tracker" | plugin or MCP server | needs auth and an external API, but only some users want it |
| "a precise, always-on check before every file write" | (core, maybe) | logic that must run identically every time, in the harness, not something the model chooses to do |

### Skill or tool?

The most common newcomer question. Hermes's answer: **"The answer is almost always skill."** A tool is
justified for three things:

- **API or auth integration managed by the harness** (credentials the model must never see, lesson 22).
- **Logic that must run precisely every time** (a validation, a security check), where "the model usually
  follows the instructions" isn't good enough.
- **Binary or streaming data** the model can't handle as text through the terminal.

Everything else, a workflow, a procedure, how to use a CLI well, is knowledge, and knowledge belongs in a
skill (lesson 7): plain text, loaded when relevant, editable by users, and free when unused.

## Setting up (follow their docs; this is the outline)

```bash
git clone https://github.com/<you>/hermes-agent && cd hermes-agent
git remote add upstream https://github.com/NousResearch/hermes-agent
# pick a DISPOSABLE dev home first, so experiments never touch a real ~/.hermes:
export HERMES_HOME=~/hermes-dev-home
source ./activate                     # provisions the pinned environment (Python 3.14, Node, pnpm)
just                                  # lists every developer command
just check                            # every blocking lint/code-health check CI runs
just test tests/tools/                # the canonical runner: scripts/run_tests.sh, never bare pytest
```

Their test runner exists for reasons worth understanding: it clears credentials, sets `TZ=UTC`,
isolates `HERMES_HOME`, and runs each test file in its own subprocess so global state can't leak
between files. Tests never reach the network (servers on 127.0.0.1, like this repo's fake LLM).

## Their rules, mapped to lessons

| Hermes rule | Lesson |
|---|---|
| Conventional Commits with scopes (`fix(cli): ...`, `feat(gateway): ...`) | 30 |
| branch names `fix/`, `feat/`, `docs/`, `test/`, `refactor/` | 30 |
| rebase onto main before merging; one logical change per PR | 30, 33 |
| bug fixes: repro on `main`, the exact line, the whole class of bug, 1-2 tests "proven red on the base" | 31 |
| no change-detector tests, no source-reading tests, no faking `sys.platform` (use `@pytest.mark.platforms`) | 31 |
| `just check` must pass: complexity ratchet (CC ≤ 20, ≤ 300 lines/function, ≤ 2,000 lines/file) | 32 |
| errors name cause + remediation; comments keep the WHY; no defensive clutter | 32 |
| dependency upper bounds + committed lockfile | 32 |
| search issues AND merged/closed PRs first; comment before larger work | 33 |
| security findings in scope go to private advisories, never public issues | 28, 33 |
| new config keys and slash commands ship with their docs | 32 |

## Good first contributions to Hermes

In order of how approachable they usually are:

1. **Reproduce and fix a bug you hit as a user.** Their #1 priority. Install Hermes, use it daily
   for a week, and note every rough edge.
2. **Cross-platform fixes** (their #2 priority): if you're on macOS or Windows/WSL2, you're
   valuable for finding and testing platform-specific bugs.
3. **Docs fixes** in `website/docs/`: wrong commands, outdated examples. Low risk, real value,
   and a good way to learn their review process.
4. **An optional skill** for a workflow you know well. Read the **HARDLINE skill authoring
   standards** first. Reviewers reject PRs that break them: description ≤ 60 characters ending with
   a period, no marketing words, refer to native tools (`search_files`, not `grep`), the fixed section
   order (When to Use, Prerequisites, How to Run, Quick Reference, Procedure, Pitfalls,
   Verification), helper scripts in `scripts/`, tests with stdlib + pytest and no network, and
   the human contributor credited as `author`.
5. **Tests** for under-tested behaviour, written as behaviour contracts.
6. **Review open PRs**: test them on your platform and report results.

What not to start with: new core tools, new `HERMES_*` environment variables for non-secret
config, hooks "for future use", or large refactors you haven't discussed.

## A first-week plan for Hermes

| Day | Do |
|---|---|
| 1 | Read README, CONTRIBUTING.md, root AGENTS.md and the AGENTS.md of one area. Install and use Hermes. |
| 2 | Dev setup; `just check` and `just test tests/tools/` green on clean `main`. |
| 3 | `repomap` + trace one path (e.g. how a tool call is dispatched) with notes. |
| 4 | Browse `good first issue` / `bug` labels; search for duplicates; pick one; comment with a plan. |
| 5-6 | Failing test → fix → `just check` → self-review the diff. |
| 7 | Open the PR with their template filled in completely. |

## Common mistakes

- **Starting with a new core tool** or a new `HERMES_*` environment variable.
- **Anything that changes the prompt prefix mid-conversation.**
- **Running bare `pytest`** instead of their runner, then chasing failures caused by leaked state.
- **Experimenting in your real `~/.hermes`**: set a disposable `HERMES_HOME` first.
- **Skipping the area's AGENTS.md.** Each area has its own rules on top of the root ones.
- **A skill that ignores the HARDLINE standards.** Reviewers reject them on sight.

## Key takeaways

- Every Hermes Lite concept has a production counterpart; read the real code as "the same idea plus production concerns".
- Prompt-cache stability is sacred because breaking it multiplies cost and latency for every long session.
- The core is narrow because every tool schema costs every user tokens on every call.
- Climb the footprint ladder from the top: extend, then skill, then edges; core last.
- Skill, almost always; a tool only for harness-managed auth, must-run logic, or binary/streaming data.

## Interview questions

1. **Why would a project reject a PR that adds the current date to the system prompt?** It changes the
   prompt prefix every day (or turn), invalidating the provider's prompt cache: several times the cost and
   slower responses for long sessions. Put volatile data in the latest message instead.
2. **When should a capability be a tool versus a skill or plugin?** A tool for harness-managed auth, logic
   that must run every time, or binary/streaming data; otherwise a skill or an opt-in plugin/MCP server, so
   users who don't need it don't pay for its schema.
3. **Why does a project have its own test runner instead of plain pytest?** To guarantee isolation (no
   credentials, fixed timezone, temporary home, a subprocess per file so global state can't leak) and make
   CI and local runs identical.
4. **How would you approach your first contribution to a large agent framework?** Use it, read the
   contributor and agent docs, get tests green on main, trace one path, pick a small bug you hit, search for
   duplicates, comment with a plan, then a small, tested PR.

## Exercises

1. Blobless-clone Hermes (`git clone --filter=blob:none`) and find, using only their docs and
   `rg`: where a tool is registered, where the dangerous-command patterns live, and where the
   background review fork is created.
2. Pick one bundled skill in their `skills/` directory and check it against the HARDLINE standards.
   Any violations? (That could be your first PR.)
3. Write a skill for a workflow you know (git bisect, for example) in their format, test it with
   `hermes --toolsets skills -q "Use the X skill to do Y"`, and get feedback on Discord before
   opening a PR.
4. For each row of the "Hermes Lite → Hermes Agent" table, open the Hermes file and write one sentence on
   what it adds beyond your version (for example: approval leases, pluggable context engines).
5. Find a merged Hermes PR that was rejected-then-reworked, or a closed one, and identify which invariant or
   ladder rung the discussion turned on.

Next: [Lesson 35: The contribution lab, and your first real PRs](35-contribution-lab.md)
