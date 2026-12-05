# Lesson 74: Provider APIs, agent SDKs and remote MCP

**Code:** [`providers.py`](../hermes_lite/providers.py) · [`mcp_client.py`](../hermes_lite/mcp_client.py) · **Tests:** `tests/test_frontier.py` (provider tests)

Hermes Lite talks to every model through one format, OpenAI Chat Completions, because almost every provider
and open-source server accepts it. That was the right choice for learning: one loop, any model. On the job you
will also work with the providers' **native** APIs, because that's where their best features are, with **agent
SDKs and frameworks**, because your team may have adopted one, and with **remote MCP servers**, because that's
how agents now connect to company systems. This last lesson covers all three, from the angle that matters in
practice: what the differences are, what breaks when you ignore them, and how the concepts map onto what you
built in this course.

## What you'll learn

- The three main wire formats (Chat Completions, Anthropic Messages, OpenAI Responses) and translating between
  them safely.
- What you lose behind a compatibility layer, and when to go native.
- Gateways and multi-provider fallback.
- Agent SDKs and frameworks, mapped onto the components of Hermes Lite.
- Remote MCP: Streamable HTTP, sessions, and OAuth authorization.
- Agent-to-agent protocols, briefly.

## 1. Three formats for the same conversation

| | OpenAI Chat Completions | Anthropic Messages | OpenAI Responses |
|---|---|---|---|
| system prompt | a `system` message | a top-level `system` field | `instructions` (or a developer/system item) |
| tool call | `tool_calls` on the assistant message | a `tool_use` content block | a `function_call` item |
| tool result | one `tool` message per call | `tool_result` blocks inside a *user* message | a `function_call_output` item |
| tool schema | `{"type": "function", "function": {name, description, parameters}}` | `{name, description, input_schema}` | `{"type": "function", name, description, parameters}` |
| tool arguments | a JSON **string** | a JSON **object** | a JSON **string** |
| role order | anything goes | must alternate, starting with user | a flat list of items |
| conversation state | you resend everything | you resend everything | optionally kept server-side (`previous_response_id`) |

None of this is hard, and all of it causes production incidents when it's done carelessly. `providers.py`
translates between the three and checks the invariants each format enforces.

### Chat Completions → Anthropic

```python
body = to_anthropic(messages, tools, cache_system=True)
```

The conversation from the test (a system prompt, a user request, an assistant turn calling `read_file`
twice, two tool results, a final answer) becomes:

```
system:   [{"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}]
messages: user      [text "Read a and b"]
          assistant [tool_use c1 read_file {"path": "a"}, tool_use c2 read_file {"path": "b"}]
          user      [tool_result c1 "A", tool_result c2 "B"]      ← ONE message, two blocks
          assistant [text "Both read."]
```

Four rules are doing the work:

1. **System messages move to the top-level field.** Anthropic has no system role inside `messages`.
2. **Arguments are parsed into objects.** `'{"path": "a"}'` becomes `{"path": "a"}`. Malformed arguments
   aren't dropped; they're kept as `{"_raw": "..."}` so the failure stays visible.
3. **Consecutive tool results merge into one user message.** Two separate user messages in a row break the
   alternation rule and the request is rejected. This is the most common translation bug.
4. **Consecutive same-role messages merge**, and a conversation that starts with an assistant message gets a
   placeholder user message first.

`cache_system=True` adds a `cache_control` breakpoint to the system prompt. That's an example of a native
feature: on that API you choose where cache breakpoints go (up to a small number per request), and the cached
prefix is reused for a few minutes by default. Other providers cache automatically by prefix. The rules of
lesson 68 apply either way; only the controls differ.

`check_anthropic(body)` returns the problems the API would reject: wrong first role, repeated roles, and a
`tool_use` without a matching `tool_result` in the next user message. Running a validator like this in tests
catches translation bugs before a provider does.

### Anthropic → the agent loop

```python
out = from_anthropic_response(resp)
out["message"]        # {"role": "assistant", "content": "Reading.", "tool_calls": [... arguments as a JSON string ...]}
out["finish_reason"]  # "tool_use" → "tool_calls", "end_turn" → "stop", "max_tokens" → "length"
out["reasoning"]      # the text of any thinking blocks
out["prompt_tokens"]  # input_tokens + cache_read_input_tokens + cache_creation_input_tokens
```

Look at the last line. Anthropic reports uncached, cache-read and cache-write input tokens *separately*;
OpenAI-style `prompt_tokens` is the total, with the cached part broken out. Summing the wrong fields makes
your cost dashboard (lesson 16) wrong by up to 10× on cache-heavy agent traffic, in either direction. Usage
accounting is part of any provider integration.

### Chat Completions → Responses

```python
to_responses(messages, tools)
# {"instructions": "Be brief.",
#  "input": [user, function_call c1, function_call c2, function_call_output c1, function_call_output c2, assistant],
#  "tools": [{"type": "function", "name": "read_file", ...}]}
```

The Responses API flattens the conversation into typed items, and adds things Chat Completions doesn't have:
server-side conversation state, built-in tools that run on the provider's side, and reasoning items that are
carried between turns for you (lesson 69 §6).

## 2. What a compatibility layer costs

Speaking only Chat Completions keeps your code portable, at the price of the lowest common denominator.
Features that are usually native-only, or only partly exposed through compatibility endpoints:

| Feature | Why you'd want it |
|---|---|
| explicit prompt-cache control | choose breakpoints; longer cache lifetimes for long agent sessions |
| extended thinking with signed blocks | correct multi-turn tool use with reasoning (lesson 69) |
| server-side tools (web search, code execution, file search) | no infrastructure of your own for common tools |
| batch APIs | typically about half price for work that can wait hours (evals, backfills, lesson 39) |
| stateful conversations | smaller requests; reasoning carried across turns |
| citations, document inputs, file storage | grounded answers without building it yourself |
| strict structured outputs | exact schema adherence (lesson 14) |

A practical architecture keeps your own internal message format (Hermes Lite's is Chat Completions, which is a
fine choice) and puts provider adapters at the edge, like `providers.py`: the agent loop, memory, evals and
tools stay provider-neutral, and each adapter can use native features. That's also what makes cross-provider
fallback (lesson 15) possible: the fallback provider gets a correctly translated request, not a request in a
format it half-supports.

**Gateways** (LiteLLM, OpenRouter, cloud providers' model gardens, internal LLM gateways at larger companies)
do this translation as a service, and usually add key management, budgets, logging and routing. They're worth
it once several teams share providers. Two things to check before adopting one: whether it passes through the
native features you need (or flattens them), and how it reports usage, especially cached tokens.

## 3. Agent SDKs and frameworks

Every major lab now ships an agent SDK (OpenAI's Agents SDK, the Claude Agent SDK, Google's Agent Development
Kit), and there are independent frameworks (LangGraph, Pydantic AI, CrewAI, LlamaIndex, Mastra and others).
Lesson 54 §3 covered how to choose and adopt one. Here's the more useful skill for interviews and code
reviews: **mapping a framework's concepts onto what you built**, so you can read any of them quickly and see
what it does and doesn't handle.

| Concept | What it is | In Hermes Lite |
|---|---|---|
| agent / runner | the model + tools loop, with stop conditions | `AIAgent._run_turn` (lesson 3), `max_iterations`, `RunBudget` (lesson 42) |
| tools / function tools | typed functions exposed to the model | `tools/registry.py` (lesson 4) |
| handoffs / sub-agents | delegating to another agent, as a tool or by transferring control | `delegate_task` (lesson 11), `multiagent.py` (lesson 47) |
| guardrails | checks on input, output and tool calls | `guardrails.py` (lesson 49), permission policy (lesson 22) |
| sessions / memory | persisted conversations, long-term facts | `sessions.py` (lesson 8), `memory.py` (lesson 6) |
| context management | compaction, clearing, caching | `compression.py` (lesson 10), lesson 68 |
| tracing | spans for model and tool calls | `tracing.py` (lesson 16) |
| workflows / graphs | deterministic orchestration with LLM steps | `workflows.py` (lesson 46) |
| human in the loop | approvals, interrupts, resuming | `approve` callbacks (lesson 22), parked approvals (lesson 24 exercise) |
| durable execution | surviving restarts mid-task | job queues (lesson 39) |
| evals | measuring behaviour | `evals/` (lessons 20-21, 73) |

Reading a new framework, ask the questions this course trained you to ask:

- **How does it keep tool calls and results paired** when a run is interrupted? (lesson 5's `repair_history`)
- **What does it put in the context**, and can you see the exact request? (lesson 68)
- **Does it count subagents' usage against the budget?** (lesson 42; this repo's own first version didn't)
- **Where do untrusted tool outputs go**, and is there any spotlighting or permission layer? (lesson 22)
- **Can you run it against a fake model in tests?** (lesson 31's fake LLM)
- **How does it trace**, and does it follow the OpenTelemetry GenAI conventions? (lesson 16)

A framework saves you the loop and the plumbing. It doesn't save you context engineering, evals, security
or cost control. Those are where the work is, and they're what the interview will probe.

## 4. Remote MCP

Lesson 23 built an MCP client and server over **stdio**: the client starts the server as a subprocess and
they exchange JSON-RPC over stdin and stdout. That's right for local tools. Company systems (the CRM, the
ticket tracker, the data warehouse) are reached over the network, and that's where the protocol has grown most.

### Transport: Streamable HTTP

Since the 2025 revisions of the spec, remote servers use **Streamable HTTP**, which replaced the earlier
HTTP+SSE transport:

```
POST /mcp                                     ← every client message is a POST of one JSON-RPC message
  Accept: application/json, text/event-stream
  Mcp-Session-Id: 3f2a…                       ← issued by the server at initialize, echoed on later requests
  {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "search_tickets", "arguments": {...}}}

→ 200 application/json                        ← a single response, or
→ 200 text/event-stream                       ← a stream: progress notifications, then the response
GET /mcp  (optional)                          ← a stream for server-initiated messages
```

The session id ties requests to server-side state, so the same scaling questions as lesson 24 apply: sticky
routing or shared session storage across replicas, and timeouts for abandoned sessions.

### Authorization: OAuth for agents

A remote MCP server holds real permissions, so who is calling matters. The spec's authorization model is
OAuth 2.1:

1. The client calls the server without a token and gets `401` with a pointer to the server's **protected
   resource metadata**, which names the authorization server to use.
2. The client runs a standard OAuth authorization-code flow with **PKCE** against that authorization server:
   the user logs in and consents in a browser. Clients that weren't pre-registered can register themselves
   dynamically, or identify themselves with a metadata document, depending on the server.
3. The client sends the access token as `Authorization: Bearer …` on every request. The token is requested
   for this specific server (a resource indicator), so it can't be replayed against a different one.

Two security rules from the spec are worth knowing by name, because they come up in design reviews:

- **No token passthrough.** An MCP server must not accept tokens that weren't issued for it, and must not
  forward the client's token to the APIs behind it. If it calls another API, it gets its own token for that
  API. Passthrough lets anyone holding a token for one service use it against others.
- **Confused deputy.** A server acting with its own broad permissions on behalf of many users must check
  that *this* user is allowed to do *this* thing. Otherwise, a user (or a prompt injection acting through the
  user's agent) can get the server to do what the user couldn't.

### The rest of the protocol

Tools are the part everyone uses. The protocol also has **resources** (data the client can read and attach to
the context), **prompts** (templates the user can invoke), **sampling** (the server asks the client's model for
a completion), **elicitation** (the server asks the user for input mid-call), and structured tool output with
an output schema. Lesson 22's and lesson 23's security points apply to all of them: descriptions, resources
and sampling requests are untrusted input, and `mcp_client.py` screens tool descriptions for exactly that
reason. A public registry of MCP servers exists; treat entries in it the way you'd treat packages from a
public registry.

## 5. Agent-to-agent protocols

MCP connects an agent to tools and data. A separate protocol family connects agents to *other agents* run by
different teams or companies, most visibly A2A (started by Google and moved to the Linux Foundation): agents
publish a description of their capabilities ("agent cards"), accept tasks, stream progress and return
artifacts. The engineering questions are the ones from lesson 47 across an organisational boundary: what each
agent is trusted to do, how failures and partial results propagate, and whose budget pays. Expect the space to
keep moving; know the problem it solves rather than the details of any one version.

## Common mistakes

- **Sending each tool result as its own user message** to an API that requires alternation and grouping.
- **Passing argument strings where objects are expected** (or the reverse).
- **Summing the wrong usage fields**, so cached tokens are double-counted or lost.
- **Hard-coding one provider's format into the agent loop** instead of keeping adapters at the edge.
- **Adopting a framework without checking** context control, budgets, tool-pair repair and testability.
- **Remote MCP servers that pass the user's token through** to downstream APIs.
- **Trusting remote tool descriptions and resources** as if they were your own prompt.

## Key takeaways

- Keep one internal message format and translate at the edge; validate each provider's invariants in tests.
- Native APIs carry the best features (caching control, thinking, server tools, batch, state); compatibility
  layers flatten them.
- Usage accounting differs by provider; get cached tokens right or the cost numbers are wrong.
- Read agent frameworks by mapping their concepts onto the loop, tools, context, memory, guardrails, tracing
  and evals you built.
- Remote MCP is Streamable HTTP with sessions and OAuth 2.1; tokens are per server, never passed through, and
  servers must guard against confused-deputy attacks.

## Interview questions

1. **You need to support three model providers with fallback. How do you structure the code?** One internal
   message and tool format; an adapter per provider that translates requests and responses, maps finish
   reasons and normalises usage (cached tokens included); contract tests for each adapter against recorded
   provider responses and invariant checkers; fallback in a resilience layer above the adapters (lesson 15).
   Native features exposed through optional, provider-specific hooks rather than leaking into the loop.
2. **What breaks when you naively convert OpenAI tool messages to Anthropic's format?** System messages in
   the wrong place, argument strings instead of objects, and each tool result as its own user message, which
   breaks role alternation and the rule that all results for an assistant turn come in the next user message.
3. **We're adopting an agent framework. What do you check?** Whether you can see and control the exact
   context sent to the model, how it keeps tool calls paired on interruption, budgets including sub-agents,
   permission and approval hooks, treatment of untrusted tool output, tracing standards, testability with a
   fake model, and how hard it is to leave.
4. **How does authorization work for a remote MCP server?** OAuth 2.1: an unauthenticated request gets 401
   pointing at protected resource metadata; the client runs an authorization-code flow with PKCE against the
   named authorization server; tokens are bound to that server and sent as bearer tokens. The server validates
   the audience, doesn't pass tokens through to downstream APIs, and checks per-user permissions on every action.
5. **What's the confused-deputy problem in agent systems?** A component with broad permissions acts on behalf
   of a less-privileged caller without checking the caller's rights, so the caller (or an injection acting
   through them) gets the component to do things the caller couldn't. Fix it with per-user authorization
   checks at the component and tokens scoped to the user, not the service.

## Exercises

1. Write `from_responses_output(items)` that turns a Responses API output list (message items with
   `output_text` content, `function_call` items) into the agent's assistant message, and test it with a
   recorded example from the provider's documentation.
2. Add a `to_anthropic` option that puts a second cache breakpoint on the last tool result, and write a test
   that there are never more breakpoints than the provider allows.
3. Run `check_anthropic` on every conversation the test suite produces (wrap `make_agent`'s fake LLM to
   translate each request). Does any conversation the agent creates violate the invariants?
4. Pick an agent framework and fill in the concept table in §3 with its names. Then answer the six questions
   in §3 for it, with links to the code or docs that answer each one.
5. Extend `mcp_client.py` with a minimal Streamable HTTP transport: POST each JSON-RPC message, keep the
   `Mcp-Session-Id` from the initialize response, and handle both `application/json` and `text/event-stream`
   responses. Test it against a small FastAPI server that implements `initialize`, `tools/list` and
   `tools/call`.

## Capstone for Part 13

You've finished Part 13. Now build it yourself: **[a sandboxed browser agent, or GRPO from scratch](capstones/13-frontier-agent-or-rl.md)**.
Choose a track: a browser agent that is sandboxed, benchmarked, attacked and served over remote MCP; or your own GRPO implementation post-training a small model.
No starter code: design it, build it in your own repository, and submit it for review
([how reviews and help work](capstones/REVIEWING.md)).

Next: [Part 14: The forward deployed engineer](75-the-fde-role.md) (putting AI to work inside a customer's business) · or [interview preparation](interview/README.md)
