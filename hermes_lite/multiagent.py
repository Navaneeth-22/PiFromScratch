"""Multi-agent systems: handoffs, supervisors, critics and shared state (lesson 47).

Lesson 11's ``delegate_task`` is one multi-agent pattern (orchestrator and
workers with separate contexts). This module adds the others you'll meet in
production frameworks and in interviews:

* **Handoffs** (``Team``): several specialised agents share one conversation;
  the active agent can call ``transfer_to_<name>`` to pass control. The
  pattern behind triage -> billing -> technical support flows.
* **Agents as tools / supervisor** (``agent_as_tool``): a supervisor calls
  workers like tools; each worker runs in a fresh context on a brief and
  returns only its answer. Independent calls run in parallel.
* **Writer and critic**: lesson 46's evaluator-optimizer with two agents.
* **Shared state** (``Blackboard``): agents read and write named entries with
  versions, so a stale write is rejected instead of silently overwriting.

and the guard rails every one of them needs: a turn budget, a handoff budget,
ping-pong detection, and a trace of who did what.

    uv run python -m hermes_lite.multiagent      # measured demos
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable


# ---- tools --------------------------------------------------------------------------------------
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON schema for the arguments object
    fn: Callable[..., str]
    parallel_safe: bool = False  # may run at the same time as other parallel-safe calls in one reply

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def simple_tool(name: str, description: str, fn: Callable[..., str], **params: str) -> Tool:
    """A tool whose arguments are all strings: simple_tool("refund", "...", fn, order_id="the order")."""
    schema = {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in params.items()},
              "required": list(params)}
    return Tool(name, description, schema, fn)


# ---- agents and the handoff runtime -------------------------------------------------------------
@dataclass
class Agent:
    name: str
    instructions: str
    tools: list[Tool] = field(default_factory=list)
    handoffs: list[str] = field(default_factory=list)  # names of agents this one may transfer to


@dataclass
class Event:
    agent: str
    kind: str  # model | tool | handoff | final | stopped
    detail: str


@dataclass
class TeamResult:
    final: str
    agent: str  # who gave the final answer
    events: list[Event]
    handoffs: list[tuple[str, str]]
    model_calls: int
    stopped: str | None = None  # why the run was cut short, if it was

    def path(self) -> list[str]:
        """The sequence of agents that held control."""
        names = [self.handoffs[0][0]] if self.handoffs else [self.agent]
        return names + [b for _, b in self.handoffs]


HANDOFF_PREFIX = "transfer_to_"


def _handoff_tool(target: str, description: str) -> dict:
    return {"type": "function", "function": {
        "name": HANDOFF_PREFIX + target,
        "description": f"Hand the conversation to the {target} agent. {description}",
        "parameters": {"type": "object", "properties": {
            "reason": {"type": "string", "description": "why, and what they need to know"}}, "required": ["reason"]}}}


class Team:
    """Agents that pass one conversation between them with handoff tools.

    context="full": the receiving agent sees the whole conversation so far (the default, and usually
    right). context="brief": it sees only the user's original request plus the handoff reason, which
    is cheaper but loses whatever the reason left out (measured in the lesson).
    """

    def __init__(self, model: Any, agents: list[Agent], max_turns: int = 12, max_handoffs: int = 4,
                 context: str = "full", max_workers: int = 4) -> None:
        self.model, self.max_turns, self.max_handoffs, self.context = model, max_turns, max_handoffs, context
        self.max_workers = max_workers
        self.agents = {a.name: a for a in agents}
        for a in agents:
            for h in a.handoffs:
                if h not in self.agents:
                    raise ValueError(f"{a.name} hands off to unknown agent {h!r}")

    def _system(self, agent: Agent) -> str:
        roster = ", ".join(agent.handoffs) or "nobody"
        return (f"You are the {agent.name} agent. {agent.instructions}\n"
                f"You can hand the conversation to: {roster}. Hand off only when the request is outside your job.")

    def _tool_defs(self, agent: Agent) -> list[dict]:
        defs = [t.schema() for t in agent.tools]
        defs += [_handoff_tool(h, self.agents[h].instructions[:120]) for h in agent.handoffs]
        return defs

    def run(self, start: str, user_message: str) -> TeamResult:
        active = self.agents[start]
        history: list[dict] = [{"role": "user", "content": user_message}]
        events: list[Event] = []
        handoffs: list[tuple[str, str]] = []
        calls = 0
        for _ in range(self.max_turns):
            messages = [{"role": "system", "content": self._system(active)}, *history]
            completion = self.model.complete(messages, tools=self._tool_defs(active))
            calls += 1
            events.append(Event(active.name, "model", (completion.content or "")[:200] or
                                ", ".join(tc["function"]["name"] for tc in completion.tool_calls)))
            history.append(completion.to_message())
            if not completion.tool_calls:
                events.append(Event(active.name, "final", completion.content))
                return TeamResult(completion.content, active.name, events, handoffs, calls)

            target: str | None = None
            prefetched = self._prefetch(active, completion.tool_calls)
            for tc in completion.tool_calls:
                name = tc["function"]["name"]
                args = _args(tc)
                if target is not None:  # every call needs a result, even ones skipped by a handoff
                    history.append(_result(tc, "Skipped: the conversation was handed off."))
                    continue
                if name.startswith(HANDOFF_PREFIX):
                    wanted = name[len(HANDOFF_PREFIX):]
                    if wanted not in active.handoffs:
                        history.append(_result(tc, f"Error: you cannot hand off to {wanted}."))
                        continue
                    target = wanted
                    history.append(_result(tc, f"Transferred to {wanted}."))
                    handoffs.append((active.name, wanted))
                    events.append(Event(active.name, "handoff", f"-> {wanted}: {args.get('reason', '')}"))
                else:
                    out = prefetched.pop(tc["id"]) if tc["id"] in prefetched else self._run_tool(active, name, args)
                    events.append(Event(active.name, "tool", f"{name}({json.dumps(args)}) -> {out[:120]}"))
                    history.append(_result(tc, out))

            if target is not None:
                stop = self._check_handoffs(handoffs)
                if stop:
                    events.append(Event(active.name, "stopped", stop))
                    return TeamResult("", active.name, events, handoffs, calls, stopped=stop)
                if self.context == "brief":
                    reason = next(e.detail for e in reversed(events) if e.kind == "handoff")
                    history = [{"role": "user", "content": f"{user_message}\n\n[Handoff note from {active.name}: {reason}]"}]
                active = self.agents[target]
        stop = f"turn budget ({self.max_turns} model calls) exhausted"
        events.append(Event(active.name, "stopped", stop))
        return TeamResult("", active.name, events, handoffs, calls, stopped=stop)

    def _check_handoffs(self, handoffs: list[tuple[str, str]]) -> str | None:
        if len(handoffs) > self.max_handoffs:
            return f"handoff budget ({self.max_handoffs}) exhausted"
        # Ping-pong: the same two agents passing control back and forth, A->B, B->A, A->B.
        if len(handoffs) >= 3:
            (a1, b1), (a2, b2), (a3, b3) = handoffs[-3:]
            if a1 == b2 == a3 and b1 == a2 == b3:
                return f"ping-pong between {a1} and {b1}"
        return None

    def _prefetch(self, agent: Agent, tool_calls: list[dict]) -> dict[str, str]:
        """Run a reply's parallel-safe tool calls concurrently, before the in-order loop records them.
        Only when there are several and no handoff in the same reply (a handoff would skip them)."""
        if any(tc["function"]["name"].startswith(HANDOFF_PREFIX) for tc in tool_calls):
            return {}
        safe = [tc for tc in tool_calls
                if (t := next((x for x in agent.tools if x.name == tc["function"]["name"]), None)) and t.parallel_safe]
        if len(safe) < 2:
            return {}
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(safe))) as pool:
            outs = pool.map(lambda tc: self._run_tool(agent, tc["function"]["name"], _args(tc)), safe)
            return {tc["id"]: out for tc, out in zip(safe, outs, strict=True)}

    def _run_tool(self, agent: Agent, name: str, args: dict) -> str:
        tool = next((t for t in agent.tools if t.name == name), None)
        if tool is None:
            return f"Error: {agent.name} has no tool {name!r}."
        try:
            return str(tool.fn(**args))
        except Exception as exc:  # noqa: BLE001 - a tool error is a result the model can react to
            return f"Error: {type(exc).__name__}: {exc}"


def _args(tc: dict) -> dict:
    try:
        parsed = json.loads(tc["function"].get("arguments") or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _result(tc: dict, content: str) -> dict:
    return {"role": "tool", "tool_call_id": tc["id"], "content": content}


# ---- supervisor: agents as tools ----------------------------------------------------------------
def run_single(model: Any, agent: Agent, task: str, max_turns: int = 8) -> TeamResult:
    """Run one agent alone on a task, in a fresh context."""
    return Team(model, [agent], max_turns=max_turns).run(agent.name, task)


def agent_as_tool(model: Any, agent: Agent, description: str, max_turns: int = 8) -> Tool:
    """Wrap an agent as a tool: the caller writes a brief, the agent works in its own context and
    returns only its final answer. Its tokens stay out of the caller's history (lesson 11's idea)."""

    def call(brief: str) -> str:
        res = run_single(model, agent, brief, max_turns=max_turns)
        return res.final if not res.stopped else f"Error: {agent.name} stopped: {res.stopped}"

    schema = {"type": "object", "properties": {"brief": {"type": "string", "description": "a complete, self-contained task"}},
              "required": ["brief"]}
    return Tool(f"ask_{agent.name}", description, schema, call, parallel_safe=True)


def supervisor(model: Any, lead: Agent, max_turns: int = 8, max_workers: int = 4) -> Team:
    """A supervisor is just a Team of one coordinating agent whose tools are other agents
    (`agent_as_tool`). When it asks several workers in one reply, Team runs them in parallel."""
    return Team(model, [lead], max_turns=max_turns, max_workers=max_workers)


# ---- shared state ---------------------------------------------------------------------------------
class StaleWrite(Exception):
    pass


@dataclass
class Entry:
    value: str
    author: str
    version: int


class Blackboard:
    """Named entries that several agents read and write. A write must say which version it read
    (optimistic concurrency): if someone else wrote in between, the write is refused, and the agent
    re-reads and merges instead of silently erasing the other agent's work."""

    def __init__(self) -> None:
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Lock()
        self.log: list[tuple[str, str, int]] = []  # (key, author, version)

    def read(self, key: str) -> Entry | None:
        with self._lock:
            return self._entries.get(key)

    def write(self, key: str, value: str, author: str, expected_version: int) -> int:
        with self._lock:
            current = self._entries.get(key)
            have = current.version if current else 0
            if have != expected_version:
                raise StaleWrite(f"{author} read v{expected_version} of {key!r}, but it is now v{have} "
                                 f"(written by {current.author if current else '?'})")
            self._entries[key] = Entry(value, author, have + 1)
            self.log.append((key, author, have + 1))
            return have + 1

    def render(self) -> str:
        """The board as text, to put in an agent's prompt."""
        with self._lock:
            return "\n".join(f"[{k} v{e.version} by {e.author}] {e.value}" for k, e in sorted(self._entries.items()))


# ---- the "telephone game": what summaries lose between agents ------------------------------------
def extractive_summary(text: str, budget_words: int) -> str:
    """Keep the leading sentences that fit in a word budget: a stand-in for a model summarising a
    handoff under a length limit. Like a real summary, whatever doesn't fit is gone."""
    out, used = [], 0
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        n = len(sentence.split())
        if used + n > budget_words:
            continue  # skip what doesn't fit; keep trying shorter sentences
        out.append(sentence)
        used += n
    return " ".join(out)


# ---- demo -----------------------------------------------------------------------------------------
def _demo() -> None:  # pragma: no cover
    import random
    import time

    from hermes_lite.fakes import FunctionModel, system_text, tool_call

    print("== handoffs: triage -> billing")
    refunds: list[str] = []

    def support_model(messages, tools):
        sys, last = system_text(messages), messages[-1]
        if sys.startswith("You are the triage agent"):
            return {"tool_calls": [tool_call("transfer_to_billing", reason="customer wants a refund for order 1042")]}
        if sys.startswith("You are the billing agent"):
            if last["role"] == "tool" and last["content"].startswith("Refund issued"):
                return "Done: your refund for order 1042 is on its way (3-5 business days)."
            return {"tool_calls": [tool_call("refund", order_id="1042")]}
        return "?"

    def refund(order_id: str) -> str:
        refunds.append(order_id)
        return f"Refund issued for {order_id}"

    triage = Agent("triage", "Work out what the customer needs and route them.", handoffs=["billing", "tech"])
    billing = Agent("billing", "Handle refunds and invoices.", tools=[simple_tool(
        "refund", "Refund an order", refund, order_id="order number")], handoffs=["triage"])
    tech = Agent("tech", "Fix technical problems.", handoffs=["triage"])
    model = FunctionModel(support_model)
    res = Team(model, [triage, billing, tech]).run("triage", "I was charged twice for order 1042, please refund one.")
    for e in res.events:
        print(f"  [{e.agent:>7}] {e.kind:<8} {e.detail}")
    print(f"  path {res.path()}, model calls {res.model_calls}, refunds {refunds}")

    print("== ping-pong guard: two agents that each think the other should answer")
    bounce = FunctionModel(lambda m, t: {"tool_calls": [tool_call(
        "transfer_to_" + ("sales" if system_text(m).startswith("You are the support") else "support"), reason="not mine")]})
    res = Team(bounce, [Agent("support", "Support.", handoffs=["sales"]), Agent("sales", "Sales.", handoffs=["support"])]).run(
        "support", "Can I get a discount on a broken item?")
    print(f"  stopped: {res.stopped!r} after {res.model_calls} model calls, path {res.path()}")

    print("== supervisor with 3 research workers (0.2 s per model call)")

    def research_model(messages, tools):
        sys, last = system_text(messages), messages[-1]
        if sys.startswith("You are the lead agent"):
            if last["role"] == "tool":
                if sum(1 for m in messages if m["role"] == "tool") >= 3:
                    return "Summary: " + " | ".join(m["content"] for m in messages if m["role"] == "tool")
                return "(waiting)"
            return {"tool_calls": [tool_call(f"ask_{w}", brief=f"Research {w} for the report on vector databases.")
                                   for w in ("pricing", "benchmarks", "security")]}
        topic = sys.split("You are the ")[1].split(" agent")[0]
        return f"{topic}: three findings with sources."

    workers = [Agent(w, f"Research {w}.") for w in ("pricing", "benchmarks", "security")]
    for label, parallel_on in (("parallel", True), ("sequential", False)):
        m = FunctionModel(research_model, delay=0.2)
        lead = Agent("lead", "Plan the research and combine the findings.",
                     tools=[agent_as_tool(m, w, f"Ask the {w.name} researcher") for w in workers])
        if not parallel_on:
            for t in lead.tools:
                t.parallel_safe = False
        sup = supervisor(m, lead)
        t0 = time.perf_counter()
        r = sup.run("lead", "Write a short report comparing vector databases.")
        print(f"  {label:<10} {time.perf_counter() - t0:.2f}s, model calls {m.calls}, tokens ~{m.tokens:,}: {r.final[:60]}...")

    print("== telephone game: 12 facts relayed by agents that each add 3 findings, with a 60-word handoff note")
    names = ["budget", "deadline", "owner", "region", "SLA", "vendor", "risk", "scope", "users", "latency", "cost", "audit"]
    facts = [f"Fact {i}: the {w} value is {i * 7}." for i, w in enumerate(names, 1)]
    rng = random.Random(1)
    for hops in (1, 2, 3, 4):
        kept_total = 0
        for _ in range(500):
            kept = rng.sample(facts, len(facts))
            for h in range(hops):
                own = [f"Note {h}.{j}: agent {h} found item {j}." for j in range(3)] if h else []
                rng.shuffle(kept)
                text = extractive_summary(" ".join(own + kept), 60)  # an agent leads with its own work
                kept = re.split(r"(?<=[.!?])\s+", text)
            kept_total += sum(f in kept for f in facts)
        print(f"  after {hops} handoff(s): {kept_total / 500:.1f} of 12 original facts survive")
    print("  shared transcript or blackboard: 12 of 12 (nothing is re-summarised)")

    print("== the same research as ONE agent with three plain search tools")
    def one_agent(messages, tools):
        if messages[-1]["role"] == "tool":
            return "Summary: " + " | ".join(m["content"] for m in messages if m["role"] == "tool")
        return {"tool_calls": [tool_call(f"search_{w}", query="vector databases") for w in ("pricing", "benchmarks", "security")]}
    m = FunctionModel(one_agent, delay=0.2)
    solo = Agent("solo", "Research and summarise.", tools=[
        Tool(f"search_{w}", f"Search {w}", {"type": "object", "properties": {"query": {"type": "string"}}},
             lambda query, w=w: f"{w}: three findings with sources.", parallel_safe=True) for w in ("pricing", "benchmarks", "security")])
    t0 = time.perf_counter()
    r = run_single(m, solo, "Write a short report comparing vector databases.")
    print(f"  single agent {time.perf_counter() - t0:.2f}s, model calls {m.calls}, tokens ~{m.tokens:,}")

    print("== error compounding: a pipeline of k agents, each right 95% of the time")
    for k in (1, 3, 5, 8):
        plain = sum(all(rng.random() < 0.95 for _ in range(k)) for _ in range(20_000)) / 20_000
        checked = 0
        for _ in range(20_000):
            ok = True
            for _ in range(k):
                right = rng.random() < 0.95
                if not right and rng.random() < 0.9:  # a critic catches 90% of errors; the step is redone once
                    right = rng.random() < 0.95
                ok = ok and right
            checked += ok
        print(f"  k={k}: no checks {plain:.3f}   critic + one redo per step {checked / 20_000:.3f}")


if __name__ == "__main__":  # pragma: no cover
    _demo()
