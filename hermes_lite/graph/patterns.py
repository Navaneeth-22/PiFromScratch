"""Agent architectures as graphs (lesson 59), built on the engine.

Every pattern here is a function that returns a compiled graph, so you can
draw it (``to_mermaid()``), stream it, checkpoint it and interrupt it like any
other graph. They talk to "a model" through one method,
``complete(messages, tools=None) -> Completion`` (``ResilientLLM`` or the
scripted ``FunctionModel`` from fakes.py), and to work through plain callables.

    react_agent       the agent loop as two nodes and a branch, with step limits, loop detection,
                      a wrap-up node and optional human approval of risky tools
    plan_execute      plan once, execute steps, replan only when something surprising happens
    reflection        generate -> critique -> revise until approved or out of rounds
    routed            classify, then hand off to a specialist
    map_reduce        split into items discovered at run time, process them in parallel (Send), combine
    supervisor        a coordinating model picks which worker acts next (Command), until done
    handoffs          agents that pass the conversation to each other (Command), no coordinator
    deep_research     plan -> human approves -> parallel research with retries -> write -> critique loop
"""

from __future__ import annotations

import json
import operator
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, TypedDict

from hermes_lite.graph.checkpoint import Checkpointer
from hermes_lite.graph.engine import END, START, Command, CompiledGraph, RetryPolicy, Send, StateGraph, emit, interrupt
from hermes_lite.graph.state import add_messages
from hermes_lite.multiagent import Tool
from hermes_lite.structured import extract_json


# ---- helpers ------------------------------------------------------------------------------------
def ask(model: Any, system: str, user: str) -> str:
    return model.complete([{"role": "system", "content": system}, {"role": "user", "content": user}]).content or ""


def ask_json(model: Any, system: str, user: str, default: dict[str, Any]) -> dict[str, Any]:
    """One model call that must return a JSON object; falls back to ``default`` rather than crashing the graph.
    (Production code would repair with lesson 14's validate-and-retry loop.)"""
    raw = ask(model, system + "\nReply with a single JSON object only.", user)
    try:
        data = json.loads(extract_json(raw))
        return data if isinstance(data, dict) else default
    except (ValueError, json.JSONDecodeError):
        return default


def _mid() -> str:
    return uuid.uuid4().hex[:12]


def repeated_tool_call(messages: Sequence[dict[str, Any]], limit: int) -> str | None:
    """Loop detection: the latest tool call (name + arguments), if the agent has now made it ``limit`` times.
    The same failing call over and over is the most common way agents burn budget without progress."""
    calls = [f'{tc["function"]["name"]}({tc["function"]["arguments"]})'
             for m in messages if m.get("role") == "assistant" for tc in m.get("tool_calls") or []]
    if calls and calls.count(calls[-1]) >= limit:
        return calls[-1]
    return None


# ---- 1. ReAct ------------------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[dict], add_messages]
    steps: Annotated[int, operator.add]
    final: str
    stop_reason: str


def react_agent(model: Any, tools: list[Tool], system: str = "You are a helpful agent. Use tools when they help.",
                max_steps: int = 8, repeat_limit: int = 3, approve: Sequence[str] = (),
                checkpointer: Checkpointer | None = None) -> CompiledGraph:
    """Lesson 3's loop as a graph:  agent --(tool calls?)--> tools --> agent ... --> END.

    Three exits besides "the model answered": the step budget, loop detection (the same call ``repeat_limit``
    times) and, for tools named in ``approve``, a human saying no (interrupt; needs a checkpointer). The first
    two route to ``wrap_up``, which asks for the best answer without tools instead of stopping silently."""
    by_name = {t.name: t for t in tools}
    schemas = [t.schema() for t in tools]

    def agent(s: AgentState) -> dict[str, Any]:
        c = model.complete([{"role": "system", "content": system}, *s["messages"]], tools=schemas or None)
        msg = {**c.to_message(), "id": _mid()}
        out: dict[str, Any] = {"messages": [msg], "steps": 1}
        if not c.tool_calls:
            out.update(final=c.content or "", stop_reason="answered")
        return out

    def run_one(tc: dict[str, Any]) -> dict[str, Any]:
        name = tc["function"]["name"]
        try:
            args = json.loads(tc["function"]["arguments"] or "{}")
        except json.JSONDecodeError as exc:
            return {"role": "tool", "tool_call_id": tc["id"], "id": _mid(), "content": f'{{"error": "bad JSON arguments: {exc}"}}'}
        tool = by_name.get(name)
        if tool is None:
            content = json.dumps({"error": f"unknown tool {name}"})
        else:
            try:
                content = str(tool.fn(**args))
            except Exception as exc:  # noqa: BLE001 - errors are results the model can react to (lesson 3)
                content = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        return {"role": "tool", "tool_call_id": tc["id"], "id": _mid(), "content": content}

    def tools_node(s: AgentState) -> dict[str, Any]:
        calls = s["messages"][-1].get("tool_calls") or []
        # Human approval FIRST, before any side effect: the node re-runs from the top when resumed.
        denied: dict[str, str] = {}
        for tc in calls:
            if tc["function"]["name"] in approve:
                answer = interrupt({"tool": tc["function"]["name"], "arguments": tc["function"]["arguments"]})
                if not (answer is True or (isinstance(answer, dict) and answer.get("approved"))):
                    denied[tc["id"]] = (answer or {}).get("note", "") if isinstance(answer, dict) else ""
        runnable = [tc for tc in calls if tc["id"] not in denied]
        parallel = len(runnable) > 1 and all(by_name.get(tc["function"]["name"], Tool("", "", {}, str)).parallel_safe for tc in runnable)
        if parallel:
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = dict(zip([tc["id"] for tc in runnable], pool.map(run_one, runnable), strict=True))
        else:
            results = {tc["id"]: run_one(tc) for tc in runnable}
        out = []
        for tc in calls:  # results in the order the model asked for them
            if tc["id"] in denied:
                out.append({"role": "tool", "tool_call_id": tc["id"], "id": _mid(),
                            "content": json.dumps({"error": f"a human declined this call. {denied[tc['id']]}".strip()})})
            else:
                out.append(results[tc["id"]])
        return {"messages": out}

    def wrap_up(s: AgentState) -> dict[str, Any]:
        reason = "step budget used up" if s.get("steps", 0) >= max_steps else "the same tool call keeps repeating"
        note = {"role": "user", "content": f"[Stop: {reason}. Don't call tools. Give your best answer and say what's missing.]"}
        c = model.complete([{"role": "system", "content": system}, *s["messages"], note])
        return {"messages": [note, {**c.to_message(), "id": _mid()}], "final": c.content or "",
                "stop_reason": "max_steps" if s.get("steps", 0) >= max_steps else "loop_detected"}

    def route(s: AgentState) -> str:
        if not s["messages"][-1].get("tool_calls"):
            return "done"
        if s.get("steps", 0) >= max_steps or repeated_tool_call(s["messages"], repeat_limit):
            return "wrap_up"
        return "tools"

    g = StateGraph(AgentState)
    g.add_node("agent", agent)
    g.add_node("tools", tools_node)
    g.add_node("wrap_up", wrap_up)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "wrap_up": "wrap_up", "done": END})
    g.add_edge("tools", "agent")
    g.add_edge("wrap_up", END)
    return g.compile(checkpointer=checkpointer, name="react")


# ---- 2. plan and execute -------------------------------------------------------------------------
class PlanState(TypedDict):
    task: str
    plan: list[str]
    done: Annotated[list[dict], operator.add]
    replans: Annotated[int, operator.add]
    answer: str


def plan_execute(model: Any, execute: Callable[[str, list[dict]], str], max_steps: int = 8,
                 max_replans: int = 2, replan_every_step: bool = False) -> CompiledGraph:
    """planner -> executor (one step at a time) -> ... -> replanner -> END.

    By default the replanner runs only when the plan is used up or a step FAILED (its result starts with "ERROR").
    ``replan_every_step=True`` is the textbook version: a review after every step, which roughly doubles the model
    calls for the same result when steps usually succeed (the lesson measures it)."""

    def planner(s: PlanState) -> dict[str, Any]:
        data = ask_json(model, "You plan tasks. Return {\"steps\": [short imperative steps]}.", s["task"], {"steps": [s["task"]]})
        steps = [str(x) for x in data.get("steps") or [s["task"]]][:max_steps]
        return {"plan": steps}

    def executor(s: PlanState) -> dict[str, Any]:
        step, rest = s["plan"][0], s["plan"][1:]
        try:
            result = execute(step, s.get("done", []))
        except Exception as exc:  # noqa: BLE001 - a failed step is information for the replanner
            result = f"ERROR: {type(exc).__name__}: {exc}"
        emit({"step": step, "ok": not result.startswith("ERROR")})
        return {"plan": rest, "done": [{"step": step, "result": result}]}

    def replanner(s: PlanState) -> dict[str, Any]:
        history = "\n".join(f"- {d['step']}: {d['result']}" for d in s.get("done", []))
        data = ask_json(model, "You review progress. Return {\"action\": \"finish\", \"answer\": ...} or "
                               "{\"action\": \"continue\"} to keep the current plan, or "
                               "{\"action\": \"replan\", \"steps\": [...]} if it must change.",
                        f"Task: {s['task']}\nDone so far:\n{history}\nRemaining plan: {s.get('plan', [])}",
                        {"action": "finish", "answer": history})
        if data.get("action") == "continue" and s.get("plan"):
            return {}
        if data.get("action") == "replan" and s.get("replans", 0) < max_replans and len(s.get("done", [])) < max_steps:
            return {"plan": [str(x) for x in data.get("steps") or []][:max_steps], "replans": 1}
        return {"answer": str(data.get("answer") or history), "plan": []}

    def after_execute(s: PlanState) -> str:
        last = s["done"][-1]["result"]
        if replan_every_step or last.startswith("ERROR") or not s.get("plan") or len(s["done"]) >= max_steps:
            return "replanner"
        return "executor"

    def after_replan(s: PlanState) -> str:
        return "executor" if s.get("plan") and not s.get("answer") else "done"

    g = StateGraph(PlanState)
    g.add_node("planner", planner)
    g.add_node("executor", executor)
    g.add_node("replanner", replanner)
    g.add_edge(START, "planner")
    g.add_edge("planner", "executor")
    g.add_conditional_edges("executor", after_execute, ["executor", "replanner"])
    g.add_conditional_edges("replanner", after_replan, {"executor": "executor", "done": END})
    return g.compile(name="plan_execute")


# ---- 3. reflection (evaluator-optimizer) ----------------------------------------------------------
class ReflectState(TypedDict):
    task: str
    draft: str
    feedback: str
    approved: bool
    rounds: Annotated[int, operator.add]


def reflection(generate: Callable[[str, str, str], str], critique: Callable[[str, str], tuple[bool, str]],
               max_rounds: int = 3) -> CompiledGraph:
    """generate(task, previous_draft, feedback) -> draft;  critique(task, draft) -> (approved, feedback)."""

    def gen(s: ReflectState) -> dict[str, Any]:
        return {"draft": generate(s["task"], s.get("draft", ""), s.get("feedback", "")), "rounds": 1}

    def crit(s: ReflectState) -> dict[str, Any]:
        ok, fb = critique(s["task"], s["draft"])
        return {"approved": ok, "feedback": fb}

    g = StateGraph(ReflectState)
    g.add_node("generate", gen)
    g.add_node("critique", crit)
    g.add_edge(START, "generate")
    g.add_edge("generate", "critique")
    g.add_conditional_edges("critique", lambda s: END if s["approved"] or s["rounds"] >= max_rounds else "generate",
                            ["generate", END])
    return g.compile(name="reflection")


# ---- 4. routing -----------------------------------------------------------------------------------
class RouteState(TypedDict):
    query: str
    route: str
    answer: str


def routed(classify: Callable[[str], str], handlers: dict[str, Callable[[str], str]], default: str) -> CompiledGraph:
    if default not in handlers:
        raise ValueError("the default route must be one of the handlers")

    def classifier(s: RouteState) -> dict[str, Any]:
        label = classify(s["query"])
        return {"route": label if label in handlers else default}

    g = StateGraph(RouteState)
    g.add_node("classify", classifier)
    for name, fn in handlers.items():
        g.add_node(name, lambda s, fn=fn: {"answer": fn(s["query"])})
        g.add_edge(name, END)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", lambda s: s["route"], list(handlers))
    return g.compile(name="routed")


# ---- 5. map-reduce (orchestrator-workers) ----------------------------------------------------------
class MapState(TypedDict):
    task: str
    items: list[str]
    results: Annotated[list[dict], operator.add]
    answer: str


def map_reduce(split: Callable[[str], list[str]], work: Callable[[str], str],
               combine: Callable[[str, list[str]], str], max_items: int = 20,
               retry: RetryPolicy | None = None) -> CompiledGraph:
    """split -> Send one ``work`` task per item (all run in ONE superstep, in parallel) -> combine.

    The number of workers is decided at run time by ``split``; the cap matters (an LLM planner can return 200
    items). Results carry their index, so the combine order never depends on which worker finished first."""

    def splitter(s: MapState) -> dict[str, Any]:
        return {"items": list(split(s["task"]))[:max_items]}

    def fan_out(s: MapState) -> Any:
        if not s["items"]:
            return "combine"
        return [Send("work", {"i": i, "item": it}) for i, it in enumerate(s["items"])]

    def worker(arg: dict[str, Any]) -> dict[str, Any]:
        return {"results": [{"i": arg["i"], "item": arg["item"], "result": work(arg["item"])}]}

    def combiner(s: MapState) -> dict[str, Any]:
        ordered = [r["result"] for r in sorted(s.get("results", []), key=lambda r: r["i"])]
        return {"answer": combine(s["task"], ordered)}

    g = StateGraph(MapState)
    g.add_node("split", splitter)
    g.add_node("work", worker, retry=retry)
    g.add_node("combine", combiner)
    g.add_edge(START, "split")
    g.add_conditional_edges("split", fan_out, ["work", "combine"])  # list Send targets too: for validation and drawing
    g.add_edge("work", "combine")
    g.add_edge("combine", END)
    return g.compile(name="map_reduce")


# ---- 6. supervisor ----------------------------------------------------------------------------------
class TeamState(TypedDict):
    task: str
    notes: Annotated[list[dict], operator.add]
    turns: Annotated[int, operator.add]
    answer: str


def supervisor(model: Any, workers: dict[str, tuple[str, Callable[[str, list[dict]], str]]],
               max_turns: int = 6) -> CompiledGraph:
    """A coordinating model chooses the next worker (or FINISH) after every worker turn.

    workers: {name: (description, fn(instruction, notes) -> output)}. The supervisor returns
    Command(goto=worker); each worker reports back with a fixed edge. The coordinator's context grows with every
    note: cap turns, and summarise notes in real systems (lesson 47 on information loss)."""
    roster = "\n".join(f"- {n}: {d}" for n, (d, _) in workers.items())

    def boss(s: TeamState) -> Command:
        if s.get("turns", 0) >= max_turns:
            return Command(update={"answer": _summarise(s)}, goto=END)
        notes = "\n".join(f"[{n['worker']}] {n['output']}" for n in s.get("notes", [])) or "(none yet)"
        data = ask_json(model, f"You coordinate workers:\n{roster}\nReturn {{\"next\": worker or \"FINISH\", "
                               "\"instruction\": what they should do, \"answer\": final answer when FINISH}.",
                        f"Task: {s['task']}\nNotes so far:\n{notes}", {"next": "FINISH"})
        nxt = data.get("next")
        if nxt not in workers:
            return Command(update={"answer": str(data.get("answer") or _summarise(s))}, goto=END)
        return Command(update={"notes": [{"worker": "supervisor", "output": f"-> {nxt}: {data.get('instruction', '')}"}]},
                       goto=Send(nxt, {"instruction": str(data.get("instruction") or s["task"]), "notes": s.get("notes", [])}))

    g = StateGraph(TeamState)
    g.add_node("supervisor", boss, destinations=(*workers, END))
    for name, (_, fn) in workers.items():
        def run(arg: dict[str, Any], name: str = name, fn: Callable = fn) -> dict[str, Any]:
            return {"notes": [{"worker": name, "output": fn(arg["instruction"], arg["notes"])}], "turns": 1}
        g.add_node(name, run)
        g.add_edge(name, "supervisor")
    g.add_edge(START, "supervisor")
    return g.compile(name="supervisor")


def _summarise(s: TeamState) -> str:
    return "\n".join(n["output"] for n in s.get("notes", []) if n["worker"] != "supervisor")


# ---- 7. handoffs (swarm) ----------------------------------------------------------------------------
class HandoffState(TypedDict):
    messages: Annotated[list[dict], add_messages]
    active: str
    hops: Annotated[int, operator.add]


def handoffs(agents: dict[str, Callable[[list[dict]], tuple[str, str | None]]], entry: str,
             max_hops: int = 5) -> CompiledGraph:
    """Each agent sees the conversation and returns (reply, next_agent_or_None). A handoff is Command(goto=next):
    no coordinator, the conversation moves. ``max_hops`` stops two agents bouncing a user between them forever."""
    names = tuple(agents)

    def make(name: str, fn: Callable[[list[dict]], tuple[str, str | None]]) -> Callable[[HandoffState], Command]:
        def node(s: HandoffState) -> Command:
            reply, nxt = fn(s["messages"])
            update = {"messages": [{"role": "assistant", "name": name, "content": reply, "id": _mid()}], "active": name, "hops": 1}
            if nxt and nxt in agents and nxt != name and s.get("hops", 0) + 1 < max_hops:
                return Command(update=update, goto=nxt)
            return Command(update=update, goto=END)
        return node

    g = StateGraph(HandoffState)
    for name, fn in agents.items():
        g.add_node(name, make(name, fn), destinations=(*(n for n in names if n != name), END))
    g.add_edge(START, entry)
    return g.compile(name="handoffs")


# ---- 8. deep research (lesson 60's case study) --------------------------------------------------------
class ResearchState(TypedDict):
    question: str
    sub_questions: list[str]
    findings: Annotated[list[dict], operator.add]
    draft: str
    feedback: str
    revisions: Annotated[int, operator.add]
    report: str


def deep_research(model: Any, search: Callable[[str], list[str]], checkpointer: Checkpointer | None = None,
                  max_questions: int = 4, max_revisions: int = 2, human_review: bool = True,
                  retry: RetryPolicy | None = None) -> CompiledGraph:
    """plan -> (human approves or edits the plan) -> research each sub-question in parallel -> write -> critique
    -> (revise | finalize). Combines every Part 10 idea: Send fan-out, a reducer for parallel findings, a retry
    policy on the flaky step, an interrupt for the human, a bounded revision loop and checkpoints throughout."""

    def plan(s: ResearchState) -> dict[str, Any]:
        data = ask_json(model, "Split the research question into focused sub-questions. Return {\"questions\": [...]}.",
                        s["question"], {"questions": [s["question"]]})
        return {"sub_questions": [str(q) for q in data.get("questions") or [s["question"]]][:max_questions]}

    def review_plan(s: ResearchState) -> dict[str, Any]:
        answer = interrupt({"question": s["question"], "plan": s["sub_questions"]})
        if isinstance(answer, dict) and answer.get("questions"):
            return {"sub_questions": [str(q) for q in answer["questions"]][:max_questions]}
        return {}

    def fan_out(s: ResearchState) -> list[Send]:
        return [Send("research", {"i": i, "q": q}) for i, q in enumerate(s["sub_questions"])]

    def research(arg: dict[str, Any]) -> dict[str, Any]:
        sources = search(arg["q"])
        emit({"researched": arg["q"], "sources": len(sources)})
        summary = ask(model, "Summarise what these sources say about the question, citing them as [1], [2]...",
                      f"Question: {arg['q']}\nSources:\n" + "\n".join(f"[{j + 1}] {x}" for j, x in enumerate(sources)))
        return {"findings": [{"i": arg["i"], "question": arg["q"], "summary": summary, "sources": sources}]}

    def write(s: ResearchState) -> dict[str, Any]:
        notes = "\n\n".join(f"## {f['question']}\n{f['summary']}" for f in sorted(s["findings"], key=lambda f: f["i"]))
        fb = f"\nReviewer feedback to address: {s['feedback']}" if s.get("feedback") else ""
        return {"draft": ask(model, "Write a concise, cited report from the research notes.",
                             f"Question: {s['question']}\nNotes:\n{notes}{fb}"), "revisions": 1}

    def critique(s: ResearchState) -> dict[str, Any]:
        data = ask_json(model, "Review the report for unsupported claims and gaps. Return {\"ok\": bool, \"feedback\": str}.",
                        s["draft"], {"ok": True, "feedback": ""})
        return {"feedback": "" if data.get("ok") else str(data.get("feedback", ""))}

    def finalize(s: ResearchState) -> dict[str, Any]:
        return {"report": s["draft"]}

    g = StateGraph(ResearchState)
    g.add_node("plan", plan)
    g.add_node("research", research, retry=retry or RetryPolicy(max_attempts=3, initial_interval=0.0, jitter=False))
    g.add_node("write", write)
    g.add_node("critique", critique)
    g.add_node("finalize", finalize)
    g.add_edge(START, "plan")
    if human_review:
        g.add_node("review_plan", review_plan)
        g.add_edge("plan", "review_plan")
        g.add_conditional_edges("review_plan", fan_out, ["research"])
    else:
        g.add_conditional_edges("plan", fan_out, ["research"])
    g.add_edge("research", "write")
    g.add_edge("write", "critique")
    g.add_conditional_edges("critique", lambda s: "finalize" if not s["feedback"] or s["revisions"] > max_revisions else "write",
                            ["write", "finalize"])
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer, name="deep_research")
