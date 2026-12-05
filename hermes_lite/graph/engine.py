"""A graph engine for agents and workflows, from scratch (lessons 62-67).

Lesson 3's agent is a loop. Lesson 46's workflows are fixed sequences. Real
systems need both at once: fixed steps *and* model-chosen branches, loops with
exits, steps that run in parallel and wait for each other, state that survives a
crash, and pauses for a human in the middle of a run. A **state graph** expresses
all of that with four ideas:

    nodes    functions  state -> update                    (the work)
    edges    which node runs next: fixed, conditional, or a join of several
    state    one dict; each key has a reducer that merges updates   (state.py)
    steps    Pregel / bulk-synchronous supersteps: every node scheduled for this
             step runs (in parallel), their updates merge, then the edges of the
             nodes that ran decide the next step. Repeat until nothing is scheduled.

On top of that: ``Send`` (dynamic fan-out, map-reduce), ``Command`` (a node that
updates state *and* picks the next node: handoffs), a checkpoint after every
superstep (``checkpoint.py``) with resume, time travel and forking, interrupts
(``interrupt_before``/``interrupt_after`` and ``interrupt()`` inside a node) for
human-in-the-loop, per-node retry policies, streaming, tracing and a Mermaid
diagram. The API deliberately mirrors LangGraph's (StateGraph, START, END,
add_conditional_edges, Send, Command, interrupt, thread_id), so what you learn
here transfers directly; the code is ~600 lines you can read in one sitting.

    uv run python -m hermes_lite.graph      # measured demos of every feature
"""

from __future__ import annotations

import contextvars
import inspect
import queue
import random
import re
import time
import uuid
from collections.abc import Callable, Generator, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from hermes_lite.graph.checkpoint import Checkpoint, Checkpointer, new_checkpoint_id
from hermes_lite.graph.state import Reducer, apply_writes, channels_from_schema
from hermes_lite.tracing import get_tracer

START = "__start__"
END = "__end__"
_UNSET: Any = object()


# ---- control objects nodes and routers can return ----------------------------------------------
@dataclass(frozen=True)
class Send:
    """Schedule ``node`` in the next superstep with ``arg`` as its input (instead of the whole state).
    Return a list of them from a router to fan out over items discovered at run time (map-reduce)."""

    node: str
    arg: Any


@dataclass
class Command:
    """Returned by a node: apply ``update`` AND go to ``goto`` (a node name, END, a Send, or a list).
    Passed to ``invoke`` instead of an input: ``Command(resume=value)`` answers a pending interrupt."""

    update: dict[str, Any] | None = None
    goto: Any = None
    resume: Any = _UNSET


class GraphInterrupt(Exception):
    """Raised by interrupt() to pause the run; the engine catches it and saves a checkpoint."""

    def __init__(self, value: Any) -> None:
        super().__init__(value)
        self.value = value


class GraphRecursionError(RuntimeError):
    """The run took more supersteps than recursion_limit: almost always a loop without a working exit."""


@dataclass
class RetryPolicy:
    """Retry a failing node with exponential backoff. Interrupts are never retried."""

    max_attempts: int = 3
    initial_interval: float = 0.5
    backoff: float = 2.0
    max_interval: float = 30.0
    jitter: bool = True
    retry_on: tuple[type[BaseException], ...] = (Exception,)
    sleep: Callable[[float], Any] = time.sleep

    def delay(self, attempt: int) -> float:
        d = min(self.max_interval, self.initial_interval * self.backoff ** attempt)
        return d * random.uniform(0.5, 1.0) if self.jitter else d


# ---- what a running node can reach: interrupt() and emit() -------------------------------------
@dataclass
class _TaskContext:
    task_id: str
    node: str
    resume: list[Any]
    emit: Callable[[str, Any], None] | None
    calls: int = 0


_TASK: contextvars.ContextVar[_TaskContext | None] = contextvars.ContextVar("graph_task", default=None)


def interrupt(value: Any) -> Any:
    """Pause the run here and surface ``value`` (a question, a draft to approve) to the caller.

    The first time, this raises and the run stops with a checkpoint. When the caller resumes with
    ``invoke(Command(resume=answer), config)``, the node runs again FROM THE START and this call returns
    ``answer``. So everything before interrupt() in a node runs twice: keep it side-effect free (or
    idempotent), and put side effects after the interrupt. Several interrupt() calls in one node are
    matched to answers by order."""
    ctx = _TASK.get()
    if ctx is None:
        raise RuntimeError("interrupt() can only be called inside a graph node")
    i = ctx.calls
    ctx.calls += 1
    if i < len(ctx.resume):
        return ctx.resume[i]
    raise GraphInterrupt(value)


def emit(event: Any) -> None:
    """Send a custom event (progress, partial tokens) to ``stream(..., mode="custom")`` consumers, live."""
    ctx = _TASK.get()
    if ctx is not None and ctx.emit is not None:
        ctx.emit(ctx.node, event)


# ---- the builder --------------------------------------------------------------------------------
@dataclass
class _Node:
    name: str
    fn: Callable[[Any], Any]
    retry: RetryPolicy | None = None
    destinations: tuple[str, ...] = ()  # where a Command from this node may go (for validation and drawing)


@dataclass
class _Branch:
    router: Callable[[Any], Any]
    path_map: dict[Any, str] | None


class StateGraph:
    """Build a graph, then ``compile()`` it. Nodes are functions ``state -> update dict | Command | None``."""

    def __init__(self, schema: type | Mapping[str, Reducer | None]) -> None:
        self.schema = schema
        self.channels = channels_from_schema(schema)
        self.nodes: dict[str, _Node] = {}
        self.edges: list[tuple[str, str]] = []
        self.joins: list[tuple[tuple[str, ...], str]] = []
        self.branches: dict[str, list[_Branch]] = {}

    def add_node(self, name: str | Callable, fn: Callable | CompiledGraph | None = None, *,
                 retry: RetryPolicy | None = None, destinations: tuple[str, ...] = ()) -> StateGraph:
        if callable(name) and fn is None:
            fn, name = name, name.__name__
        if not isinstance(name, str) or fn is None:
            raise TypeError("add_node(name, fn) or add_node(fn)")
        if name in (START, END) or name in self.nodes:
            raise ValueError(f"node name {name!r} is reserved or already used")
        run = _subgraph_node(fn, self.channels) if isinstance(fn, CompiledGraph) else fn
        self.nodes[name] = _Node(name, run, retry, tuple(destinations))
        return self

    def add_edge(self, source: str | list[str] | tuple[str, ...], target: str) -> StateGraph:
        """A fixed edge. With a list of sources, ``target`` waits until ALL of them have finished (a join)."""
        if isinstance(source, (list, tuple)):
            if len(source) == 1:
                source = source[0]
            else:
                self.joins.append((tuple(source), target))
                return self
        self.edges.append((source, target))
        return self

    def add_conditional_edges(self, source: str, router: Callable[[Any], Any],
                              path_map: Mapping[Any, str] | list[str] | None = None) -> StateGraph:
        """After ``source`` runs, ``router(state)`` returns a node name, END, a Send, or a list of them.
        ``path_map`` maps router outputs to node names and documents the possible paths; include the nodes that
        Sends target. Without it, the engine assumes the router may go anywhere."""
        pm = {p: p for p in path_map} if isinstance(path_map, list) else (dict(path_map) if path_map else None)
        self.branches.setdefault(source, []).append(_Branch(router, pm))
        return self

    def set_entry_point(self, node: str) -> StateGraph:
        return self.add_edge(START, node)

    def set_finish_point(self, node: str) -> StateGraph:
        return self.add_edge(node, END)

    def compile(self, checkpointer: Checkpointer | None = None, interrupt_before: tuple[str, ...] | list[str] = (),
                interrupt_after: tuple[str, ...] | list[str] = (), name: str = "graph", max_workers: int = 8) -> CompiledGraph:
        if (interrupt_before or interrupt_after) and checkpointer is None:
            raise ValueError("interrupts need a checkpointer: the run has to be saved to be resumed")
        self._validate(set(interrupt_before) | set(interrupt_after))
        return CompiledGraph(self, checkpointer, tuple(interrupt_before), tuple(interrupt_after), name, max_workers)

    # ---- validation: catch wiring mistakes at build time, not at 3 a.m. -------------------------
    def _successors(self, node: str) -> set[str]:
        out = {t for s, t in self.edges if s == node}
        out |= {t for srcs, t in self.joins if node in srcs}
        for b in self.branches.get(node, []):
            out |= set(b.path_map.values()) if b.path_map else set(self.nodes) | {END}  # unknown: could go anywhere
        if node in self.nodes:
            out |= set(self.nodes[node].destinations)
        return out

    def _validate(self, interrupt_nodes: set[str]) -> None:
        known = set(self.nodes) | {START, END}
        refs = [(s, t) for s, t in self.edges] + [(s, t) for srcs, t in self.joins for s in srcs]
        refs += [(s, t) for s, bs in self.branches.items() for b in bs for t in (b.path_map or {}).values()]
        refs += [(n.name, d) for n in self.nodes.values() for d in n.destinations]
        for s, t in refs:
            for x in (s, t):
                if x not in known:
                    raise ValueError(f"edge {s!r} -> {t!r} refers to unknown node {x!r}")
        for s in self.branches:
            if s not in known or s == END:
                raise ValueError(f"conditional edges from unknown node {s!r}")
        if any(t == START for _, t in refs) or any(s == END for s, _ in refs):
            raise ValueError("START can't be a target and END can't be a source")
        for n in interrupt_nodes:
            if n not in self.nodes:
                raise ValueError(f"interrupt on unknown node {n!r}")
        if not self._successors(START):
            raise ValueError("no entry point: add_edge(START, <node>) or add_conditional_edges(START, ...)")
        reachable, frontier = set(), [START]
        while frontier:
            n = frontier.pop()
            for t in self._successors(n):
                if t not in reachable:
                    reachable.add(t)
                    frontier.append(t)
        unreachable = set(self.nodes) - reachable
        if unreachable:
            raise ValueError(f"unreachable nodes: {sorted(unreachable)}. Add an edge or a branch path to them; a node reached only "
                             f"by Command(goto=...) must be listed in its sender's destinations=(...)")
        # Termination: from every node there must be SOME path to END (or to a node with no way out, which ends
        # its branch). A cycle with no exit at all is a guaranteed infinite loop; reject it now.
        for n in self.nodes:
            seen, stack, ok = {n}, [n], False
            while stack and not ok:
                cur = stack.pop()
                succ = self._successors(cur)
                if END in succ or not succ:
                    ok = True
                for t in succ - seen:
                    seen.add(t)
                    stack.append(t)
            if not ok:
                raise ValueError(f"node {n!r} can never reach END: every path from it loops forever")


def _subgraph_node(sub: CompiledGraph, parent_channels: Mapping[str, Reducer | None]) -> Callable[[dict], dict]:
    """Run a compiled graph as one node. It sees the keys both schemas share and returns only what it CHANGED
    (for list keys, only the items it appended), so the parent's reducers don't duplicate history."""

    def run(state: dict[str, Any]) -> dict[str, Any]:
        sub_in = {k: v for k, v in state.items() if k in sub.channels}
        out = sub.invoke(sub_in, _ephemeral=True)
        if "__interrupt__" in out:
            raise RuntimeError("an interrupt inside a subgraph node needs the subgraph to be a separate thread")
        delta: dict[str, Any] = {}
        for k, v in out.items():
            if k not in parent_channels or k not in sub.channels:
                continue
            before = sub_in.get(k, _UNSET)
            if parent_channels[k] is not None and isinstance(v, list) and isinstance(before, list) and v[:len(before)] == before:
                if len(v) > len(before):
                    delta[k] = v[len(before):]
            elif before is _UNSET or v != before:
                delta[k] = v
        return delta

    run.__name__ = f"subgraph_{sub.name}"
    return run


# ---- the compiled, runnable graph ---------------------------------------------------------------
@dataclass
class StateSnapshot:
    values: dict[str, Any]
    next: tuple[str, ...]
    step: int
    config: dict[str, Any]
    parent_config: dict[str, Any] | None
    metadata: dict[str, Any]
    interrupts: list[dict[str, Any]] = field(default_factory=list)
    tasks: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _Outcome:
    task: dict[str, Any]
    update: dict[str, Any] | None = None
    gotos: list[Any] = field(default_factory=list)
    interrupt: Any = _UNSET
    error: BaseException | None = None
    attempts: int = 1
    seconds: float = 0.0


class CompiledGraph:
    def __init__(self, g: StateGraph, checkpointer: Checkpointer | None, interrupt_before: tuple[str, ...],
                 interrupt_after: tuple[str, ...], name: str, max_workers: int) -> None:
        self.builder = g
        self.channels = g.channels
        self.nodes = dict(g.nodes)
        self.edges: dict[str, list[str]] = {}
        for s, t in g.edges:
            self.edges.setdefault(s, []).append(t)
        self.joins = list(g.joins)
        self.branches = {k: list(v) for k, v in g.branches.items()}
        self.checkpointer = checkpointer
        self.interrupt_before, self.interrupt_after = interrupt_before, interrupt_after
        self.name, self.max_workers = name, max_workers

    # ---- public API -------------------------------------------------------------------------------
    def invoke(self, input: Any, config: dict[str, Any] | None = None, *, _ephemeral: bool = False) -> dict[str, Any]:
        """Run to completion (or to an interrupt). Returns the final state; when paused, it also holds
        ``"__interrupt__"``: a list of {"task_id", "node", "value"}."""
        values: dict[str, Any] = {}
        interrupts: list[dict[str, Any]] = []
        with get_tracer().span("graph.run", graph=self.name, thread_id=(config or {}).get("thread_id")) as span:
            for mode, payload in self._run(input, config, ephemeral=_ephemeral):
                if mode == "values":
                    values = payload
                elif mode == "interrupt":
                    interrupts = payload
            span.set(interrupted=bool(interrupts))
        return {**values, "__interrupt__": interrupts} if interrupts else values

    def stream(self, input: Any, config: dict[str, Any] | None = None,
               mode: str | list[str] = "updates") -> Iterator[Any]:
        """Yield events as the run progresses.

        modes: "values" (the whole state after each superstep), "updates" ({node: update} per node),
        "custom" (whatever nodes emit(), live), "debug" (tasks, results, checkpoints). With a list of modes,
        yields (mode, payload) tuples. A pause appears in "updates" as {"__interrupt__": [...]}."""
        modes = [mode] if isinstance(mode, str) else list(mode)
        for m, payload in self._run(input, config):
            if m == "interrupt":
                m, payload = "updates", {"__interrupt__": payload}
            if m in modes:
                yield payload if isinstance(mode, str) else (m, payload)

    def get_state(self, config: dict[str, Any]) -> StateSnapshot:
        cp = self._load(config)
        if cp is None:
            raise KeyError(f"no checkpoint for thread {config.get('thread_id')!r}")
        return self._snapshot(cp)

    def get_state_history(self, config: dict[str, Any]) -> list[StateSnapshot]:
        """Every checkpoint of the thread, newest first: the audit trail, and the menu for time travel."""
        assert self.checkpointer is not None, "no checkpointer"
        return [self._snapshot(cp) for cp in self.checkpointer.list(config["thread_id"])]

    def update_state(self, config: dict[str, Any], values: dict[str, Any], as_node: str | None = None) -> dict[str, Any]:
        """Edit the state of a paused or finished run (a human fixes a draft, an operator corrects a field).

        Writes go through the reducers as if ``as_node`` (or an operator) had returned them, into a NEW checkpoint
        whose parent is the one edited: history is never rewritten. With ``as_node``, the next tasks are recomputed
        as if that node had just run. Returns the config of the new checkpoint; resume with invoke(None, it)."""
        cp = self._load(config)
        if cp is None:
            raise KeyError("no checkpoint to update")
        writer = as_node or "update_state"
        state = apply_writes(cp.state, [(writer, values)], self.channels)
        joins = {k: list(v) for k, v in cp.joins.items()}
        if as_node is not None:
            if as_node not in self.nodes and as_node != START:
                raise ValueError(f"unknown node {as_node!r}")
            next_tasks = self._next_tasks([(as_node, [])], state, joins, cp.step + 1)
            interrupts, resume, skip = [], {}, False
        else:
            next_tasks, interrupts, resume, skip = cp.next_tasks, cp.interrupts, cp.resume, cp.skip_interrupt_before
        new = Checkpoint(cp.thread_id, new_checkpoint_id(cp.step + 1), cp.id, cp.step + 1, state, next_tasks, {}, joins,
                         interrupts, resume, skip, {"source": "update", "writes": {writer: values}})
        assert self.checkpointer is not None
        self.checkpointer.put(new)
        return {"thread_id": cp.thread_id, "checkpoint_id": new.id}

    # ---- the superstep loop -----------------------------------------------------------------------
    def _load(self, config: dict[str, Any] | None) -> Checkpoint | None:
        if self.checkpointer is None or not config or "thread_id" not in config:
            return None
        return self.checkpointer.get(config["thread_id"], config.get("checkpoint_id"))

    def _run(self, input: Any, config: dict[str, Any] | None, ephemeral: bool = False) -> Iterator[tuple[str, Any]]:
        config = dict(config or {})
        saver = None if ephemeral else self.checkpointer
        if saver is not None and "thread_id" not in config:
            raise ValueError("this graph has a checkpointer: pass config={'thread_id': '...'}")
        limit = int(config.get("recursion_limit", 25))
        thread_id = str(config.get("thread_id", uuid.uuid4().hex))
        cp = self._load(config) if saver is not None else None
        command = input if isinstance(input, Command) else None

        if input is None or command is not None:  # continue a saved run
            if cp is None:
                raise ValueError("nothing to resume: no checkpoint for this thread")
            state, tasks, step = dict(cp.state), list(cp.next_tasks), cp.step
            pending, joins = dict(cp.pending_writes), {k: list(v) for k, v in cp.joins.items()}
            resume = {k: list(v) for k, v in cp.resume.items()}
            skip_before, parent = cp.skip_interrupt_before, cp.id
            if command is not None:
                if command.resume is not _UNSET:
                    self._assign_resume(cp, command.resume, resume)
                if command.update:
                    state = apply_writes(state, [("resume", command.update)], self.channels)
                if command.goto is not None:
                    tasks = self._tasks_for([], _as_list(command.goto), step)
        else:  # a new input: a fresh run on this thread, keeping the thread's state (e.g. chat history)
            base = dict(cp.state) if cp else {}
            if not isinstance(input, Mapping):
                raise TypeError(f"input must be a dict of state keys, got {type(input).__name__}")
            state = apply_writes(base, [("input", dict(input))], self.channels)
            step = (cp.step + 1) if cp else -1
            pending, joins, resume, skip_before = {}, {}, {}, False
            tasks = self._next_tasks([(START, [])], state, joins, step + 1)
            parent = self._save(saver, thread_id, cp.id if cp else None, step, state, tasks, joins=joins,
                                metadata={"source": "input", "writes": {"input": dict(input)}})
            yield "debug", {"type": "checkpoint", "step": step, "id": parent, "next": [t["node"] for t in tasks]}

        steps_run = 0
        yield "values", state
        while tasks:
            if steps_run >= limit:
                raise GraphRecursionError(
                    f"{self.name}: {limit} supersteps without reaching END (recursion_limit). Usually a loop whose "
                    f"exit condition never becomes true: add a counter to the state and route to END on it.")
            if not skip_before and any(t["node"] in self.interrupt_before for t in tasks):
                parent = self._save(saver, thread_id, parent, step, state, tasks, pending, joins, [], resume, True,
                                    {"source": "interrupt_before"})
                yield "interrupt", [{"task_id": t["id"], "node": t["node"], "value": None, "when": "before"}
                                    for t in tasks if t["node"] in self.interrupt_before]
                return
            skip_before = False
            outcomes = yield from self._execute(tasks, state, pending, resume, step + 1)
            failed = [o for o in outcomes if o.error is not None]
            paused = [o for o in outcomes if o.interrupt is not _UNSET]
            for o in outcomes:
                if o.update is not None and o.task["id"] not in pending:
                    pending[o.task["id"]] = o.update
            if failed or paused:
                # Keep what the successful tasks wrote so a resume doesn't redo them, then stop.
                interrupts = [{"task_id": o.task["id"], "node": o.task["node"], "value": o.interrupt} for o in paused]
                parent = self._save(saver, thread_id, parent, step, state, tasks, pending, joins, interrupts, resume, False,
                                    {"source": "error" if failed else "interrupt"})
                if failed:
                    raise failed[0].error  # type: ignore[misc]
                if saver is None:
                    raise RuntimeError("interrupt() needs a checkpointer to save the run (compile(checkpointer=...))")
                yield "interrupt", interrupts
                return
            writes = [(f'{t["node"]}', pending[t["id"]]) for t in tasks if t["id"] in pending]
            state = apply_writes(state, writes, self.channels)
            ran = [(t["node"], next((o.gotos for o in outcomes if o.task["id"] == t["id"]), [])) for t in tasks]
            step += 1
            steps_run += 1
            tasks = self._next_tasks(ran, state, joins, step + 1)
            pending, resume = {}, {}
            parent = self._save(saver, thread_id, parent, step, state, tasks, joins=joins,
                                metadata={"source": "loop", "writes": {n: u for n, u in writes}})
            yield "updates", {n: u for n, u in writes}
            yield "values", state
            yield "debug", {"type": "checkpoint", "step": step, "id": parent, "next": [t["node"] for t in tasks]}
            after = sorted({n for n, _ in ran if n in self.interrupt_after})
            if after and tasks:
                yield "interrupt", [{"task_id": None, "node": n, "value": None, "when": "after"} for n in after]
                return

    def _assign_resume(self, cp: Checkpoint, value: Any, resume: dict[str, list[Any]]) -> None:
        pending = cp.interrupts
        if not pending:
            if cp.skip_interrupt_before:
                return  # resuming past interrupt_before: there's no question to answer
            raise ValueError("Command(resume=...) but the run isn't waiting on an interrupt")
        if len(pending) == 1:
            resume.setdefault(pending[0]["task_id"], []).append(value)
            return
        if not isinstance(value, Mapping) or not set(value) <= {i["task_id"] for i in pending}:
            raise ValueError(f"{len(pending)} interrupts are pending: resume with {{task_id: answer}} for "
                             f"{[i['task_id'] for i in pending]}")
        for tid, v in value.items():
            resume.setdefault(tid, []).append(v)

    def _execute(self, tasks: list[dict[str, Any]], state: dict[str, Any], pending: dict[str, Any],
                 resume: dict[str, list[Any]], step: int) -> Generator[tuple[str, Any], None, list[_Outcome]]:
        """Run one superstep's tasks in parallel. Yields live custom events; returns the outcomes."""
        todo = [t for t in tasks if t["id"] not in pending]  # done before a crash/interrupt: don't redo
        events: queue.Queue[tuple[str, Any]] = queue.Queue()

        def emit_fn(node: str, ev: Any) -> None:
            events.put(("custom", {"node": node, "event": ev}))

        outcomes: list[_Outcome] = []
        with get_tracer().span("graph.step", graph=self.name, step=step, tasks=len(todo)):
            for t in todo:
                yield "debug", {"type": "task", "step": step, "id": t["id"], "node": t["node"]}
            if todo:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(todo))) as pool:
                    futures: list[Future[_Outcome]] = []
                    for t in todo:
                        ctx = contextvars.copy_context()
                        futures.append(pool.submit(ctx.run, self._run_task, t, state, resume.get(t["id"], []), emit_fn))
                    while not all(f.done() for f in futures) or not events.empty():
                        try:
                            yield events.get(timeout=0.005)
                        except queue.Empty:
                            pass
                    outcomes = [f.result() for f in futures]
        for o in outcomes:
            yield "debug", {"type": "task_result", "step": step, "id": o.task["id"], "node": o.task["node"],
                            "update": o.update, "error": repr(o.error) if o.error else None,
                            "interrupted": o.interrupt is not _UNSET, "attempts": o.attempts, "seconds": round(o.seconds, 4)}
        return outcomes

    def _run_task(self, task: dict[str, Any], state: dict[str, Any], answers: list[Any],
                  emit_fn: Callable[[str, Any], None]) -> _Outcome:
        node = self.nodes[task["node"]]
        arg = task["input"] if task.get("send") else dict(state)  # a shallow copy: nodes return updates, never mutate
        policy = node.retry
        attempts = policy.max_attempts if policy else 1
        started = time.perf_counter()
        for attempt in range(attempts):
            token = _TASK.set(_TaskContext(task["id"], node.name, list(answers), emit_fn))
            try:
                with get_tracer().span(f"graph.node.{node.name}", task_id=task["id"], attempt=attempt + 1):
                    result = node.fn(arg)
                update, gotos = _normalise(node.name, result)
                return _Outcome(task, update, gotos, attempts=attempt + 1, seconds=time.perf_counter() - started)
            except GraphInterrupt as gi:
                return _Outcome(task, interrupt=gi.value, attempts=attempt + 1, seconds=time.perf_counter() - started)
            except Exception as exc:  # noqa: BLE001 - recorded, retried or re-raised by the loop
                if policy and attempt < attempts - 1 and isinstance(exc, policy.retry_on):
                    policy.sleep(policy.delay(attempt))
                    continue
                return _Outcome(task, error=exc, attempts=attempt + 1, seconds=time.perf_counter() - started)
            finally:
                _TASK.reset(token)
        raise AssertionError("unreachable")

    def _next_tasks(self, ran: list[tuple[str, list[Any]]], state: dict[str, Any], joins: dict[str, list[str]],
                    step: int) -> list[dict[str, Any]]:
        """Which tasks run in the next superstep, from the nodes that just ran (in task order)."""
        targets: list[Any] = []
        for _, gotos in ran:
            targets += gotos
        seen: set[str] = set()
        for node, _ in ran:
            if node in seen:
                continue  # a node fanned out with Send ran several times: evaluate its edges once
            seen.add(node)
            targets += self.edges.get(node, [])
            for b in self.branches.get(node, []):
                for r in _as_list(b.router(state)):
                    if b.path_map is not None and not isinstance(r, Send):
                        if r not in b.path_map:
                            raise ValueError(f"router after {node!r} returned {r!r}, not in its path_map {list(b.path_map)}")
                        r = b.path_map[r]
                    targets.append(r)
            for sources, dst in self.joins:
                if node in sources:
                    key = f"{'+'.join(sources)}->{dst}"
                    done = set(joins.get(key, [])) | {node}
                    if done >= set(sources):
                        targets.append(dst)
                        joins.pop(key, None)
                    else:
                        joins[key] = sorted(done)
        return self._tasks_for([], targets, step)

    def _tasks_for(self, tasks: list[dict[str, Any]], targets: list[Any], step: int) -> list[dict[str, Any]]:
        names: list[str] = []
        sends: list[Send] = []
        for t in targets:
            if isinstance(t, Send):
                if t.node not in self.nodes:
                    raise ValueError(f"Send to unknown node {t.node!r}")
                sends.append(t)
            elif t == END or t is None:
                continue
            elif t not in self.nodes:
                raise ValueError(f"next node {t!r} doesn't exist")
            elif t not in names:
                names.append(t)
        out = [{"id": f"{step}:{n}", "node": n, "input": None, "send": False} for n in names]
        out += [{"id": f"{step}:{s.node}:send{i}", "node": s.node, "input": s.arg, "send": True} for i, s in enumerate(sends)]
        return tasks + out

    def _save(self, saver: Checkpointer | None, thread_id: str, parent: str | None, step: int, state: dict[str, Any],
              tasks: list[dict[str, Any]], pending: dict[str, Any] | None = None, joins: dict[str, list[str]] | None = None,
              interrupts: list[dict[str, Any]] | None = None, resume: dict[str, list[Any]] | None = None,
              skip_before: bool = False, metadata: dict[str, Any] | None = None) -> str:
        cid = new_checkpoint_id(step)
        if saver is not None:
            saver.put(Checkpoint(thread_id, cid, parent, step, state, tasks, dict(pending or {}), dict(joins or {}),
                                 list(interrupts or []), dict(resume or {}), skip_before, dict(metadata or {})))
        return cid

    def _snapshot(self, cp: Checkpoint) -> StateSnapshot:
        return StateSnapshot(
            values=cp.state, next=tuple(t["node"] for t in cp.next_tasks if t["id"] not in cp.pending_writes),
            step=cp.step, config={"thread_id": cp.thread_id, "checkpoint_id": cp.id},
            parent_config={"thread_id": cp.thread_id, "checkpoint_id": cp.parent_id} if cp.parent_id else None,
            metadata=cp.metadata, interrupts=cp.interrupts, tasks=cp.next_tasks)

    # ---- drawing ----------------------------------------------------------------------------------
    def to_mermaid(self) -> str:
        """A Mermaid flowchart: solid arrows are fixed edges, dashed arrows are conditional or Command paths,
        "all" marks a join. Paste it into any Markdown viewer that renders Mermaid."""

        def nid(n: str) -> str:
            return {"__start__": "START", "__end__": "END"}.get(n, re.sub(r"\W", "_", n))

        lines = ["flowchart TD", "  START([start])", "  END([end])"]
        lines += [f"  {nid(n)}[{n}]" for n in self.nodes]
        for s, ts in self.edges.items():
            lines += [f"  {nid(s)} --> {nid(t)}" for t in ts]
        for sources, dst in self.joins:
            lines += [f"  {nid(s)} -->|all| {nid(dst)}" for s in sources]
        for s, bs in self.branches.items():
            for b in bs:
                if b.path_map:
                    lines += [f"  {nid(s)} -.->|{'end' if k == END else k}| {nid(t)}" for k, t in b.path_map.items()]
                else:
                    lines.append(f"  {nid(s)} -.->|router| ANY{{any node}}")
        for n in self.nodes.values():
            lines += [f"  {nid(n.name)} -.->|goto| {nid(d)}" for d in n.destinations]
        return "\n".join(lines)


def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _normalise(node: str, result: Any) -> tuple[dict[str, Any], list[Any]]:
    if result is None:
        return {}, []
    if isinstance(result, Command):
        return dict(result.update or {}), _as_list(result.goto)
    if isinstance(result, Mapping):
        return dict(result), []
    if inspect.isawaitable(result):
        raise TypeError(f"node {node!r} is async; this engine runs sync nodes (call asyncio.run inside, or see lesson 67)")
    raise TypeError(f"node {node!r} returned {type(result).__name__}; return a dict of state updates, a Command or None")
