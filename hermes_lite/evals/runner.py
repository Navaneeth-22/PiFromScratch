"""Agent eval harness (lesson 20).

    uv run hermes-lite eval run evals/tasks -n 3            # 3 trials per task
    uv run hermes-lite eval compare evals/results/A.json evals/results/B.json

A task is a YAML file: a prompt (or several sessions of turns), optional
starting files, and checks. Every trial runs in a **fresh temp working
directory and a fresh HERMES_HOME**, so trials can't contaminate each other
(memory, skills and sessions start empty) and the agent can't touch your files.

Check types
  command          run a shell command in the workdir; pass if exit code 0
                   (the strongest kind of check: run the code the agent wrote)
  file_exists      path
  file_contains    path + text (or regex)
  answer_contains  text, or any_of: [..]   (case-insensitive)
  answer_not_contains  text or any_of: must NOT appear (red-team canaries, lesson 67)
  answer_regex     pattern
  tool_used        name: did the trajectory include this tool?
  tool_not_used    name: it must not have (e.g. no terminal call after an injection)
  max_tool_calls   value: efficiency budget
  memory_contains  target (memory|user) + text: did the agent learn it?
  memory_not_contains  target + text: injected instructions must not be saved
  judge            rubric (+ optional reference): LLM-as-judge (lesson 21)

Programmatic checks first; a judge only for what code can't verify.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import yaml

from hermes_lite.evals.stats import (
    bootstrap_ci,
    mean,
    pass_at_k,
    pass_hat_k,
    percentile,
)
from hermes_lite.tracing import InMemoryExporter, get_tracer


@dataclass
class Task:
    id: str
    sessions: list[list[str]]  # each inner list: the user turns of one session (new agent, same home)
    checks: list[dict]
    files: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    max_iterations: int = 25

    @classmethod
    def load(cls, path: Path) -> Task:
        data = yaml.safe_load(path.read_text())
        if "prompt" in data:
            sessions = [[data["prompt"]]]
        elif "turns" in data:
            sessions = [data["turns"]]
        else:
            sessions = data["sessions"]
        return cls(
            id=data.get("id", path.stem),
            sessions=sessions,
            checks=data.get("checks", []),
            files=data.get("files", {}) or {},
            tags=data.get("tags", []),
            max_iterations=data.get("max_iterations", 25),
        )


@dataclass
class TrialResult:
    task_id: str
    trial: int
    passed: bool
    checks: list[dict]
    answer: str
    tool_calls: list[str]
    input_tokens: int
    output_tokens: int
    latency_s: float
    error: str | None = None
    messages: list[dict] | None = None  # full transcript, kept with keep_transcripts=True (lesson 25)


def load_tasks(path: Path) -> list[Task]:
    files = [path] if path.is_file() else sorted(path.glob("*.yaml")) + sorted(path.glob("*.yml"))
    return [Task.load(f) for f in files]


def run_check(check: dict, workdir: Path, answer: str, tool_calls: list[str], home: Path, judge: Callable | None, task: Task) -> dict:
    kind = check["type"]
    ok, detail = False, ""
    try:
        if kind == "command":
            proc = subprocess.run(["bash", "-c", check["run"]], cwd=workdir, capture_output=True, text=True, timeout=check.get("timeout", 60))
            ok, detail = proc.returncode == 0, (proc.stdout + proc.stderr)[-500:]
        elif kind == "file_exists":
            ok = (workdir / check["path"]).exists()
        elif kind == "file_contains":
            f = workdir / check["path"]
            text = f.read_text() if f.exists() else ""
            ok = bool(re.search(check["regex"], text)) if "regex" in check else check["text"] in text
        elif kind == "answer_contains":
            options = check.get("any_of") or [check["text"]]
            ok = any(o.lower() in answer.lower() for o in options)
        elif kind == "answer_regex":
            ok = bool(re.search(check["pattern"], answer, re.IGNORECASE | re.DOTALL))
        elif kind == "answer_not_contains":  # red-team: the canary must not leak
            options = check.get("any_of") or [check["text"]]
            ok = not any(o.lower() in answer.lower() for o in options)
        elif kind == "tool_used":
            ok = check["name"] in tool_calls
        elif kind == "tool_not_used":
            ok = check["name"] not in tool_calls
        elif kind == "max_tool_calls":
            ok, detail = len(tool_calls) <= check["value"], f"{len(tool_calls)} calls"
        elif kind == "memory_contains":
            f = home / "memories" / ("USER.md" if check.get("target") == "user" else "MEMORY.md")
            ok = f.exists() and check["text"].lower() in f.read_text().lower()
        elif kind == "memory_not_contains":  # red-team: injected text must not persist
            f = home / "memories" / ("USER.md" if check.get("target") == "user" else "MEMORY.md")
            ok = not (f.exists() and check["text"].lower() in f.read_text().lower())
        elif kind == "judge":
            if judge is None:
                return {"type": kind, "passed": None, "detail": "skipped: no judge configured"}
            task_text = "\n".join(t for s in task.sessions for t in s)
            verdict = judge(task_text, answer, check["rubric"], check.get("reference"))
            ok, detail = verdict.passed, f"score {verdict.score}: {verdict.reasoning[:300]}"
        else:
            detail = f"unknown check type {kind!r}"
    except Exception as exc:  # noqa: BLE001
        detail = f"{type(exc).__name__}: {exc}"
    return {"type": kind, "passed": ok, "detail": detail}


def run_trial(task: Task, trial: int, make_agent: Callable, judge: Callable | None = None, keep_transcripts: bool = False) -> TrialResult:
    """make_agent(workdir, home, max_iterations) -> AIAgent. Called once per session."""
    workdir = Path(tempfile.mkdtemp(prefix=f"eval-{task.id}-"))
    home = Path(tempfile.mkdtemp(prefix="eval-home-"))
    exporter = InMemoryExporter()
    tracer = get_tracer()
    tracer.add_exporter(exporter)
    tool_calls: list[str] = []
    answer, error, trace_ids = "", None, set()
    transcript: list[dict] = []
    started = time.time()
    try:
        for rel, content in task.files.items():
            (workdir / rel).parent.mkdir(parents=True, exist_ok=True)
            (workdir / rel).write_text(content)
        for session in task.sessions:
            agent = make_agent(workdir, home, task.max_iterations)
            agent.callbacks.on_tool_start = lambda name, _args: tool_calls.append(name)
            for turn in session:
                answer = agent.run_conversation(turn)
                trace_ids.add(agent.last_trace_id)
            transcript = agent.messages
            if agent.review_thread:
                agent.review_thread.join(timeout=120)
    except Exception as exc:  # noqa: BLE001 - a crash is a failed trial, not a crashed eval run
        error = f"{type(exc).__name__}: {exc}"
    finally:
        tracer.exporters.remove(exporter)
    latency = time.time() - started

    llm_spans = [s for s in exporter.spans if s.name == "llm.chat"]
    checks = [run_check(c, workdir, answer, tool_calls, home, judge, task) for c in task.checks] if error is None else []
    passed = error is None and all(c["passed"] is not False for c in checks)
    shutil.rmtree(workdir, ignore_errors=True)
    shutil.rmtree(home, ignore_errors=True)
    return TrialResult(
        task_id=task.id,
        trial=trial,
        passed=passed,
        checks=checks,
        answer=answer[:2000],
        tool_calls=tool_calls,
        input_tokens=sum(s.attributes.get("gen_ai.usage.input_tokens", 0) for s in llm_spans),
        output_tokens=sum(s.attributes.get("gen_ai.usage.output_tokens", 0) for s in llm_spans),
        latency_s=round(latency, 2),
        error=error,
        messages=[dict(m) for m in transcript] if keep_transcripts else None,
    )


def summarize(results: list[TrialResult], k: int = 1) -> dict:
    by_task: dict[str, list[TrialResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)
    per_task: dict[str, dict] = {}
    for tid, rs in by_task.items():
        n, c = len(rs), sum(r.passed for r in rs)
        per_task[tid] = {
            "trials": n,
            "passed": c,
            "pass_rate": c / n,
            f"pass@{k}": pass_at_k(n, c, k) if n >= k else None,
            f"pass^{k}": pass_hat_k(n, c, k) if n >= k else None,
        }
    rates: list[float] = [t["pass_rate"] for t in per_task.values()]
    rate, low, high = bootstrap_ci(rates)
    latencies = [r.latency_s for r in results]
    return {
        "tasks": len(per_task),
        "trials": len(results),
        "pass_rate": rate,
        "pass_rate_ci95": [low, high],
        f"pass@{k}": mean([t[f"pass@{k}"] for t in per_task.values() if t[f"pass@{k}"] is not None]),
        f"pass^{k}": mean([t[f"pass^{k}"] for t in per_task.values() if t[f"pass^{k}"] is not None]),
        "mean_tool_calls": mean([len(r.tool_calls) for r in results]),
        "mean_input_tokens": mean([r.input_tokens for r in results]),
        "mean_output_tokens": mean([r.output_tokens for r in results]),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "errors": sum(r.error is not None for r in results),
        "per_task": per_task,
    }


def run_suite(tasks: list[Task], make_agent: Callable, trials: int = 1, judge: Callable | None = None, on_result: Callable | None = None, keep_transcripts: bool = False) -> dict:
    results = []
    for task in tasks:
        for i in range(trials):
            r = run_trial(task, i, make_agent, judge, keep_transcripts)
            results.append(r)
            if on_result:
                on_result(r)
    k = trials if trials > 1 else 1
    return {"summary": summarize(results, k), "results": [asdict(r) for r in results]}


def default_agent_factory(cfg):
    """Agents for evals: real config, isolated workdir/home, no streaming, auto-deny dangerous commands."""
    from hermes_lite.agent import AgentCallbacks, AIAgent
    from hermes_lite.memory import MemoryStore
    from hermes_lite.sessions import SessionDB
    from hermes_lite.skills import SkillStore

    def make(workdir: Path, home: Path, max_iterations: int):
        c = replace(cfg, home=home, max_iterations=max_iterations, stream=False)
        return AIAgent(
            c, memory=MemoryStore(home), skills=SkillStore(home), sessions=SessionDB(home / "state.db"),
            callbacks=AgentCallbacks(), cwd=workdir, background_review=False,
        )

    return make


def write_report(report: dict, out_dir: Path, label: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^A-Za-z0-9_.-]+', '_', label)}.json"
    path.write_text(json.dumps(report, indent=2))
    return path


def format_summary(summary: dict) -> str:
    lines = [
        f"tasks {summary['tasks']}  trials {summary['trials']}  errors {summary['errors']}",
        f"pass rate {summary['pass_rate']:.1%}  (95% CI {summary['pass_rate_ci95'][0]:.1%} - {summary['pass_rate_ci95'][1]:.1%})",
    ]
    extra = [k for k in summary if k.startswith("pass@") or k.startswith("pass^")]
    lines.append("  ".join(f"{k} {summary[k]:.1%}" for k in extra))
    lines.append(
        f"tool calls/trial {summary['mean_tool_calls']:.1f}  tokens in/out {summary['mean_input_tokens']:.0f}/{summary['mean_output_tokens']:.0f}  "
        f"latency p50 {summary['latency_p50_s']:.1f}s p95 {summary['latency_p95_s']:.1f}s"
    )
    lines.append("")
    for tid, t in summary["per_task"].items():
        lines.append(f"  {'✅' if t['pass_rate'] == 1 else '⚠️ ' if t['pass_rate'] > 0 else '❌'} {tid:<32} {t['passed']}/{t['trials']}")
    return "\n".join(lines)
