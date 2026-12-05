"""The terminal interface.

    hermes-lite                     interactive chat
    hermes-lite -q "do something"   one-shot: run one task and exit
    hermes-lite -c                  continue the most recent session
    hermes-lite -r <session-id>     resume a specific session

Inside the chat, type /help for commands. Every installed skill is also a
command: "/python-project-setup make a CLI called todo" loads that skill and
hands the rest of the line to the agent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from pathlib import Path

from hermes_lite.agent import DEFAULT_TOOLSETS, AgentCallbacks, AIAgent
from hermes_lite.config import load_config
from hermes_lite.memory import MemoryStore
from hermes_lite.sessions import SessionDB
from hermes_lite.skills import SkillError, SkillStore
from hermes_lite.tools.registry import registry
from hermes_lite.tracing import JSONLExporter, get_tracer, load_spans, render_trace

DIM, CYAN, YELLOW, GREEN, RED, BOLD, RESET = "\033[2m", "\033[36m", "\033[33m", "\033[32m", "\033[31m", "\033[1m", "\033[0m"
TOOL_ICONS = {
    "terminal": "💻", "read_file": "📖", "write_file": "✍️ ", "patch": "🩹", "search_files": "🔎",
    "memory": "🧠", "skill_view": "📚", "skills_list": "📚", "skill_manage": "🛠 ", "session_search": "🕰 ",
    "delegate_task": "🤝",
}
HELP = """Commands:
  /new              start a fresh session (re-reads memory and skills)
  /memory           show what the agent remembers
  /skills           list installed skills
  /sessions         list recent sessions
  /resume <id>      continue a past session
  /tools            list the agent's tools
  /trace            show the trace of the last turn (model calls, tools, tokens, timings)
  /help             this help
  /quit             exit (Ctrl+D works too)
  /<skill> [task]   load a skill and run a task with it
Ctrl+C interrupts the agent mid-turn."""


def summarize_result(result: str) -> tuple[str, bool]:
    """A one-line preview of a tool result, and whether it was an error."""
    from hermes_lite.security import unwrap

    result = unwrap(result)
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        if data.get("error"):
            return str(data["error"]).splitlines()[0], True
        if data.get("success") is False:
            return "failed", True
        if "output" in data:  # terminal
            first = (str(data["output"]).strip().splitlines() or [""])[0]
            return f"exit {data.get('exit_code')} · {first}", data.get("exit_code") not in (0, None)
        if "message" in data:
            return str(data["message"]), False
        if "results" in data:
            return f"{len(data['results'])} result(s)", False
    if isinstance(data, list):
        return f"{len(data)} item(s)", False
    lines = result.strip().splitlines()
    return (f"{lines[0]}  (+{len(lines) - 1} lines)" if len(lines) > 1 else (lines[0] if lines else "(empty)")), False


class Display:
    """Turns agent callbacks into terminal output."""

    def __init__(self) -> None:
        self.lock = threading.Lock()  # the background review prints from another thread
        self.in_reasoning = False
        self.wrote_text = False

    def text(self, delta: str) -> None:
        with self.lock:
            if self.in_reasoning:
                sys.stdout.write(RESET + "\n")
                self.in_reasoning = False
            sys.stdout.write(delta)
            sys.stdout.flush()
            self.wrote_text = True

    def reasoning(self, delta: str) -> None:
        with self.lock:
            if not self.in_reasoning:
                sys.stdout.write(DIM + "💭 ")
                self.in_reasoning = True
            sys.stdout.write(delta)
            sys.stdout.flush()

    def tool_start(self, name: str, args: str) -> None:
        with self.lock:
            if self.in_reasoning:
                sys.stdout.write(RESET + "\n")
                self.in_reasoning = False
            if self.wrote_text:
                sys.stdout.write("\n")
                self.wrote_text = False
            try:
                parsed = json.loads(args or "{}")
            except json.JSONDecodeError:
                parsed = {}
            summary = next((str(parsed[k]) for k in ("command", "path", "query", "name", "pattern") if k in parsed), "")
            if name == "delegate_task":
                summary = f"{len(parsed.get('tasks', []))} task(s)"
            summary = summary.replace("\n", " ")[:100]
            print(f"  {CYAN}┊ {TOOL_ICONS.get(name, '⚡')} {name}{RESET} {summary}", flush=True)

    def tool_end(self, name: str, args: str, result: str) -> None:
        preview, is_error = summarize_result(result)
        with self.lock:
            print(f"  {RED if is_error else DIM}┊   ↳ {preview[:110]}{RESET}", flush=True)

    def notice(self, message: str) -> None:
        with self.lock:
            print(f"\n{YELLOW}{message}{RESET}", flush=True)

    def approve(self, command: str, reason: str) -> bool:
        with self.lock:
            print(f"\n{RED}{BOLD}⚠  Dangerous command{RESET} ({reason}):\n    {command}")
            try:
                return input("Run it? [y/N] ").strip().lower() in ("y", "yes")
            except EOFError:
                return False


def make_callbacks(display: Display) -> AgentCallbacks:
    return AgentCallbacks(
        on_text=display.text,
        on_reasoning=display.reasoning,
        on_tool_start=display.tool_start,
        on_tool_end=display.tool_end,
        on_notice=display.notice,
        approve=display.approve,
    )


def run_turn(agent: AIAgent, display: Display, message: str) -> None:
    display.wrote_text = False
    try:
        agent.run_conversation(message)
        print(RESET)
    except KeyboardInterrupt:
        agent.repair_history()
        print(f"\n{YELLOW}⏹  Interrupted. Your next message continues the same session.{RESET}")
    except Exception as exc:  # noqa: BLE001 - show provider errors without killing the REPL
        agent.repair_history()
        print(f"\n{RED}Error: {type(exc).__name__}: {exc}{RESET}")


def expand_skill_command(agent: AIAgent, line: str) -> str | None:
    """'/skill-name rest of message' -> the skill's text + the message. None if not a skill."""
    name, _, rest = line[1:].partition(" ")
    if agent.skills is None:
        return None
    try:
        body = agent.skills.view(name)
    except SkillError:
        return None
    task = rest.strip() or "Ask me what I need help with, using this skill."
    return f'[The user invoked the "{name}" skill. Follow it.]\n\n{body}\n\n---\nTask: {task}'


def interactive(agent: AIAgent, sessions: SessionDB, display: Display, make_agent) -> AIAgent:
    try:
        import readline  # noqa: F401  (arrow keys and history in input())
    except ImportError:
        pass

    while True:
        try:
            line = input(f"\n{GREEN}{BOLD}❯{RESET} ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\n(Ctrl+D or /quit to exit)")
            continue
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd in ("/quit", "/exit"):
                break
            if cmd == "/help":
                print(HELP)
            elif cmd == "/new":
                agent = make_agent()
                print(f"{DIM}New session {agent.session_id}{RESET}")
            elif cmd == "/memory":
                if agent.memory:
                    print(agent.memory.render_block("memory") + "\n\n" + agent.memory.render_block("user"))
            elif cmd == "/skills":
                print(agent.skills.index() if agent.skills else "Skills are disabled.")
            elif cmd == "/trace":
                if agent.last_trace_id and agent.cfg:
                    spans = [x for x in load_spans(agent.cfg.home / "traces") if x["trace_id"] == agent.last_trace_id]
                    print(render_trace(spans) if spans else "No trace recorded.")
                else:
                    print("No turn has run yet.")
            elif cmd == "/tools":
                print(", ".join(agent.allowed_tools))
            elif cmd == "/sessions":
                for s in sessions.list_sessions(15):
                    print(f"  {s['id']}  {DIM}{s['n']:>4} msgs{RESET}  {(s['title'] or '(untitled)')[:60]}")
            elif cmd == "/resume" and arg:
                agent = make_agent()
                n = agent.resume(arg.strip())
                print(f"{DIM}Resumed {arg.strip()} ({n} messages){RESET}")
            else:
                expanded = expand_skill_command(agent, line)
                if expanded is None:
                    print(f"Unknown command {cmd}. Type /help.")
                else:
                    run_turn(agent, display, expanded)
            continue

        run_turn(agent, display, line)
    return agent


SUBCOMMANDS = {"index", "search", "eval", "serve", "export", "traces", "repomap", "lab", "capacity", "gpu", "batching", "loadtest"}


def knowledge_base(cfg):
    from hermes_lite.rag.embeddings import make_embedder
    from hermes_lite.rag.knowledge import KnowledgeBase

    return KnowledgeBase(cfg.home / "knowledge.db", make_embedder())


def run_subcommand(argv: list[str]) -> None:
    """hermes-lite index|search|eval|serve|export|traces ... (lessons 17-26)."""
    parser = argparse.ArgumentParser(prog="hermes-lite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index", help="index files or a directory into the knowledge base")
    p.add_argument("path", type=Path)
    p.add_argument("--rebuild", action="store_true", help="delete the index first (e.g. after changing embedder)")
    p = sub.add_parser("search", help="search the knowledge base")
    p.add_argument("query")
    p.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "vector"])
    p.add_argument("-k", type=int, default=5)
    p = sub.add_parser("eval", help="run or compare agent evals")
    ev = p.add_subparsers(dest="eval_cmd", required=True)
    r = ev.add_parser("run")
    r.add_argument("path", type=Path)
    r.add_argument("-n", "--trials", type=int, default=1)
    r.add_argument("--judge-model", help="model for judge checks (default: the agent's model)")
    r.add_argument("--out", type=Path, default=Path("evals/results"))
    r.add_argument("--keep-transcripts", action="store_true", help="store full transcripts (for `export --from-eval`)")
    c = ev.add_parser("compare")
    c.add_argument("baseline", type=Path)
    c.add_argument("candidate", type=Path)
    p = sub.add_parser("serve", help="serve the agent over HTTP with SSE streaming")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("export", help="export training data (sessions or eval runs)")
    p.add_argument("out", type=Path)
    p.add_argument("--format", default="openai", choices=["openai", "sharegpt", "dpo"])
    p.add_argument("--from-eval", type=Path, help="an eval results JSON made with --keep-transcripts")
    p = sub.add_parser("repomap", help="summarise the structure of a codebase (lesson 29)")
    p.add_argument("path", type=Path, nargs="?", default=Path("."))
    p.add_argument("--symbols", action="store_true", help="list every module's classes and functions")
    p = sub.add_parser("lab", help="open-source contribution practice lab (lesson 35)")
    lab = p.add_subparsers(dest="lab_cmd", required=True)
    li = lab.add_parser("init", help="create the practice 'upstream' repository")
    li.add_argument("path", type=Path)
    la = lab.add_parser("advance", help="simulate other contributors pushing to main (practise rebasing)")
    la.add_argument("path", type=Path)
    p = sub.add_parser("traces", help="show recent traces")
    p.add_argument("-n", type=int, default=1, help="how many recent turns")
    p = sub.add_parser("capacity", help="capacity and cost plan for an LLM workload (lesson 36)")
    p.add_argument("--requests-per-day", type=float, required=True)
    p.add_argument("--input", type=int, required=True, help="input tokens per model call")
    p.add_argument("--output", type=int, required=True, help="output tokens per model call")
    p.add_argument("--latency", type=float, required=True, help="seconds one request holds a slot")
    p.add_argument("--calls", type=float, default=1.0, help="model calls per request (agent steps)")
    p.add_argument("--peak", type=float, default=3.0, help="peak traffic / average traffic")
    p.add_argument("--cache-hit", type=float, default=0.0, help="fraction of input tokens served from the prompt cache")
    p.add_argument("--price-in", type=float, default=3.0, help="$ per 1M input tokens")
    p.add_argument("--price-out", type=float, default=15.0, help="$ per 1M output tokens")
    p.add_argument("--price-cached", type=float, default=0.3, help="$ per 1M cached input tokens")
    p.add_argument("--tpm-per-key", type=float, help="provider tokens-per-minute limit per key")
    p.add_argument("--rpm-per-key", type=float, help="provider requests-per-minute limit per key")
    p = sub.add_parser("gpu", help="will a model fit, and how fast/cheap is it, on a GPU (lesson 41)")
    p.add_argument("--model", default="8b", help="8b | 70b")
    p.add_argument("--gpu", default="h100", help="l4 | a100 | h100")
    p.add_argument("--gpus", type=int, help="tensor-parallel degree (default: smallest that fits)")
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--prompt", type=int, default=2048)
    p = sub.add_parser("batching", help="simulate static vs continuous batching (lesson 41)")
    p.add_argument("--rps", type=float, default=5.0)
    p.add_argument("--requests", type=int, default=400)
    p.add_argument("--kv-tokens", type=int, default=32_768)
    p = sub.add_parser("loadtest", help="open-loop load test of an OpenAI-compatible endpoint (lesson 43)")
    p.add_argument("--base-url", help="default: your configured provider")
    p.add_argument("--model", help="default: your configured model")
    p.add_argument("--rps", type=float, default=2.0)
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--users", type=int, help="closed loop with N users instead of open-loop arrivals")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--slo-ttft", type=float, default=2.0, help="p95 time-to-first-token target, seconds")
    p.add_argument("--slo-e2e", type=float, default=10.0, help="p95 end-to-end target, seconds")
    args = parser.parse_args(argv)
    if args.cmd == "gpu":
        from hermes_lite.scaling import gpu_math as gm

        m, g = gm.MODELS[args.model], gm.GPUS[args.gpu]
        print(gm.format_estimate(m, g, gm.estimate(m, g, args.context, args.prompt, args.gpus), args.context, args.prompt))
        return
    if args.cmd == "batching":
        from hermes_lite.scaling import inference_sim as sim

        reqs = sim.workload(args.requests, args.rps)
        print(sim.format_results(sim.compare(reqs, sim.ServerSpec(kv_tokens=args.kv_tokens))))
        return
    if args.cmd == "loadtest":
        import asyncio

        import openai

        from hermes_lite.scaling import loadtest as lt

        if args.base_url and args.model:
            base_url, model, key = args.base_url, args.model, os.environ.get("HERMES_API_KEY", "none")
        else:
            lc = load_config()
            base_url, model, key = args.base_url or lc.base_url, args.model or lc.model, lc.api_key
        aclient = openai.AsyncOpenAI(base_url=base_url, api_key=key, max_retries=0)
        call = lt.chat_call(aclient, model, max_tokens=args.max_tokens)
        run = lt.closed_loop(call, args.users, args.duration) if args.users else lt.open_loop(call, args.rps, args.duration)
        load = asyncio.run(run)
        slo = lt.SLO(ttft_p95_s=args.slo_ttft, e2e_p95_s=args.slo_e2e)
        print(load.summary())
        bad = load.check(slo)
        print(f"goodput {load.goodput(slo):.2f} req/s within SLO; " + ("SLO met" if not bad else "SLO violated: " + "; ".join(bad)))
        return
    if args.cmd == "capacity":
        from hermes_lite.scaling import capacity as cap

        w = cap.Workload(args.requests_per_day, args.input, args.output, args.latency,
                         args.calls, args.peak, args.cache_hit)
        cp = cap.plan(w, cap.Prices(args.price_in, args.price_out, args.price_cached), args.tpm_per_key, args.rpm_per_key)
        print(cap.format_plan(w, cp))
        return
    if args.cmd == "repomap":  # these need no model configuration
        from hermes_lite.devtools.repo_map import build_repo_map

        print(build_repo_map(args.path).render(symbols=args.symbols))
        return
    if args.cmd == "lab":
        from hermes_lite.devtools import oss_lab

        print(oss_lab.init(args.path) if args.lab_cmd == "init" else oss_lab.advance(args.path))
        return
    cfg = load_config()

    if args.cmd == "index":
        if args.rebuild:
            (cfg.home / "knowledge.db").unlink(missing_ok=True)
        kb = knowledge_base(cfg)
        stats = kb.add_path(args.path)
        print(f"{stats} -> {kb.count()} chunks in {cfg.home / 'knowledge.db'}")
    elif args.cmd == "search":
        for h in knowledge_base(cfg).search(args.query, k=args.k, mode=args.mode):
            print(f"{CYAN}{h.chunk.citation}{RESET} {DIM}{h.chunk.heading} {h.signals}{RESET}\n  {h.chunk.text[:200].replace(chr(10), ' ')}\n")
    elif args.cmd == "eval":
        from hermes_lite.evals.runner import (
            default_agent_factory,
            format_summary,
            load_tasks,
            run_suite,
            write_report,
        )
        from hermes_lite.evals.stats import paired_bootstrap

        if args.eval_cmd == "compare":
            a, b = (json.loads(f.read_text())["summary"]["per_task"] for f in (args.baseline, args.candidate))
            res = paired_bootstrap({t: v["pass_rate"] for t, v in a.items()}, {t: v["pass_rate"] for t, v in b.items()})
            if not res.get("tasks"):
                raise SystemExit("No tasks in common.")
            verdict = "significant" if res["significant"] else "NOT significant (could be noise)"
            print(f"{res['tasks']} shared tasks · mean change {res['mean_diff']:+.1%} · 95% CI "
                  f"[{res['ci95'][0]:+.1%}, {res['ci95'][1]:+.1%}] · P(candidate better) {res['p_better']:.0%} · {verdict}")
            for t in sorted(set(a) & set(b)):
                if a[t]["pass_rate"] != b[t]["pass_rate"]:
                    print(f"  {t:<32} {a[t]['pass_rate']:.0%} -> {b[t]['pass_rate']:.0%}")
            return
        judge = None
        if any(c["type"] == "judge" for t in load_tasks(args.path) for c in t.checks):
            from hermes_lite.config import make_client
            from hermes_lite.evals.judge import rubric_judge

            client, model = make_client(cfg), args.judge_model or cfg.model
            judge = lambda task, answer, rubric, ref: rubric_judge(client, model, task, answer, rubric, ref)  # noqa: E731
        tasks = load_tasks(args.path)
        print(f"Running {len(tasks)} task(s) x {args.trials} trial(s) on {cfg.provider}/{cfg.model}")
        report = run_suite(
            tasks, default_agent_factory(cfg), args.trials, judge,
            on_result=lambda r: print(f"  {'✅' if r.passed else '❌'} {r.task_id} #{r.trial} "
                                      f"({len(r.tool_calls)} tools, {r.latency_s}s){' ' + r.error if r.error else ''}"),
            keep_transcripts=args.keep_transcripts,
        )
        report["config"] = {"provider": cfg.provider, "model": cfg.model, "trials": args.trials}
        print("\n" + format_summary(report["summary"]))
        print(f"\nSaved {write_report(report, args.out, cfg.model)}")
    elif args.cmd == "serve":
        from hermes_lite.server import serve

        serve(cfg, args.host, args.port)
    elif args.cmd == "export":
        from hermes_lite import trajectories as tj

        if args.from_eval:
            report = json.loads(args.from_eval.read_text())
            records = tj.dpo_pairs(report) if args.format == "dpo" else (
                tj.to_sharegpt(m) if args.format == "sharegpt" else tj.to_openai(m) for m in tj.from_eval_report(report))
        else:
            if args.format == "dpo":
                raise SystemExit("DPO pairs need an eval run: --from-eval results.json")
            convs = tj.from_sessions(SessionDB(cfg.home / "state.db"))
            records = (tj.to_sharegpt(m) if args.format == "sharegpt" else tj.to_openai(m) for m in convs)
        print(f"Wrote {tj.write_jsonl(records, args.out)} records to {args.out}")
    elif args.cmd == "traces":
        spans = load_spans(cfg.home / "traces")
        turns = [s for s in spans if s["name"] == "agent.turn"][-args.n:]
        for turn in turns:
            print(render_trace([s for s in spans if s["trace_id"] == turn["trace_id"]]) + "\n")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "fde":  # Part 14: forward deployed engineering toolkit
        from hermes_lite.fde.cli import main as fde_main

        fde_main(argv[1:])
        return
    if argv and argv[0] in SUBCOMMANDS:
        run_subcommand(argv)
        return
    parser = argparse.ArgumentParser(prog="hermes-lite", description="A self-improving agent, built from scratch.")
    parser.add_argument("-q", "--query", help="run one task and exit")
    parser.add_argument("-c", "--continue", dest="cont", action="store_true", help="continue the latest session")
    parser.add_argument("-r", "--resume", help="resume a session by id")
    parser.add_argument("--toolsets", help=f"comma-separated toolsets (default: {','.join(DEFAULT_TOOLSETS)})")
    parser.add_argument("--no-review", action="store_true", help="disable the background learning review")
    args = parser.parse_args(argv)

    cfg = load_config()
    display = Display()
    toolsets = args.toolsets.split(",") if args.toolsets else DEFAULT_TOOLSETS
    unknown = set(toolsets) - set(registry.toolsets()) - {"mcp"}
    if unknown:
        raise SystemExit(f"Unknown toolset(s): {', '.join(sorted(unknown))}. Available: {', '.join(registry.toolsets())}")

    get_tracer().add_exporter(JSONLExporter(cfg.home / "traces"))  # every span -> ~/.hermes-lite/traces/DATE.jsonl
    from hermes_lite.mcp_client import load_mcp_servers

    mcp_clients = load_mcp_servers(cfg.home)  # tools from <home>/mcp.json (lesson 23)
    if mcp_clients and "mcp" not in toolsets:
        toolsets = [*toolsets, "mcp"]
    kb = knowledge_base(cfg) if (cfg.home / "knowledge.db").exists() else None
    memory = MemoryStore(cfg.home)
    skills = SkillStore(cfg.home, bundled=Path(__file__).parent / "bundled_skills")
    sessions = SessionDB(cfg.home / "state.db")

    def make_agent() -> AIAgent:
        return AIAgent(
            cfg, toolsets=toolsets, memory=memory, skills=skills, sessions=sessions, knowledge=kb,
            callbacks=make_callbacks(display), enable_review=not args.no_review,
        )

    agent = make_agent()

    resume_id = args.resume or (sessions.latest_session() if args.cont else None)
    if resume_id:
        n = agent.resume(resume_id)
        print(f"{DIM}Resumed {resume_id} ({n} messages){RESET}")

    if args.query:
        run_turn(agent, display, args.query)
        if agent.review_thread:
            agent.review_thread.join(timeout=120)  # let the learning loop finish before exiting
        return

    print(f"{BOLD}☤ Hermes Lite{RESET} {DIM}· {cfg.provider} · {cfg.model} · home {cfg.home}{RESET}")
    print(f"{DIM}Type /help for commands. Session {agent.session_id}{RESET}")
    agent = interactive(agent, sessions, display, make_agent)
    if agent.review_thread and agent.review_thread.is_alive():
        print(f"{DIM}Finishing background review…{RESET}")
        agent.review_thread.join(timeout=60)


if __name__ == "__main__":
    main()
