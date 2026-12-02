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


def main(argv: list[str] | None = None) -> None:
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
    unknown = set(toolsets) - set(registry.toolsets())
    if unknown:
        raise SystemExit(f"Unknown toolset(s): {', '.join(sorted(unknown))}. Available: {', '.join(registry.toolsets())}")

    get_tracer().add_exporter(JSONLExporter(cfg.home / "traces"))  # every span -> ~/.hermes-lite/traces/DATE.jsonl
    memory = MemoryStore(cfg.home)
    skills = SkillStore(cfg.home, bundled=Path(__file__).parent / "bundled_skills")
    sessions = SessionDB(cfg.home / "state.db")

    def make_agent() -> AIAgent:
        return AIAgent(
            cfg, toolsets=toolsets, memory=memory, skills=skills, sessions=sessions,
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
