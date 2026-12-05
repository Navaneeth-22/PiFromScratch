"""Preflight: will it run *here*? (lesson 82)

Your laptop is not the customer's environment. Inside their VPC or data
centre the model endpoint is different (Azure OpenAI, Bedrock, Vertex, a
self-hosted vLLM), outbound traffic goes through a proxy with an allowlist,
disks are read-only except for one mount, and nobody there can debug your
stack trace. Deployments fail on day one for boring reasons.

A preflight command turns "it doesn't work" into a checklist the customer's
IT team can act on:

    hermes-lite fde preflight --host api.groq.com --host login.microsoftonline.com

Each check is ok / warn / fail with a concrete detail. Run it at install, after
every config change, and paste the output into the support ticket.
"""

from __future__ import annotations

import os
import shutil
import socket
import sqlite3
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


@dataclass
class Check:
    name: str
    status: str  # ok | warn | fail
    detail: str


def _ok(name: str, detail: str) -> Check:
    return Check(name, "ok", detail)


def check_python() -> Check:
    v = sys.version_info
    return _ok("python", f"{v.major}.{v.minor}.{v.micro}") if v >= (3, 11) else Check("python", "fail", f"{v.major}.{v.minor} < 3.11")


def check_writable(path: Path, name: str = "home writable") -> Check:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, delete=True) as f:
            f.write(b"ok")
        return _ok(name, str(path))
    except OSError as exc:
        return Check(name, "fail", f"{path}: {exc.strerror or exc}. Mount a writable volume or set HERMES_HOME.")


def check_disk(path: Path, warn_below_gb: float = 1.0) -> Check:
    try:
        free = shutil.disk_usage(path if path.exists() else path.parent).free / 1e9
    except OSError as exc:
        return Check("disk", "warn", str(exc))
    return Check("disk", "ok" if free >= warn_below_gb else "warn", f"{free:.1f} GB free")


def check_sqlite_fts5() -> Check:
    try:
        sqlite3.connect(":memory:").execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        return _ok("sqlite fts5", sqlite3.sqlite_version)
    except sqlite3.OperationalError:
        return Check("sqlite fts5", "fail", "this SQLite has no FTS5: session search won't work (use the python:3.12 image)")


def check_tcp(host: str, port: int = 443, timeout: float = 3.0) -> Check:
    """Can we open a TCP connection? Tells 'blocked by the egress allowlist' apart from 'bad API key'."""
    name = f"egress {host}:{port}"
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return Check(name, "warn", "HTTPS_PROXY is set: direct TCP isn't meaningful; the model check goes through the proxy")
    start = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return _ok(name, f"connected in {1000 * (time.monotonic() - start):.0f} ms")
    except socket.gaierror:
        return Check(name, "fail", "DNS lookup failed (no DNS, or the name isn't resolvable from this network)")
    except OSError as exc:
        return Check(name, "fail", f"{exc.strerror or exc}: likely blocked by a firewall or egress allowlist")


def check_model(cfg, tools: bool = True) -> list[Check]:
    """A real request to the configured endpoint: auth, model name, latency, and tool-calling support."""
    from hermes_lite.config import make_client

    client = make_client(cfg, max_retries=0)
    out: list[Check] = []
    start = time.monotonic()
    try:
        r = client.chat.completions.create(model=cfg.model, messages=[{"role": "user", "content": "Reply with: ok"}], max_tokens=5)
        ms = 1000 * (time.monotonic() - start)
        out.append(_ok("model", f"{cfg.provider}/{cfg.model} answered in {ms:.0f} ms ({(r.choices[0].message.content or '').strip()[:20]!r})"))
    except Exception as exc:  # noqa: BLE001 - every failure is a finding
        status = getattr(exc, "status_code", None)
        hint = {401: "bad or missing API key", 403: "key lacks access to this model or region",
                404: "wrong model name or base URL", 429: "rate limited or out of quota"}.get(status or 0, "")
        host = urlparse(cfg.base_url).hostname
        out.append(Check("model", "fail", f"{type(exc).__name__}{f' {status}' if status else ''}: {hint or exc} (endpoint {host})"))
        return out
    if tools:
        tool: dict[str, Any] = {"type": "function", "function": {"name": "ping", "description": "Call this.", "parameters": {"type": "object", "properties": {}}}}
        try:
            r = client.chat.completions.create(model=cfg.model, messages=[{"role": "user", "content": "Call the ping tool."}],
                                               tools=[tool], max_tokens=50)  # type: ignore[list-item]
            called = bool(r.choices[0].message.tool_calls)
            out.append(Check("tool calling", "ok" if called else "warn",
                             "the model called the tool" if called else "no tool call returned: the agent needs a tool-capable model"))
        except Exception as exc:  # noqa: BLE001
            out.append(Check("tool calling", "fail", f"endpoint rejected a request with tools: {exc}"))
    return out


def check_secrets(cfg) -> Check:
    from hermes_lite.config import PROVIDERS

    preset = PROVIDERS.get(cfg.provider)
    if preset is None or preset.key_env is None:
        return _ok("credentials", "no API key needed for this provider")
    return _ok("credentials", f"{preset.key_env} is set (value not shown)") if os.environ.get(preset.key_env) else \
        Check("credentials", "fail", f"{preset.key_env} is not set")


def run_preflight(hosts: list[str] | None = None, check_model_endpoint: bool = True, cfg=None) -> list[Check]:
    checks = [check_python(), check_sqlite_fts5()]
    if cfg is None:
        from hermes_lite.config import load_config

        try:
            cfg = load_config()
        except SystemExit as exc:
            checks.append(Check("config", "fail", str(exc)))
            cfg = None
    if cfg is not None:
        checks += [_ok("config", f"provider {cfg.provider}, model {cfg.model}, home {cfg.home}"),
                   check_writable(cfg.home), check_disk(cfg.home)]
        checks.append(check_secrets(cfg))
    for h in hosts or []:
        host, _, port = h.partition(":")
        checks.append(check_tcp(host, int(port or 443)))
    if cfg is not None and check_model_endpoint:
        checks += check_model(cfg)
    if os.environ.get("HERMES_SERVER_TOKEN") is None:
        checks.append(Check("server token", "warn", "HERMES_SERVER_TOKEN unset: `serve` will only listen on localhost"))
    return checks


def format_checks(checks: list[Check]) -> str:
    icon = {"ok": "✅", "warn": "⚠️ ", "fail": "❌"}
    lines = [f"{icon[c.status]} {c.name:<22} {c.detail}" for c in checks]
    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    lines.append(f"\n{'READY' if not fails else 'NOT READY'}: {fails} failed, {warns} warning(s)")
    return "\n".join(lines)
