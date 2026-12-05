"""Configuration: which model API to talk to, and where the agent keeps its files.

Every provider below speaks the OpenAI "chat completions" API, so one client
works for all of them. Switching providers is just a different base URL, key
and model name. Hermes Agent calls this the ``chat_completions`` API mode.

Pick a provider with environment variables (or a ``.env`` file):

    HERMES_PROVIDER=groq          # groq | gemini | openrouter | ollama
    GROQ_API_KEY=...              # the key variable the provider needs
    HERMES_MODEL=...              # optional: override the default model
    HERMES_BASE_URL=...           # optional: any other OpenAI-compatible server
    HERMES_API_KEY=...            # optional: key for HERMES_BASE_URL
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_env: str | None  # env var holding the API key (None = no key needed)
    default_model: str
    signup: str


# All free to use (with rate limits). Model names change often: override with HERMES_MODEL.
PROVIDERS: dict[str, Provider] = {
    "groq": Provider(
        base_url="https://api.groq.com/openai/v1",
        key_env="GROQ_API_KEY",
        default_model="openai/gpt-oss-120b",
        signup="https://console.groq.com/keys",
    ),
    "gemini": Provider(
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_env="GEMINI_API_KEY",
        default_model="gemini-2.5-flash",
        signup="https://aistudio.google.com/apikey",
    ),
    "openrouter": Provider(
        base_url="https://openrouter.ai/api/v1",
        key_env="OPENROUTER_API_KEY",
        default_model="openrouter/free",
        signup="https://openrouter.ai/keys",
    ),
    "ollama": Provider(
        base_url="http://localhost:11434/v1",
        key_env=None,
        default_model="qwen3:8b",
        signup="https://ollama.com/download (runs on your machine, no key)",
    ),
}


@dataclass
class Config:
    provider: str
    base_url: str
    api_key: str
    model: str
    home: Path  # where memory, skills and sessions live (like ~/.hermes)
    stream: bool = True
    max_iterations: int = 50  # safety cap on tool-calling rounds per user turn
    context_limit: int = 100_000  # tokens; compress the conversation past ~80% of this
    permissions: str = "default"  # permission preset: default | readonly | yolo (lesson 22)
    spotlight: bool = True  # wrap untrusted tool output against prompt injection (lesson 22)
    sandbox: str = "local"  # terminal backend: local | docker | bwrap (lesson 71)
    reasoning_effort: str = ""  # "" = provider default | low | medium | high (lesson 69)


def load_dotenv(path: Path = Path(".env")) -> None:
    """Tiny .env reader: KEY=value lines. Real environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def load_config() -> Config:
    load_dotenv()
    # A custom HERMES_BASE_URL without HERMES_PROVIDER means "some other OpenAI-compatible server".
    default = "custom" if "HERMES_BASE_URL" in os.environ else "groq"
    name = os.environ.get("HERMES_PROVIDER", default).lower()
    if name not in PROVIDERS and name != "custom":
        raise SystemExit(f"Unknown HERMES_PROVIDER={name!r}. Choose one of: {', '.join(PROVIDERS)}")
    preset = PROVIDERS.get(name)

    base_url = os.environ.get("HERMES_BASE_URL") or preset.base_url  # type: ignore[union-attr]
    api_key = os.environ.get("HERMES_API_KEY", "")
    if not api_key and preset and preset.key_env:
        api_key = os.environ.get(preset.key_env, "")
        if not api_key:
            raise SystemExit(
                f"{preset.key_env} is not set. Get a free key at {preset.signup}\n"
                f"then run:  export {preset.key_env}=...   (or put it in a .env file)"
            )
    model = os.environ.get("HERMES_MODEL") or (preset.default_model if preset else "")
    if not model:
        raise SystemExit("Set HERMES_MODEL to the model name your server expects.")

    return Config(
        provider=name,
        base_url=base_url,
        api_key=api_key or "not-needed",  # the SDK insists on a non-empty key
        model=model,
        home=Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes-lite")).expanduser(),
        stream=os.environ.get("HERMES_STREAM", "1") != "0",
        max_iterations=int(os.environ.get("HERMES_MAX_ITERATIONS", "50")),
        context_limit=int(os.environ.get("HERMES_CONTEXT_LIMIT", "100000")),
        permissions=os.environ.get("HERMES_PERMISSIONS", "default"),
        spotlight=os.environ.get("HERMES_SPOTLIGHT", "1") != "0",
        sandbox=os.environ.get("HERMES_SANDBOX", "local"),
        reasoning_effort=os.environ.get("HERMES_REASONING_EFFORT", ""),
    )


def make_client(cfg: Config, max_retries: int = 3) -> OpenAI:
    """max_retries=0 when ResilientLLM does the retrying (lesson 15), so retries don't multiply."""
    return OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=max_retries, timeout=120)
