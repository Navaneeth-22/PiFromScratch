"""Prerequisite P7: HTTP, JSON APIs and async basics. Reference solutions.

Uses only the standard library (urllib, json, asyncio), so you can see exactly what an SDK does for you.
Check your own version with: uv run pytest prereqs/tests/test_p7_http.py
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Iterable
from typing import Any


def chat_request(base_url: str, api_key: str, model: str, messages: list[dict[str, str]],
                 **params: Any) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Build an OpenAI-compatible chat request: (url, headers, body).
    url = base_url + '/chat/completions' (exactly one slash between them); headers carry
    'Authorization: Bearer <key>' and 'Content-Type: application/json'; body has model, messages and any params."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    return url, headers, {"model": model, "messages": messages, **params}


def post_json(url: str, body: dict[str, Any], headers: dict[str, str] | None = None,
              timeout: float = 10.0) -> tuple[int, Any]:
    """POST `body` as JSON and return (status code, parsed JSON response). Return error statuses (4xx, 5xx)
    the same way instead of raising, so the caller can decide what to do."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw.decode(errors="replace")


def parse_sse(lines: Iterable[str]) -> str:
    """Join the streamed text from Server-Sent Events lines of an OpenAI-compatible stream.
    Each event line is 'data: {json}' with text at choices[0].delta.content (sometimes missing);
    ignore other lines, and stop at 'data: [DONE]'."""
    out = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):].strip()
        if payload == "[DONE]":
            break
        delta = json.loads(payload)["choices"][0].get("delta", {})
        out.append(delta.get("content") or "")
    return "".join(out)


def is_retryable(status: int) -> bool:
    """True for responses worth retrying: 408 (timeout), 429 (rate limited) and 500, 502, 503, 504."""
    return status in {408, 429, 500, 502, 503, 504}


def backoff_delays(attempts: int, base: float = 0.5, cap: float = 8.0) -> list[float]:
    """Exponential backoff: base, 2*base, 4*base, ... never above cap, one delay per retry."""
    return [min(cap, base * 2**i) for i in range(attempts)]


async def gather_limited(fn: Callable[[Any], Awaitable[Any]], items: list[Any], limit: int) -> list[Any]:
    """Run fn(item) for every item concurrently, at most `limit` at a time; results in input order."""
    sem = asyncio.Semaphore(limit)

    async def one(item: Any) -> Any:
        async with sem:
            return await fn(item)

    return list(await asyncio.gather(*(one(i) for i in items)))
