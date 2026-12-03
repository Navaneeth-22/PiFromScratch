"""A scripted, OpenAI-compatible HTTP server for tests.

The agent talks to it through the real ``openai`` SDK over real HTTP (both
streaming and non-streaming), so tests exercise the same code paths as a
real provider: no API key, no network, no cost, fully deterministic.

Each request pops the next reply from the script. A reply is a dict:
    {"content": "text"}
    {"tool_calls": [{"name": "read_file", "arguments": {"path": "x"}}], "content": "optional"}
    {"reasoning": "thinking text", "content": "..."}
    {"error": 429, "retry_after": 0.05}     an HTTP error (rate limit, 500, ...)
    {"content": "...", "delay": 0.2}        a reply that takes 0.2 s (like a real model)

For load tests: ``latency`` delays every reply, ``default_reply`` answers once the
script runs out, and ``max_in_flight`` records the most requests handled at once.
or a function ``(request_body) -> dict`` for replies that depend on the request.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

Reply = dict | Callable[[dict], dict]


class _Server(ThreadingHTTPServer):
    # The default listen backlog is 5. A burst of more simultaneous connects overflows it and
    # the kernel drops SYNs, which clients retry after ~1 s: a classic hidden latency cliff.
    request_queue_size = 1024
    daemon_threads = True


class FakeLLM:
    def __init__(self, script: list[Reply] | None = None, latency: float = 0.0, default_reply: dict | None = None) -> None:
        self.script: list[Reply] = list(script or [])
        self.latency = latency
        self.default_reply = default_reply
        self.in_flight = 0
        self.max_in_flight = 0
        self.requests: list[dict] = []
        self.embedding_requests: list[list[str]] = []
        self._lock = threading.Lock()
        self._server = _Server(("127.0.0.1", 0), self._handler_class())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_port}/v1"

    def start(self) -> FakeLLM:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def add(self, *replies: Reply) -> None:
        with self._lock:
            self.script.extend(replies)

    def _next_reply(self, body: dict) -> dict:
        with self._lock:
            self.requests.append(body)
            if not self.script:
                return dict(self.default_reply or {"content": "(fake LLM: script exhausted)"})
            reply = self.script.pop(0)
        return reply(body) if callable(reply) else reply

    def _handler_class(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep test output quiet
                pass

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/embeddings"):
                    return self._embeddings(body)
                reply = fake._next_reply(body)
                with fake._lock:
                    fake.in_flight += 1
                    fake.max_in_flight = max(fake.max_in_flight, fake.in_flight)
                try:
                    delay = reply.get("delay", fake.latency)
                    if delay:
                        time.sleep(delay)
                    self._respond(body, reply)
                finally:
                    with fake._lock:
                        fake.in_flight -= 1

            def _respond(self, body: dict, reply: dict) -> None:
                if "error" in reply:
                    self._error(reply)
                elif body.get("stream"):
                    self._stream(body, reply)
                else:
                    self._json(body, reply)

            def _embeddings(self, body: dict) -> None:
                # Deterministic "embedding model": the hashing embedder, served over HTTP.
                from hermes_lite.rag.embeddings import HashingEmbedder

                texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
                fake.embedding_requests.append(texts)
                vectors = HashingEmbedder(64).embed(texts)
                data = json.dumps({
                    "object": "list", "model": body.get("model"),
                    "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vectors)],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _error(self, reply: dict) -> None:
                data = json.dumps({"error": {"message": reply.get("message", f"fake error {reply['error']}"), "type": "fake"}}).encode()
                self.send_response(int(reply["error"]))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                if "retry_after" in reply:
                    self.send_header("Retry-After", str(reply["retry_after"]))
                self.end_headers()
                self.wfile.write(data)

            def _tool_calls(self, reply: dict) -> list[dict]:
                return [
                    {
                        "id": tc.get("id", f"call_{i}_{int(time.time() * 1000) % 100000}"),
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc.get("arguments", {}))},
                    }
                    for i, tc in enumerate(reply.get("tool_calls", []))
                ]

            def _json(self, body: dict, reply: dict) -> None:
                tool_calls = self._tool_calls(reply)
                message: dict = {"role": "assistant", "content": reply.get("content")}
                if tool_calls:
                    message["tool_calls"] = tool_calls
                if reply.get("reasoning"):
                    message["reasoning"] = reply["reasoning"]
                payload = {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model", "fake"),
                    "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream(self, body: dict, reply: dict) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def send(delta: dict, finish: str | None = None) -> None:
                    chunk = {
                        "id": "chatcmpl-fake",
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": body.get("model", "fake"),
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()

                send({"role": "assistant"})
                if reply.get("reasoning"):
                    send({"reasoning": reply["reasoning"]})
                content = reply.get("content") or ""
                for i in range(0, len(content), 7):  # split text into small deltas
                    send({"content": content[i : i + 7]})
                # Tool calls stream in fragments too: id + name first, then arguments in pieces.
                for index, tc in enumerate(self._tool_calls(reply)):
                    send({"tool_calls": [{"index": index, "id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": ""}}]})
                    args = tc["function"]["arguments"]
                    for i in range(0, len(args), 5):
                        send({"tool_calls": [{"index": index, "function": {"arguments": args[i : i + 5]}}]})
                send({}, finish="tool_calls" if reply.get("tool_calls") else "stop")
                if (body.get("stream_options") or {}).get("include_usage"):
                    usage = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": int(time.time()),
                             "model": body.get("model", "fake"), "choices": [],
                             "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}
                    self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        return Handler
