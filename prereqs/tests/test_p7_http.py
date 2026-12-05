"""Checks for prerequisite P7: HTTP, JSON APIs and async. Run: uv run pytest prereqs/tests/test_p7_http.py"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import load

m = load("p7_http")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 (the method name is fixed by http.server)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer good-key":
            status, reply = 401, {"error": "invalid api key"}
        else:
            status, reply = 200, {"echo": body, "content_type": self.headers["Content-Type"]}
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_chat_request():
    url, headers, body = m.chat_request("https://api.example.com/v1/", "sk-1", "small", [{"role": "user", "content": "hi"}],
                                        temperature=0.2)
    assert url == "https://api.example.com/v1/chat/completions"
    assert headers == {"Authorization": "Bearer sk-1", "Content-Type": "application/json"}
    assert body == {"model": "small", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.2}
    assert m.chat_request("http://x/v1", "k", "m", [])[0] == "http://x/v1/chat/completions"


def test_post_json_success_and_error(server):
    status, data = m.post_json(server + "/v1/chat", {"q": 1}, {"Authorization": "Bearer good-key"})
    assert status == 200 and data == {"echo": {"q": 1}, "content_type": "application/json"}
    status, data = m.post_json(server + "/v1/chat", {"q": 1}, {"Authorization": "Bearer wrong"})
    assert status == 401 and data == {"error": "invalid api key"}


def test_parse_sse():
    lines = [": keep-alive", 'data: {"choices": [{"delta": {"role": "assistant"}}]}', "",
             'data: {"choices": [{"delta": {"content": "Hel"}}]}', 'data: {"choices": [{"delta": {"content": "lo"}}]}',
             "data: [DONE]", 'data: {"choices": [{"delta": {"content": "IGNORED"}}]}']
    assert m.parse_sse(lines) == "Hello"


def test_retry_policy():
    assert [s for s in (200, 400, 401, 404, 408, 429, 500, 502, 503, 504) if m.is_retryable(s)] == [408, 429, 500, 502, 503, 504]
    assert m.backoff_delays(6) == [0.5, 1.0, 2.0, 4.0, 8.0, 8.0]
    assert m.backoff_delays(3, base=1, cap=3) == [1, 2, 3]


def test_gather_limited_keeps_order_and_limit():
    running, peak = 0, 0

    async def work(x):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return x * 10

    start = time.perf_counter()
    out = asyncio.run(m.gather_limited(work, [1, 2, 3, 4, 5, 6], limit=3))
    elapsed = time.perf_counter() - start
    assert out == [10, 20, 30, 40, 50, 60] and peak == 3
    assert elapsed < 0.25  # two waves of 0.05 s, not six
