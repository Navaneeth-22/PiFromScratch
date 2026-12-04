# P7: HTTP, APIs and async

**Time:** about 40 minutes · **Practice:** [`prereqs/exercises/p7_http.py`](../../prereqs/exercises/p7_http.py) · **Check:** `uv run pytest prereqs/tests/test_p7_http.py`

A model provider is just an HTTP API. Lesson 1 calls it, lesson 2 streams from it, lesson 15 retries it, lesson 24
serves your own API, and lessons 37–38 call it concurrently under rate limits. If you know what's on the wire, SDK
errors stop being mysterious. You'll practise against a small local server the checks start for you, so no key or
network is needed.

**Skip test:** if you can explain status codes 401, 429 and 503, what an SSE stream looks like, and what
`asyncio.Semaphore` is for, skim and do the practice.

## 1. Requests and responses

An HTTP request has:
- a **method**: `GET` reads, `POST` sends data
- a **URL**
- **headers**: metadata such as auth and content type
- an optional **body**, usually JSON for APIs

The response has a **status code**, headers and a body.

```text
POST /v1/chat/completions HTTP/1.1
Host: api.groq.com
Authorization: Bearer gsk_...
Content-Type: application/json

{"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "Hi"}], "temperature": 0.2}
```

```text
HTTP/1.1 200 OK
Content-Type: application/json

{"choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 9, "completion_tokens": 3}}
```

Nearly every provider accepts this OpenAI-compatible shape: `base_url + "/chat/completions"`. That's why the course
can switch providers by changing three environment variables (lesson 0).

## 2. Status codes

| Code | Meaning | What to do |
|---|---|---|
| 200 | OK | use the body |
| 400 | bad request (malformed JSON, invalid parameter) | fix the request; retrying won't help |
| 401 / 403 | missing or wrong key / not allowed | check the key; don't retry |
| 404 | wrong URL or model name | check `base_url` and the model id |
| 408 | request timeout | retry |
| 429 | rate limited | retry after a delay (respect a `Retry-After` header if present) |
| 500, 502, 503, 504 | server or gateway trouble | retry with backoff |

The split between "fix it" (4xx except 408/429) and "try again" (408, 429, 5xx) is the core of resilient clients
(lesson 15).

## 3. Calling an API from Python

```python
import json, urllib.request, urllib.error

body = json.dumps({"model": "m", "messages": [...]}).encode()
req = urllib.request.Request(url, data=body, method="POST",
                             headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=10) as resp:      # ALWAYS set a timeout
        status, data = resp.status, json.loads(resp.read())
except urllib.error.HTTPError as e:                            # 4xx/5xx arrive as exceptions here
    status, data = e.code, e.read().decode()
```

In real projects you'd use `httpx` or the provider's SDK (lesson 1 uses the `openai` package). The standard library
version shows there's no magic underneath. Without a timeout, one hung connection can freeze your agent forever.

## 4. Streaming with Server-Sent Events

With `"stream": true` the response body arrives in pieces, as lines like:

```text
data: {"choices": [{"delta": {"role": "assistant"}}]}
data: {"choices": [{"delta": {"content": "Hel"}}]}
data: {"choices": [{"delta": {"content": "lo!"}}]}
data: [DONE]
```

Your code reads line by line and joins the `delta.content` pieces, skipping lines without `data: ` and chunks without
content, and stopping at `[DONE]`. Lesson 2 handles the edge cases.

## 5. Retries with backoff

Retry only retryable failures, wait longer each time, and give up eventually:

```python
delays = [min(8.0, 0.5 * 2**i) for i in range(5)]   # 0.5, 1, 2, 4, 8 seconds
```

Production code adds **jitter** (a random fraction of each delay) so a thousand clients that failed together don't
retry together. Lesson 15 builds the full version with a retry budget and a circuit breaker.

## 6. async in one page

An LLM call spends almost all its time waiting for the network. `asyncio` lets one thread wait on many calls at once.

```python
import asyncio

async def ask(prompt):                    # async def: a coroutine function
    await asyncio.sleep(1)                # await: pause here and let other tasks run
    return prompt.upper()

async def main():
    results = await asyncio.gather(ask("a"), ask("b"), ask("c"))   # all three wait together: ~1 s, not 3
    print(results)                        # ['A', 'B', 'C'], in input order

asyncio.run(main())                       # the entry point from normal code
```

Firing 1,000 requests at once gets you rate limited (429s everywhere). Cap concurrency with a semaphore:

```python
sem = asyncio.Semaphore(10)
async def limited(prompt):
    async with sem:                       # at most 10 inside at any moment
        return await ask(prompt)
```

Never call blocking code (`time.sleep`, `requests.get`) inside `async def`: it freezes every task. Lessons 37–38 go
deep on this.

## Practice

Open `prereqs/exercises/p7_http.py` and write:
- a request builder (URL, auth header, body)
- `post_json`, which returns error statuses instead of raising
- an SSE parser
- a retryable-status check
- backoff delays
- `gather_limited`, which runs coroutines concurrently with a cap and keeps results in order

The checks start a local server that demands a Bearer key, so you'll see a real 401 and a real 200.

```bash
uv run pytest prereqs/tests/test_p7_http.py -v
```

## Key takeaways

- An LLM API is `POST base_url/chat/completions` with a Bearer key and a JSON body.
- 4xx (except 408 and 429) means fix the request; 408, 429 and 5xx mean retry with exponential backoff and jitter.
- Always set timeouts.
- Streams are `data: {...}` lines ending with `[DONE]`.
- `asyncio.gather` overlaps waiting; a `Semaphore` caps concurrency; never block inside `async def`.

Next: [P8: Maths and numpy for AI engineers](p8-math-numpy.md)
