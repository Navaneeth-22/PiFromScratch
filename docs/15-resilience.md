# Lesson 15: Resilience: retries, circuit breakers, rate limits, fallbacks

**Code:** [`resilience.py`](../hermes_lite/resilience.py) · **Tests:** `tests/test_production.py` (lesson 15 section)

On free tiers you *will* hit 429s, 503s and timeouts, and in production at scale so will everyone
else: providers have outages, overloaded regions, and per-minute limits. An agent that makes 20
requests per task fails the whole task if any one of them fails unhandled. This lesson builds the
four standard resilience patterns into one wrapper, `ResilientLLM.complete()`, which every model
call in Hermes Lite goes through, and explains the reasoning behind each number and rule.

## What you'll learn

- Which errors are worth retrying, and which must never be.
- Exponential backoff with full jitter, and why both halves matter.
- Why retry layers must not stack, and how streaming limits what you can retry.
- The circuit breaker state machine, and when failing fast beats retrying.
- Token-bucket rate limiting, with a worked example.
- Fallback chains, and what they silently cost you.

## The whole flow

```
          ┌──────────────── for each endpoint (primary, then fallbacks) ─────────────────┐
request ─►│ circuit open? ─► rate limiter ─► call ─► ok ──────────────────────────────────┼─► result
          │      │skip                              │ retryable error & no text streamed? │
          │      ▼                                  ▼ yes: backoff (Retry-After or jitter)│
          │  next endpoint                       retry (up to max_attempts) ─► next endpoint
          └──────────────────────────────────────────────────────────────────────────────┘
```

Configure it with environment variables:

```bash
HERMES_FALLBACKS=gemini,ollama   # try these if the primary fails (their keys must be set)
HERMES_RPM=30                    # pace requests client-side to 30/minute
HERMES_GEMINI_MODEL=...          # optional: the model to use on a fallback
```

`ResilientLLM.from_config` builds the primary endpoint from your config and adds each fallback
whose key is present (fallbacks without a key are skipped at startup rather than failing during an
outage, when you can least afford surprises).

## 1. Which errors to retry

```python
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

def is_retryable(exc):
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in RETRYABLE_STATUS
    return False
```

The question to ask about any error: **could the same request succeed if sent again later?**

| Error | Meaning | Retry? |
|---|---|---|
| connection error, timeout | network or server didn't respond | yes |
| 408 Request Timeout, 409 Conflict | transient server-side state | yes |
| 429 Too Many Requests | you're over a rate limit | yes, after waiting |
| 500, 502, 503, 504 | server error, bad gateway, overloaded | yes |
| 400 Bad Request | your request is malformed (bad schema, context too long) | **never**: it will fail identically |
| 401, 403 | bad key, no permission | **never**: retrying won't fix the key |
| 404 | wrong model name or URL | **never** |

Retrying a 400 wastes quota and delays the error the user needs to see. A test
(`test_bad_requests_are_not_retried`) checks a 400 is sent exactly once.

## 2. Exponential backoff with full jitter

```python
def delay(self, attempt, exc):
    hinted = retry_after_seconds(exc)
    if hinted is not None:
        return min(hinted, self.max_delay)        # the server knows best
    return random.uniform(0, min(self.max_delay, self.base_delay * 2**attempt))   # full jitter
```

With the defaults (`base_delay=0.5`, `max_delay=20`, `max_attempts=4`), the upper bound of each wait
doubles:

<!-- figures: worked -->
| After attempt | Upper bound | Actual wait |
|---|---|---|
| 1st failure | 0.5 × 2⁰ = 0.5 s | uniform in [0, 0.5] |
| 2nd failure | 0.5 × 2¹ = 1 s | uniform in [0, 1] |
| 3rd failure | 0.5 × 2² = 2 s | uniform in [0, 2] |
| 4th failure | give up on this endpoint | |
<!-- /figures -->

- **Exponential**, so a struggling service gets more breathing room with each failure instead of
  a steady hammering.
- **Capped** (`max_delay`), so a long outage doesn't produce 10-minute waits.
- **Full jitter.** Imagine 10,000 clients whose requests all failed during the same one-second
  blip. With plain exponential backoff, they all retry at exactly 0.5 s, then exactly 1 s: a
  synchronised wave that knocks the recovering service over again (the **thundering herd**).
  Picking a random point in `[0, bound]` spreads the retries evenly across the window. AWS's
  "Exponential Backoff and Jitter" article is the classic reference; full jitter performed best in
  its simulations.
- **Honour `Retry-After`.** A 429 often says exactly how long to wait. The server knows its rate
  window better than your formula, so the hint wins (still capped at `max_delay`).

`sleep` is injectable (`RetryPolicy(sleep=...)`), so tests run instantly instead of waiting for
real backoff. The same pattern (inject clocks and sleeps) appears throughout the codebase.

### Don't stack retry layers

The OpenAI SDK retries by itself (`max_retries=2` by default, so up to 3 attempts per call). Under
our policy of 4 attempts, that would multiply: 4 × 3 = **12** requests for one failing call, with
two different backoff schedules interleaved. In a service with three layers each retrying 3 times
(client, gateway, SDK), one failure becomes 27 requests at the worst possible moment. So
`AIAgent` builds its client with `make_client(cfg, max_retries=0)`: one layer owns retries.

## 3. Streaming changes the rules

A stream that fails *before* its first token can be retried invisibly; the user never knew. One that
fails after the user has seen half an answer can't: a retry would print the first half again.

```python
emitted = [False]
def text_cb(delta):
    emitted[0] = True
    ...
except Exception as exc:
    if not is_retryable(exc) or emitted[0]:
        raise
```

`ResilientLLM` wraps the text callback to record whether anything was shown, and re-raises instead
of retrying once it has. A fancier option: retry and ask the model to *continue* from the partial
text, appending it as the start of the assistant message. That's harder than it sounds (the
continuation may not join smoothly, and tool-call fragments can't be continued at all).

## 4. Circuit breaker

```
closed ──(N consecutive failures)──► open ──(reset_timeout passes)──► half-open
   ▲                                                                       │
   └──────────── trial request succeeds ◄──────────────────────────────────┤
                 trial request fails ──► open again ◄──────────────────────┘
```

When a provider is down, retrying every request against it means *every* user waits through the
full backoff (about 3.5 s of sleeps plus four timeouts) before reaching the fallback. Multiply by
every request in an agent task and the agent crawls. An **open** circuit fails fast: requests skip
the endpoint immediately and go straight to the fallback.

```python
@property
def state(self):
    if self.opened_at is None:
        return "closed"
    return "half_open" if self.clock() - self.opened_at >= self.reset_timeout else "open"

def record_failure(self):
    with self._lock:
        self.failures += 1
        if self.failures >= self.failure_threshold or self.opened_at is not None:
            self.opened_at = self.clock()       # (re)open; a failed half-open trial re-opens it

def record_success(self):
    with self._lock:
        self.failures, self.opened_at = 0, None
```

- After `failure_threshold` (5) consecutive retryable failures, the circuit opens.
- After `reset_timeout` (30 s), it becomes **half-open**: exactly **one** request is let through as
  a trial; everyone else keeps failing fast until that trial reports back.
- A success closes it and resets the count. A failure while half-open re-opens it immediately,
  for another 30 s.

Two design choices to notice:

- **Only retryable failures count.** A burst of malformed requests (400s) is your bug, not the
  provider's health; it shouldn't take a healthy provider out of rotation for everyone.
- **State is derived from the clock**, not updated by a timer thread. "Open" becomes "half-open"
  simply because enough time has passed when someone asks. No background threads to manage.

### One trial, not a stampede

A naive half-open state lets *every* request through. With 200 requests queued behind an open
circuit, the moment it turns half-open all 200 hit a provider that may still be down: the breaker
turns its own recovery into a load spike (the "thundering herd"). So `allow()` admits a single
probe:

```python
def allow(self):
    with self._lock:
        state = self.state
        if state == "closed":
            return True
        if state == "open":
            return False
        now = self.clock()                      # half-open: one trial at a time
        if self._trial_started is None or now - self._trial_started >= self.reset_timeout:
            self._trial_started = now
            return True
        return False
```

Three details make it robust:

- **The trial can be lost.** If the caller holding the trial crashes or is cancelled, nobody ever
  calls `record_success`/`record_failure`. Without an expiry the breaker would refuse every request
  forever. The trial expires after `reset_timeout`, and the next caller becomes the new probe.
- **A trial can end without telling you anything.** If the trial request fails with a 400 (your
  bug, not the provider's), the provider's health is still unknown. `ResilientLLM` calls
  `release_trial()` so the next request can probe, instead of re-opening a circuit on a healthy
  provider.
- **A failed stream counts as a failure.** If a streaming trial dies after text was already shown
  (so it can't be retried, §3), `ResilientLLM` still records the failure before raising.

Production breakers sometimes admit a small *percentage* instead of one probe, which recovers
faster on high-traffic services. `test_half_open_breaker_lets_exactly_one_trial_through` (in
`tests/test_regressions.py`) checks that a second caller is refused while the trial is out, and
that an abandoned trial expires.

`test_circuit_breaker_opens_and_half_opens` drives the state machine with a fake clock.

## 5. Token bucket rate limiting

If you know your limit (some free-tier models allow ~30 requests per minute), pace yourself instead
of collecting 429s and backing off. A **token bucket** holds up to `capacity` tokens, refills at
`rate` tokens per second, and each request takes one, sleeping if the bucket is empty:

```python
def acquire(self, n=1.0):
    while True:
        with self._lock:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= n:
                self.tokens -= n
                return waited
            wait = (n - self.tokens) / self.rate
        self.sleep(wait)
        waited += wait
```

Worked example with `HERMES_RPM=30`: `from_config` sets `rate = 30/60 = 0.5` tokens per second and
`capacity = max(1, 30/10) = 3`. Starting full:

<!-- figures: worked -->
```
t=0.0s  request 1 → tokens 3→2   (no wait)
t=0.0s  request 2 → tokens 2→1   (no wait)
t=0.0s  request 3 → tokens 1→0   (no wait)        a burst of 3 is allowed
t=0.0s  request 4 → empty: wait (1-0)/0.5 = 2.0 s
t=2.0s  request 4 → tokens 1→0
...     from now on, one request every 2 s = 30 per minute on average
```
<!-- /figures -->

It allows short bursts (up to `capacity`) and enforces the average rate. Note the sleep happens
*outside* the lock, so other threads can check the bucket meanwhile. The rate is refilled lazily
from elapsed time, like the circuit breaker, with no timer thread. `test_token_bucket_paces_requests`
checks the pacing with a fake clock.

This bucket lives in one process. For a limit *shared* across 20 API servers, the bucket state must
live somewhere shared, typically Redis with an atomic script, which is a classic system-design
follow-up (lesson 38 builds per-tenant limits).

## 6. Fallback chains, and their trade-offs

Groq → Gemini → local Ollama keeps the agent working when one provider is exhausted or down. The
loop is simple: for each endpoint in order, skip it if its circuit is open, otherwise try it with
retries; if it ultimately fails, move on. If every endpoint fails, raise `AllEndpointsFailed` with
the list of what went wrong at each.

A fallback isn't free. Be ready to discuss what it costs:

- **Different models behave differently.** Your prompts and evals were tuned for the primary. The
  fallback may follow instructions differently or be weaker at tool calling. Run your eval suite
  (lesson 20) against each fallback, not just the primary.
- **Prompt caches are per provider and model.** Falling back means a cold, expensive prefill of
  the whole conversation (lesson 13).
- **Tool-calling formats and quality differ.** Mid-conversation, the fallback inherits tool calls
  in the history that it didn't make.
- **Data residency and privacy** can differ: a fallback might send user data to a provider or region
  your policy doesn't allow.

Each successful call records `fallback_used`, `attempts`, the endpoint, tokens, time to first token
and estimated cost on its tracing span (lesson 16), so you can see how often you're running on the
fallback.

## 7. Putting numbers on it: a worked failure

The primary returns 503 three times, then the fourth attempt succeeds. With jitter, the expected
sleeps are about 0.25 + 0.5 + 1.0 = 1.75 s, plus the time each failed request took. The user sees a
slightly slower response; the trace shows three `retry` events and `attempts=4`.

Now the primary is down for two hours. The first request fails four times (about 1.75 s of backoff)
and falls through to Gemini. The breaker counts every failed *attempt*, so the second request's first
failure is the fifth and opens the circuit; it too falls through. After that, requests go straight
to Gemini with no delay. Every 30 s one
request tries the primary again, finds it down, and re-opens the circuit. When the primary recovers,
the first trial succeeds and traffic returns to it. That's exactly the answer to interview
question 6.

## Interview questions

1. **Design the retry logic for an LLM gateway that serves 1,000 requests/second.** Retry only
   transient errors, exponential backoff with full jitter, honour `Retry-After`, one retry layer, a
   retry budget (e.g. retries ≤ 10% of traffic) so retries can't amplify an outage, circuit breakers
   per upstream, fallbacks.
2. **Why jitter? What happens without it?** Synchronised retries form waves that re-overload a
   recovering service (thundering herd).
3. **Which HTTP errors should you retry? Which never?** Section 1.
4. **How do you retry a streaming response?** Only before the first token is shown; afterwards,
   surface the error or retry with a "continue" prompt.
5. **How would you enforce a per-customer token budget across 20 API servers?** A shared token
   bucket per customer in Redis, updated atomically; count tokens, not requests.
6. **Your primary provider has a 2-hour outage. Walk through what your system does.** Section 7.

## Exercises

1. Add a per-request **deadline**: give up on all retries once the total time exceeds a budget.
2. Add **hedged requests**: if the primary hasn't answered within its p95 latency, send the same
   request to the fallback and take whichever answers first. What does it cost?
3. Count tokens instead of requests in the token bucket (many providers limit TPM, not just RPM).
   How do you know a request's token count before sending it?
4. Half-open admits one trial. Change it to admit a percentage (say 10% of requests) and compare
   recovery time against the single probe with a fake clock and a simulated 1,000 req/s.
5. Use `tests/fake_llm.py` to script `[503, 503, {"content": "ok"}]` and assert the result and the
   number of requests the fake server received.

Next: [Lesson 16: Observability](16-observability.md)
