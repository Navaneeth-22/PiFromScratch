# Lesson 15: Resilience: retries, circuit breakers, rate limits, fallbacks

**Code:** [`resilience.py`](../hermes_lite/resilience.py) · **Tests:** `tests/test_production.py` (lesson 15 section)

On free tiers you *will* hit 429s, 503s and timeouts, and in production at scale so will
everyone else. Every model call in Hermes Lite goes through `ResilientLLM.complete()`:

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
HERMES_FALLBACKS=gemini,ollama   # try these if the primary fails (keys must be set)
HERMES_RPM=30                    # pace requests client-side to 30/minute
```

## 1. Retry with exponential backoff and full jitter

```python
delay = random.uniform(0, min(max_delay, base * 2 ** attempt))
```

- **Exponential**, so a struggling service gets breathing room.
- **Full jitter**, so 10,000 clients that failed at the same moment don't all retry at the same
  moment (the *thundering herd*). AWS's "Exponential Backoff and Jitter" article is the classic
  reference.
- **Honour `Retry-After`**: the server knows better than your formula.
- **Retry only transient errors**: 408, 409, 429, 5xx and connection errors. A 400 means your
  request is wrong; retrying just wastes quota. A test checks a 400 is sent exactly once.
- **Don't stack retry layers.** The OpenAI SDK retries by itself (`max_retries=2` by default).
  Under our policy that would multiply: 4 × 3 = 12 attempts. We pass `max_retries=0`.

## 2. Streaming changes the rules

A stream that fails *before* its first token can be retried invisibly. One that fails after the
user has seen half an answer can't: a retry would print it twice. `ResilientLLM` tracks whether
any text was emitted and re-raises instead. (A fancier option: retry and ask the model to
*continue* from the partial text.)

## 3. Circuit breaker

```
closed ──(N consecutive failures)──► open ──(reset_timeout passes)──► half-open
   ▲                                                                       │
   └──────────── trial request succeeds ◄──────────────────────────────────┤
                 trial request fails ──► open again ◄──────────────────────┘
```

When a provider is down, retrying every request against it means every user waits through the
full backoff. An open circuit **fails fast** and sends traffic straight to the fallback. After a
cool-down, a single trial request decides whether to close it again. Only *retryable* failures
count: one malformed request shouldn't take a healthy provider out of rotation.

## 4. Token bucket rate limiting

If you know your limit (Groq free: ~30 RPM on some models), pace yourself instead of collecting
429s: a bucket holds up to `capacity` tokens, refills at `rate` per second, and each request takes
one, sleeping if the bucket is empty. Allows short bursts, enforces the average. For a *shared*
limit across processes, the bucket lives in Redis instead (a classic system-design follow-up).

## 5. Fallback chains, and their trade-offs

Groq → Gemini → local Ollama keeps the agent working when one provider is exhausted. Be ready to
discuss what it costs:
- **Different models behave differently.** Your prompts and evals were tuned for the primary.
- **Prompt caches are per provider and model.** Falling back means a cold, expensive prefill.
- **Tool-calling formats and quality differ.** The fallback model may be weaker at tools.
- **Data residency and privacy** can differ between providers.

## Interview questions

1. Design the retry logic for an LLM gateway that serves 1,000 requests/second.
2. Why jitter? What happens without it?
3. Which HTTP errors should you retry? Which should never be retried?
4. How do you retry a streaming response?
5. How would you enforce a per-customer token budget across 20 API servers?
6. Your primary provider has a 2-hour outage. Walk through what your system does.

## Exercises

1. Add a per-request **deadline**: give up on all retries once the total time exceeds a budget.
2. Add **hedged requests**: if the primary hasn't answered in p95 latency, send the same request
   to the fallback and take whichever answers first. What does it cost?
3. Count tokens instead of requests in the token bucket (many providers limit TPM, not just RPM).
