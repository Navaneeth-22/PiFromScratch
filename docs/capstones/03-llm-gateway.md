# Capstone 3: An LLM gateway: reliable, observable, OpenAI-compatible

> **After Part 3** · **Time:** 2-3 weeks part-time · **Builds on lessons** 14-16 (structured
> outputs, resilience, observability), plus 24 if you've read it · **Rules:** [capstones README](README.md)

## Why this project

Every company that uses LLMs in production ends up with a gateway between its apps and the model
providers. Providers time out, rate-limit and go down. Costs need a ceiling per team. Someone has
to see what's happening. Products like LiteLLM, Portkey and Cloudflare AI Gateway exist because
this is hard to get right. You'll build one, then **break the upstream on purpose** and show that
your users barely notice.

This is the capstone that shows backend and platform skills: concurrency, failure handling,
streaming, rate limiting, metrics and tracing, with a chaos experiment to prove it works.

## What you're building

A service that speaks the OpenAI chat completions API, so any OpenAI SDK can point at it by
changing the base URL:

```python
client = OpenAI(base_url="http://localhost:8080/v1", api_key="gw-team-search-...")
client.chat.completions.create(model="fast", messages=[...], stream=True)
```

Behind it: several real providers (Groq, Gemini's OpenAI-compatible endpoint, OpenRouter, Ollama)
and a fault-injecting mock provider you write for testing. `model="fast"` is an alias that your
config maps to a fallback chain. `docker compose up` starts the gateway, a tracing backend
(Jaeger or Arize Phoenix), Prometheus and Grafana.

## Rules for this capstone

- **Allowed:** FastAPI or Starlette (or another server framework), `httpx`, `pydantic`, the
  OpenTelemetry SDK, `prometheus-client`, SQLite or Postgres, Redis (optional), k6 or Locust.
- **Not allowed:** LiteLLM, Portkey or any LLM routing/proxy library; retry libraries such as
  `tenacity` or `backoff`; the providers' SDKs inside the gateway (call the HTTP APIs with `httpx`,
  which is the point). Disable any SDK's built-in retries in your load-testing clients.

## Milestones

### M1: Pass-through proxy with streaming
Accept `/v1/chat/completions` (streaming and not), forward to a provider, return the response.
Virtual API keys: clients get gateway keys, never provider keys. Store only hashes of the keys.

**Done when**
- [ ] Streaming relays each chunk as it arrives. A test with a slow mock upstream proves the first
      chunk reaches the client before the upstream has finished.
- [ ] A client disconnecting mid-stream cancels the upstream request (test it).
- [ ] An invalid or revoked key gets a 401 in the same error format OpenAI uses.
- [ ] The official OpenAI Python SDK works against your gateway, streaming and not, as a test.

### M2: Resilience
Retries with exponential backoff and full jitter, honouring `Retry-After`, on retryable errors
only. A circuit breaker per provider (closed, open, half-open). Fallback chains per model alias.
Separate timeouts for connecting, first token and the whole request.

**Done when**
- [ ] Tests with the mock upstream cover: 429 with `Retry-After`, 500, 503, timeout before the
      first token, connection refused, 400 (must *not* be retried) and a malformed response.
- [ ] The breaker's state machine has unit tests with a fake clock, no `sleep`.
- [ ] A total retry budget stops a retry storm: when everything is failing, the gateway fails fast
      rather than multiplying traffic.
- [ ] DESIGN.md states your policy for a stream that fails *after* some chunks were sent, and the
      code follows it.

### M3: Rate limits and budgets per key
Requests per minute and tokens per minute per key (token buckets). A monthly spending cap per key,
computed from token usage and a price table.

**Done when**
- [ ] Over-limit requests get a 429 with an accurate `Retry-After`.
- [ ] Limits hold under concurrency: a test fires 100 concurrent requests at a key limited to 10
      and exactly 10 succeed.
- [ ] Token limits handle the fact that output tokens are only known afterwards. DESIGN.md
      explains your approach (reserve an estimate, then reconcile) and its trade-off.
- [ ] If you run more than one gateway replica, the limits are shared between them (Redis), or
      DESIGN.md explains clearly why you didn't and what breaks.

### M4: Structured outputs
When a request includes `response_format` with a JSON schema, validate the response. If it's
invalid, re-ask with the validation errors, up to a limit, then return a clear error.

**Done when**
- [ ] Repaired responses are valid against the schema (tests with a mock that returns broken JSON
      first, then valid JSON).
- [ ] Repair attempts are counted in cost and metrics, so a client can see what repairs cost.
- [ ] It works for providers that support native structured output and for ones that don't.

### M5: Observability
OpenTelemetry traces using the GenAI semantic conventions (`gen_ai.*` attributes), exported over
OTLP. Prometheus metrics at `/metrics`. A Grafana dashboard committed as JSON. Logs with secrets
and message content redacted, linked to traces.

**Done when**
- [ ] One request's trace shows the retries, the fallback and the provider that finally answered.
- [ ] Metrics include: request rate, error rate by cause, latency p50/p95/p99, time to first token,
      tokens and cost per key and model, retries, and breaker state per provider.
- [ ] The dashboard answers "what's wrong right now?" in under a minute. Screenshot in the README.
- [ ] A test checks that API keys and message content never appear in logs.

### M6: Chaos and load testing
Make the mock provider configurable: error rate, latency distribution, 429s, mid-stream
disconnects. Then run the experiments below.

**Done when**
- [ ] The experiments below are reproducible from one command, and the results are in RESULTS.md.

## The measurement

**Experiment 1: resilience under failure.** The primary provider fails 30% of requests (mixed 5xx,
429 and timeouts); the secondary is healthy. Run a fixed workload through: (a) a direct client
with no gateway, (b) the gateway with retries only, (c) retries + breaker + fallback.

| Setup | Success rate | p50 latency | p95 latency | Upstream requests per client request |
|---|---|---|---|---|
| Direct, no gateway | | | | 1.0 |
| Gateway, retries only | | | | |
| Gateway, full resilience | | | | |

Then a full outage of the primary for 60 seconds: plot success rate and latency over time, and
mark when the breaker opens and closes.

**Experiment 2: overhead and capacity.** With a fast mock upstream, measure the latency the gateway
adds (p50 and p99) and the throughput at which it saturates on your machine. Say which resource
ran out (CPU, connections, event loop) and how you know.

Report the number of runs and the spread for each figure.

## Stretch goals (one is needed for Portfolio-ready)
- **Semantic caching** with an embedding similarity threshold: measure the hit rate on a realistic
  workload and the rate of *wrong* hits at several thresholds.
- **Latency-aware routing:** pick the provider with the best recent p95 (or use hedged requests)
  and show the tail latency improvement.
- **Multi-replica deployment:** two or more gateway replicas behind a load balancer, with shared
  limits in Redis, and a test that the limits still hold.
- **Admin API and UI:** create and revoke keys, set budgets, and see spending per team.

## Where people get stuck
- With streaming, when do you know a request has "succeeded"? When can you no longer retry?
- Your retry and the client's SDK retry both fire. What happens to load during an outage?
- How do you count tokens for a streamed response if the provider doesn't send usage?
- Where does the token bucket live with two gateway replicas, and how do you make
  check-and-decrement atomic?
- What does the half-open state let through, and what happens if that one request is slow?

## Questions the review (and interviews) will ask
1. Draw the path of one streamed request through your gateway, including a failed attempt.
2. Which errors do you retry, which don't you, and why? What about a 400 caused by context length?
3. Why full jitter? What happens without it when a provider recovers?
4. How do your rate limits behave across replicas? What fails if Redis goes down?
5. Your resilience numbers: what did the extra upstream traffic cost, and is it worth it?
6. What does the gateway add to latency, and where does that time go?
7. How would you roll out a config change (a new fallback chain) safely?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, an OpenAI-compatible LLM gateway with multi-provider fallback, circuit
> breakers, per-key token-bucket rate limits and budget caps, JSON-schema validation with repair,
> and OpenTelemetry tracing. With **30%** injected provider failures it kept **X%** of requests
> successful (vs **Y%** direct) while adding **Z ms** median latency.

## Getting started
1. Write the mock provider first: an OpenAI-compatible fake with knobs for latency and errors.
   Every test and experiment depends on it.
2. Then M1 with streaming, tested against the mock with the real OpenAI SDK as the client.
3. Write DESIGN.md's failure policy (what's retried, when, and how often) before writing M2.
