"""Resilience (lesson 15): LLM APIs fail, and your agent must not.

Free tiers make this concrete: you WILL hit 429 rate limits, 5xx overloads
and timeouts. Production systems handle them with four standard patterns:

1. **Retry with exponential backoff and full jitter.** Wait
   ``random(0, min(cap, base * 2**attempt))``. Exponential so you back off
   from an overloaded service; jitter so a thousand clients don't retry in
   lock-step (the "thundering herd"). Honour ``Retry-After`` when the server
   sends it. Retry only what can succeed later: 408/409/429/5xx and
   connection errors. Never retry a 400 (your request is wrong) or a 401.

2. **Circuit breaker.** After N consecutive failures, stop calling the
   endpoint for a cool-down period ("open"), then let one trial request
   through ("half-open"). This fails fast instead of piling up timeouts.

3. **Client-side rate limiting (token bucket).** If you know the limit (say
   30 requests/minute), pace yourself instead of collecting 429s.

4. **Fallback chain.** If the primary provider is down or exhausted, use
   the next one (e.g. Groq -> Gemini -> local Ollama).

One subtlety with streaming: once tokens have been shown to the user, a
retry would show them twice. We only retry a stream that failed before its
first token; after that, the error propagates.
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import openai

from hermes_lite.config import PROVIDERS, Config, make_client
from hermes_lite.llm import Completion, complete
from hermes_lite.tracing import get_tracer, price_per_million

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in RETRYABLE_STATUS
    return False


def retry_after_seconds(exc: Exception) -> float | None:
    """Read the Retry-After header (seconds form) from a rate-limit response."""
    response = getattr(exc, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay: float = 0.5
    max_delay: float = 20.0
    sleep: Callable[[float], None] = time.sleep  # injectable, so tests don't wait

    def delay(self, attempt: int, exc: Exception) -> float:
        hinted = retry_after_seconds(exc)
        if hinted is not None:
            return min(hinted, self.max_delay)
        return random.uniform(0, min(self.max_delay, self.base_delay * 2**attempt))  # full jitter


class CircuitOpenError(Exception):
    pass


@dataclass
class CircuitBreaker:
    failure_threshold: int = 5
    reset_timeout: float = 30.0
    clock: Callable[[], float] = time.monotonic
    failures: int = 0
    opened_at: float | None = None
    _trial_started: float | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.reset_timeout else "open"

    def allow(self) -> bool:
        """Closed: yes. Open: no. Half-open: yes for exactly ONE caller (the trial request); every
        other caller is refused until the trial succeeds or fails. Letting all waiting callers
        through at once would hammer a service that may still be down. A trial that never reports
        back (its caller crashed) expires after reset_timeout, so the breaker can't get stuck."""
        with self._lock:
            state = self.state
            if state == "closed":
                return True
            if state == "open":
                return False
            now = self.clock()
            if self._trial_started is None or now - self._trial_started >= self.reset_timeout:
                self._trial_started = now
                return True
            return False

    def release_trial(self) -> None:
        """The trial ended without telling us anything about health (e.g. our request was invalid)."""
        with self._lock:
            self._trial_started = None

    def record_success(self) -> None:
        with self._lock:
            self.failures, self.opened_at, self._trial_started = 0, None, None

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            self._trial_started = None
            if self.failures >= self.failure_threshold or self.opened_at is not None:
                self.opened_at = self.clock()  # (re)open; a failed half-open trial re-opens it


class TokenBucket:
    """Allow ``rate`` requests per second on average, with bursts up to ``capacity``."""

    def __init__(self, rate: float, capacity: float | None = None, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.rate, self.capacity = rate, capacity or max(1.0, rate)
        self.tokens, self.clock, self.sleep = self.capacity, clock, sleep
        self.last = clock()
        self._lock = threading.Lock()

    def acquire(self, n: float = 1.0) -> float:
        """Take n tokens, sleeping if needed. Returns how long we waited."""
        waited = 0.0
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


@dataclass
class Endpoint:
    name: str
    client: openai.OpenAI
    model: str
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    limiter: TokenBucket | None = None


class AllEndpointsFailed(Exception):
    pass


class ResilientLLM:
    """Retries, circuit breaking, rate limiting and fallback, behind one ``complete()``."""

    def __init__(self, endpoints: list[Endpoint], policy: RetryPolicy | None = None):
        if not endpoints:
            raise ValueError("need at least one endpoint")
        self.endpoints = endpoints
        self.policy = policy or RetryPolicy()

    @property
    def model(self) -> str:
        return self.endpoints[0].model

    @classmethod
    def from_config(cls, cfg: Config, client: openai.OpenAI | None = None) -> ResilientLLM:
        """Primary endpoint from cfg, plus fallbacks listed in HERMES_FALLBACKS (e.g. "gemini,ollama")."""
        import os

        rpm = float(os.environ.get("HERMES_RPM", "0"))
        limiter = TokenBucket(rpm / 60, capacity=max(1.0, rpm / 10)) if rpm > 0 else None
        endpoints = [Endpoint(cfg.provider, client or make_client(cfg, max_retries=0), cfg.model, limiter=limiter)]
        for name in filter(None, (n.strip() for n in os.environ.get("HERMES_FALLBACKS", "").split(","))):
            preset = PROVIDERS.get(name)
            if not preset or name == cfg.provider:
                continue
            key = os.environ.get(preset.key_env, "") if preset.key_env else "not-needed"
            if not key:
                continue  # no key for this fallback: skip it rather than fail later
            fb_client = openai.OpenAI(base_url=preset.base_url, api_key=key, max_retries=0)
            endpoints.append(Endpoint(name, fb_client, os.environ.get(f"HERMES_{name.upper()}_MODEL", preset.default_model)))
        return cls(endpoints)

    def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        stream: bool = False,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
        extra: dict | None = None,
    ) -> Completion:
        tracer = get_tracer()
        errors: list[str] = []
        with tracer.span("llm.chat", **{"gen_ai.operation.name": "chat", "gen_ai.request.model": self.model, "stream": stream}) as span:
            for endpoint in self.endpoints:
                if not endpoint.breaker.allow():
                    errors.append(f"{endpoint.name}: circuit open")
                    span.event("circuit_open", endpoint=endpoint.name)
                    continue
                for attempt in range(self.policy.max_attempts):
                    started = time.time()
                    first_token: list[float] = []
                    emitted = [False]

                    def text_cb(delta: str, first_token=first_token, emitted=emitted) -> None:
                        if not first_token:
                            first_token.append(time.time())
                        emitted[0] = True
                        if on_text:
                            on_text(delta)

                    try:
                        if endpoint.limiter:
                            waited = endpoint.limiter.acquire()
                            if waited:
                                span.event("rate_limited_locally", waited_s=round(waited, 2))
                        result = complete(endpoint.client, endpoint.model, messages, tools, stream, text_cb, on_reasoning, extra)
                    except Exception as exc:  # noqa: BLE001
                        # Not retryable (400, 401, bad schema...): the request is wrong, not the
                        # service, so don't count it against the endpoint's health. And a stream
                        # that already showed text can't be retried without duplicating it.
                        if not is_retryable(exc):
                            endpoint.breaker.release_trial()  # says nothing about the service's health
                            raise
                        if emitted[0]:
                            endpoint.breaker.record_failure()  # the service did fail, mid-stream
                            raise
                        endpoint.breaker.record_failure()
                        status = getattr(exc, "status_code", type(exc).__name__)
                        errors.append(f"{endpoint.name}: {status}")
                        if attempt == self.policy.max_attempts - 1 or not endpoint.breaker.allow():
                            span.event("endpoint_failed", endpoint=endpoint.name, error=str(status))
                            break
                        delay = self.policy.delay(attempt, exc)
                        span.event("retry", endpoint=endpoint.name, status=str(status), wait_s=round(delay, 2))
                        self.policy.sleep(delay)
                        continue

                    endpoint.breaker.record_success()
                    price_in, price_out = price_per_million()
                    tokens_in = result.prompt_tokens or 0
                    tokens_out = result.completion_tokens or 0
                    span.set(**{
                        "endpoint": endpoint.name,
                        "gen_ai.response.model": endpoint.model,
                        "gen_ai.usage.input_tokens": tokens_in,
                        "gen_ai.usage.output_tokens": tokens_out,
                        "usage_reported": result.prompt_tokens is not None,
                        "finish_reason": result.finish_reason,
                        "tool_calls": len(result.tool_calls),
                        "attempts": len(errors) + 1,
                        "fallback_used": endpoint is not self.endpoints[0],
                        "ttft_s": (first_token[0] - started) if first_token else None,
                        "cost_usd": (tokens_in * price_in + tokens_out * price_out) / 1e6,
                    })
                    return result
            raise AllEndpointsFailed("; ".join(errors) or "no endpoint available")
