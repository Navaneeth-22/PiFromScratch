"""Part 8: scaling AI systems (lessons 36-45).

capacity       traffic, concurrency, tokens/min, cost; queueing (Erlang C)
async_runner   bounded-concurrency async batches with rate limits, retries, deadlines
limiter        per-tenant RPM/TPM limits with reserve-then-settle, shared stores
fair_queue     Deficit Round Robin scheduling between tenants
jobs           durable job queue: leases, idempotency, fencing, retries, dead letters
"""
