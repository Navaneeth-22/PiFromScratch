# Lesson 81: Integrating with customer systems

**Code:** [`fde/integrations.py`](../hermes_lite/fde/integrations.py) · **Tests:** `tests/test_fde.py`

A deployed AI system is mostly integration. Events arrive from the customer's tools (a new email, a
new ticket, a document uploaded), results go back (a claim created, a field updated, a note added),
and identity comes from their directory. The model call is a few lines in the middle. This lesson
covers the integration patterns that prevent the classic production incidents.

## The shape of an integration

```
customer system ──webhook (signed)──> your receiver ──enqueue──> worker ──> model, tools
      ^                                   │ verify, dedupe             │
      │                                   └─ 200 OK fast               │
      └──────────── API call (OAuth token, retries, idempotency key) ──┘
```

Three rules frame everything:

1. **Acknowledge fast, work later.** Webhook senders time out after a few seconds and retry. Verify,
   record, enqueue (lesson 39's durable queue), return 200. Never call a model inside the request.
2. **Everything is delivered at least once.** Senders retry on timeouts even when you succeeded.
   Your workers retry too. Every handler must be safe to run twice.
3. **Their system is the source of truth.** You write back through their API, with their validation,
   as a service account with the narrowest permissions that work.

## Signed webhooks

Anyone who discovers your webhook URL can POST to it. Senders sign each request with a shared
secret; you verify before trusting anything in it:

```python
header = sign_webhook(secret, body)               # sender: "t=1700000000,v1=5257a869e7..."
verify_webhook(secret, raw_body, header)          # you: raises WebhookError, or returns the timestamp
```

What `verify_webhook` gets right, and why each matters:

- **HMAC-SHA256 over `timestamp.body`**: only a holder of the secret can produce it.
- **The raw body bytes.** Verify *before* parsing JSON. Re-serialising changes whitespace or key
  order and the signature stops matching; worse, some frameworks hand you a parsed body by default.
- **Constant-time comparison** (`hmac.compare_digest`): `==` returns early at the first different
  character, which leaks how much of a guess was right through timing.
- **A timestamp tolerance** (5 minutes): a captured request can't be **replayed** next week.
- **Several secrets / several signatures**: during rotation the sender signs with old and new, and
  you accept either, so you can change secrets without downtime.

Stripe, GitHub, Slack and Shopify all use this design; their header names and formats differ, so
read the docs and write a test with a real captured request.

In FastAPI:

```python
@app.post("/webhooks/claims")
async def claims_webhook(request: Request, signature: str = Header(None, alias="X-Signature")):
    body = await request.body()                          # raw bytes
    try:
        verify_webhook(settings.webhook_secrets, body, signature)
    except WebhookError as exc:
        raise HTTPException(401, str(exc))
    event = json.loads(body)
    jobs.enqueue("process_fnol", event, idempotency_key=event["id"])   # lesson 39
    return {"ok": True}
```

## Idempotency keys

A retried "email received" event must not create two claims. Use the event's id as an
**idempotency key**: record it before doing the work, and a duplicate gets the stored result.

```python
store = IdempotencyStore(Path("idem.db"))
claim, replayed = store.run_once(event["id"], lambda: claims_api.create(fields))
```

`run_once` handles the cases that bite in production:

- **Done before** → return the stored result, `replayed=True`. Don't call the API again.
- **Running right now** (a concurrent duplicate) → raise `InProgress`; answer 409 so the sender
  retries later. Without this, two workers that receive the same event at once both create a claim.
- **Failed** → delete the claim on the key, so the sender's retry can run it again.
- **Crashed mid-run** → the `running` row goes stale after `stale_after_s` and can be taken over.

Send idempotency keys **outbound** too, when the customer's API supports them (Stripe's
`Idempotency-Key` header, or a client-generated id the API deduplicates on). If it doesn't, check
before you create ("does a claim with this email's message-id exist?").

## Calling their API: OAuth client credentials

Enterprise APIs usually use OAuth 2.0 **client credentials**: you exchange a client id and secret
for a short-lived access token (often an hour), and send it as `Authorization: Bearer ...`.

```python
def fetch():
    r = httpx.post(TOKEN_URL, data={"grant_type": "client_credentials", "scope": "claims.write"},
                   auth=(CLIENT_ID, CLIENT_SECRET))
    r.raise_for_status()
    return r.json()["access_token"], r.json()["expires_in"]

tokens = TokenCache(fetch, skew_s=60)
headers = {"Authorization": f"Bearer {tokens.get()}"}
# on a 401: tokens.invalidate(), retry once
```

`TokenCache` refreshes a minute **before** expiry (a token that expires mid-request causes
confusing intermittent 401s), and refreshes **once** when 20 workers need a token at the same
moment (single flight): `test_token_cache_refreshes_before_expiry_once` starts 20 threads and
sees exactly one fetch. Without it, a burst of workers hammers the identity provider, which may
rate-limit or lock the client.

Combine with lesson 15: retries with jitter on 429/5xx, respect `Retry-After`, a circuit breaker
around a flaky dependency, and timeouts on every call.

## Identity: SSO and service accounts

- **Users sign in with the customer's identity provider** (Okta, Microsoft Entra ID, Google) via
  **SAML** or **OIDC**. You never store their passwords. Expect this as a hard requirement from any
  enterprise security team (lesson 83).
- **Groups map to roles**: the IdP says "this user is in `claims-intake`", your app maps that to what
  they can do. Provisioning via **SCIM** lets the customer add and remove users centrally, so a
  leaver loses access the day they leave.
- **The agent acts as someone.** When it writes to the claims system, is that as the user (delegated
  OAuth, on-behalf-of) or as a service account? Delegation keeps the customer's own permissions and
  audit trail meaningful; a service account needs the narrowest scope that works and an audit log
  of which user triggered each action (lesson 83).

## Connectors and MCP

For read access to many SaaS tools (Google Drive, SharePoint, Salesforce, Jira, ServiceNow), MCP
servers (lesson 23) are increasingly the standard interface: one protocol, auth handled per server.
For writes into a system of record, a small, explicit integration with validation and idempotency
is usually still the right call: you want a reviewed list of exactly what the agent can change.

## Interview questions

1. Design the integration that turns emails into claims in a customer's claims system. What happens
   when the same email is delivered twice, or the claims API is down for an hour?
2. Why must you verify a webhook signature over the raw body? Why compare in constant time?
3. What is an idempotency key, and where do you need one in an agent that takes actions?
4. Your service gets intermittent 401s from a customer API under load. What's your first hypothesis?
5. Should an agent write to a customer's system as the user or as a service account? Trade-offs?

## Exercises

1. Build the FastAPI receiver above with `verify_webhook` and `IdempotencyStore`, and a test that
   posts the same signed event twice concurrently and gets exactly one job.
2. Add GitHub's webhook format (`X-Hub-Signature-256: sha256=<hex>` over the raw body, no timestamp)
   as `verify_github`. What does GitHub do about replays?
3. Write a mock claims API (FastAPI) that requires a bearer token, rate-limits at 10 req/s and
   returns 500 one time in 20. Make a client with `TokenCache` and lesson 15's `ResilientLLM`-style
   retries that creates 200 claims with zero duplicates.

Next: [Lesson 82: Deploying into the customer's environment](82-deployment.md)
