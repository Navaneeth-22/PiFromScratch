# Lesson 83: Security reviews and audit trails

**Code:** [`fde/audit.py`](../hermes_lite/fde/audit.py), `hermes-lite fde audit verify` · **Tests:** `tests/test_fde.py`

Before an enterprise lets your system near production data, their security team reviews it. For
an AI system the review is longer than usual, because the system reads untrusted content, holds
sensitive data, and takes actions. FDEs spend real time here: answering questionnaires, joining
review calls, and changing the design when the answers aren't good enough. This lesson is the
material for those conversations, plus one artifact regulated customers always ask for: a log of
what the AI did that can't be quietly edited.

## The security review

It usually arrives as a questionnaire (often hundreds of questions, a standard one like SIG or CAIQ
plus the customer's own), followed by a call. Expect these topics, and have answers ready:

| topic | what they ask | your evidence |
|---|---|---|
| certifications | SOC 2 Type II? ISO 27001? HIPAA BAA? | reports under NDA; your company's trust centre |
| data flow | where does our data go, who sees it, how long is it kept? | the data flow diagram (lesson 78) |
| model providers | is our data used for training? retention? region? | provider enterprise terms, ZDR, region config |
| access control | SSO? MFA? roles? how is access revoked? | SAML/OIDC, SCIM, role mapping (lesson 81) |
| encryption | in transit and at rest? key management? | TLS everywhere; disk/DB encryption; customer-managed keys (KMS) if asked |
| logging and audit | can we see who did what? can logs be tampered with? | this lesson |
| AI-specific | prompt injection? data leakage between users? harmful output? | lesson 22's layers, tenant isolation, evals (lessons 20-21) |
| vulnerability management | pen tests? dependency scanning? incident response? | reports, SLAs, your incident process |
| subprocessors | which third parties touch our data? | a list: model provider, hosting, monitoring |

Three tips from experience:

- **Answer precisely and briefly.** "Prompts are sent to Azure OpenAI in Harbor's tenant (East US)
  with abuse-monitoring retention disabled; no prompt data is stored by us" beats a page of
  reassurance. Vague answers generate follow-up rounds; each round costs a week.
- **"No, but" is fine.** "We don't support customer-managed keys today; data at rest is encrypted
  with AES-256 by the cloud provider, and the deployment runs in your account, so the keys are
  yours" is an acceptable answer to many reviewers. A false "yes" discovered later ends deals.
- **Track every answer** in a shared document. The next customer asks the same 80% of questions.

### AI-specific threats to be ready for

Lesson 22 covered the defences; here is how they come up in a review:

- **Prompt injection**: "a claimant emails instructions to the AI". Show the layers: spotlighting,
  the permission policy enforced in code, validation rules (lesson 80: FNOL-007), human approval for
  consequential actions, least-privilege tools (lesson 79's authorizer).
- **Data leakage across users/tenants**: per-tenant stores and indexes, no shared caches across
  tenants (a semantic cache can leak one customer's answer to another), tests that prove it.
- **Excessive agency**: what's the worst action the agent can take? Can it be limited further? The
  OWASP Top 10 for LLM Applications is the checklist many reviewers use; read it once.
- **Auditability**: "if it changes a record, can you show who asked, what it did, and prove the log
  wasn't edited?" That's the rest of this lesson.

## A tamper-evident audit log

Ordinary application logs can be edited by anyone with write access to them, so they prove nothing
in a dispute. A **hash chain** makes tampering detectable:

```
record 1: {seq: 1, actor, action, details, prev: 000...0}  hash h1 = SHA256(record 1)
record 2: {seq: 2, actor, action, details, prev: h1}       hash h2 = SHA256(record 2)
record 3: {seq: 3, ...,                    prev: h2}       hash h3 = ...
```

Change anything in record 2 and h2 no longer matches its content; delete it and record 3's `prev`
and `seq` no longer line up. `AuditLog.verify()` walks the chain and reports the first bad record:

```python
log = AuditLog(Path("/data/audit/2026-11.jsonl"), key=os.environb[b"AUDIT_HMAC_KEY"])
log.append("user:ruth.adeyemi", "claim.create", {"claim": "CLM-1042", "source": "FNOL-003"})
log.verify()   # VerifyResult(ok=True, records=1)
```
```bash
hermes-lite fde audit verify /data/audit/2026-11.jsonl
# TAMPERED at record 3: content was modified after it was written
```

`test_audit_chain_detects_tampering` edits one value in record 3 (caught: "modified"), deletes
record 3 (caught: "deleted or reordered"), and checks that a log reopened after a restart continues
the chain correctly. It's the same idea as git commits and certificate transparency logs.

### What it doesn't protect against, and what production adds

- **Rewriting the whole file**: an attacker who can rewrite everything can recompute every hash.
  Two defences: **HMAC** with a key the attacker doesn't have (`key=`), and **anchoring**: copy the
  latest hash (`log.head`) regularly to somewhere append-only that they can't write: object storage
  with a retention lock (S3 Object Lock in compliance mode, Azure immutable blobs), or simply the
  customer's own ticketing system.
- **Truncation of the tail**: removing the last records leaves a valid shorter chain. Anchoring
  catches this too (the anchored head no longer exists).
- **Availability**: an audit log must not lose records. Write synchronously, ship to durable
  storage, alert if shipping stops.

### What to log, and what not to

`audit_callbacks(log, actor, base)` wraps the agent's callbacks so every tool call is recorded with
the user it acted for:

```python
agent = AIAgent(cfg, callbacks=audit_callbacks(log, f"user:{user.email}", ui_callbacks))
```

- **Who**: the human the agent acted for (from SSO), not just "the AI service account".
- **What**: tool name and arguments, **redacted** (lesson 22's `redact`): the test checks that an
  API token in the arguments doesn't reach the log.
- **What came back**: a SHA-256 hash and length of the result, not the result. The log proves what
  the agent saw (you can check a stored document against the hash) without becoming a second copy of
  sensitive data with its own retention problem.
- **Decisions**: when a human approves or overrides the AI (lesson 85's events), log that too. In
  regulated workflows the human decision is the one that matters legally.

Agree the retention period with the customer (insurance and finance often require 5-7 years) and
make it a separate store from debug logs, which you want to delete quickly.

## Interview questions

1. A customer's security team asks how you prevent prompt injection. Give a precise answer.
2. Design an audit trail for an agent that updates records in a regulated system. How do you make it tamper-evident?
3. Why log a hash of the tool result instead of the result itself?
4. What's the difference between SOC 2 Type I and Type II, and why do customers ask for Type II?
5. The questionnaire asks "Do you support customer-managed encryption keys?" and you don't. What do you write?

## Exercises

1. Add `anchor(path)` to `AuditLog` that appends `{"ts", "seq", "head"}` to a separate anchors file,
   and make `verify(anchors=...)` detect tail truncation. Test it by deleting the last two records.
2. Wire `audit_callbacks` into `server.py` so each API session's tool calls are logged with the
   bearer token's identity. Add an `/v1/audit/verify` admin endpoint.
3. Write answers for the ten questions in the table above for your Harbor deployment, as you would
   in a real questionnaire (two or three sentences each).
4. Read the OWASP Top 10 for LLM Applications and map each item to a defence in this course, or
   mark it as a gap.

Next: [Lesson 84: Prototypes and demos](84-prototypes-demos.md)
