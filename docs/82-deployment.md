# Lesson 82: Deploying into the customer's environment

**Code:** [`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml), [`fde/preflight.py`](../hermes_lite/fde/preflight.py), `hermes-lite fde preflight` · **Tests:** `tests/test_fde.py`

Your laptop is not the customer's environment. Inside a bank's VPC the model endpoint is
different, outbound traffic goes through a proxy with an allowlist, the filesystem is read-only
except one volume, DNS resolves only internal names, and nobody on site can debug your stack trace.
Most failed go-lives fail on boring things. This lesson makes deployment predictable.

## Deployment models

| model | where your software runs | where data lives | typical customer |
|---|---|---|---|
| multi-tenant SaaS | your cloud, shared | your cloud | startups, mid-market |
| single-tenant SaaS | your cloud, dedicated instance | your cloud, isolated | enterprises wanting isolation |
| **customer cloud (VPC / "BYOC")** | **their AWS/Azure/GCP account** | **their account** | **regulated enterprises** |
| on-premises | their data centre | their data centre | government, defence, some banks |
| air-gapped | their data centre, no internet | their data centre | classified, critical infrastructure |

Further down the table means more control for the customer and more work for you: no hot fixes
from your laptop, a change window for every update, and your monitoring can't see in. The model
moves too: a provider API → the provider via **the customer's cloud account** (Azure OpenAI, AWS
Bedrock, Google Vertex AI) → a self-hosted open model (lesson 41) when nothing may leave.

Hermes Lite was built for this from lesson 0: any OpenAI-compatible endpoint is configuration
(`HERMES_BASE_URL`, `HERMES_MODEL`), state lives in files and SQLite under one directory
(`HERMES_HOME`), and the server is stateless apart from that (lesson 24).

## One image, everywhere

The [`Dockerfile`](../Dockerfile) builds one image that runs the same in every row of the table:

- **A slim, pinned base** (the official Python slim image) and dependencies installed from the lockfile
  (`uv sync --frozen`), so the image you tested is the image they run.
- **Dependencies in their own layer**, before the code is copied, so a code change rebuilds in seconds.
- **No secrets in the image.** Keys come from the environment or the customer's secret manager at
  runtime. Images get copied to registries you don't control; anything baked in leaks.
- **An unprivileged user** (uid 10001) and only `/data` and `/workspace` writable. Security teams
  check this, and container platforms like OpenShift enforce it.
- **A health check** (`/health`) so the orchestrator restarts a stuck container.
- **Configuration by environment variable**, the convention every platform understands (Kubernetes,
  ECS, Cloud Run, Azure Container Apps, docker compose).

```bash
docker build -t hermes-lite .
docker run --rm -p 8000:8000 -e HERMES_SERVER_TOKEN=change-me -e GROQ_API_KEY=... hermes-lite
docker run --rm -e ... hermes-lite fde preflight        # same image, a different command
```

The uv binary is installed from PyPI rather than copied from another registry: customer networks
often mirror PyPI and Docker Hub but block everything else. That's a real constraint, and the
reason the Dockerfile looks the way it does.

### Air-gapped

[`docker-compose.yml`](../docker-compose.yml) runs the agent next to Ollama on an `internal: true`
Docker network, which has no route to the internet. The only way in is the published port, bound to
`127.0.0.1` so the customer's reverse proxy (with their SSO) sits in front. Model weights are
loaded once (pulled on a connected machine and copied in, or from the customer's artifact store).
Things that silently need the internet and break air-gapped: package installs at startup, model
downloads on first use, telemetry, tokenizer downloads, font CDNs in a web UI. Test with the network
actually off.

## Preflight: turn "it doesn't work" into a checklist

```bash
hermes-lite fde preflight --host login.microsoftonline.com --host harbor-openai.openai.azure.com
```

Example output from a misconfigured customer VPC (the container's DNS can't resolve external names):

<!-- figures: illustrative -->
> **Illustrative.** Output from one misconfigured test machine; versions, disk space and failures differ on yours.

```
✅ python                 3.12.16
✅ sqlite fts5            3.46.1
✅ config                 provider custom, model gpt-4o, home /data/hermes
✅ home writable          /data/hermes
✅ disk                   63.4 GB free
✅ credentials            no API key needed for this provider
❌ egress login.microsoftonline.com:443   DNS lookup failed (no DNS, or the name isn't resolvable from this network)
❌ model                  APIConnectionError: Connection error. (endpoint harbor-openai.openai.azure.com)
⚠️  server token           HERMES_SERVER_TOKEN unset: `serve` will only listen on localhost

NOT READY: 2 failed, 1 warning(s)
```
<!-- /figures -->

Each check names the likely cause, in words the customer's IT team can act on:

| check | catches |
|---|---|
| config, credentials | missing env vars; says *which* variable, never prints the value |
| home writable, disk | read-only root filesystems, a volume not mounted, full disks |
| sqlite fts5 | a base image whose SQLite lacks FTS5 (session search breaks) |
| egress host:port | firewall / allowlist blocks, DNS that can't resolve external names; separates "can't reach it" from "bad key" |
| model | a real request: 401 bad key, 403 no access to this model or region, 404 wrong model or base URL, 429 quota, plus latency |
| tool calling | some deployments or model versions don't support tools; the agent needs them |
| server token | about to listen without auth |

Run it at install, after every config change, and **paste the output into every support ticket**.
It's the difference between a two-hour screen share and a two-line fix. It exits non-zero on
failure, so it also works as a deployment gate in CI or an init container.

## Operating it when you can't see it

- **Logs to stdout** in structured form; the customer ships them to *their* SIEM (Splunk, Sentinel).
  Agree what's logged: redacted prompts (lesson 78), never raw PII by default.
- **Traces** (lesson 16) exported via OTLP to their collector, or written to the data volume.
- **A support bundle command**: version, config (secrets masked), preflight output, last N errors,
  in one file the customer can review and send you.
- **Versioned releases with notes**, and an upgrade path tested from the previous version: schema
  migrations for the SQLite/Postgres state, backward-compatible config.
- **A runbook**: how to restart, rotate the API key, restore from backup, roll back, and who to call.

## Interview questions

1. A bank wants your AI product but no data may leave their Azure tenant. Walk through the deployment.
2. What changes when you go from SaaS to an air-gapped on-prem install? List what breaks.
3. Why shouldn't secrets be baked into a container image, even a private one?
4. The customer says "it doesn't work" and you have no access to their environment. What do you do?
5. How do you ship updates to 30 customers each running your software in their own VPC?

## Exercises

1. Build the image and run `hermes-lite fde preflight` inside it with your real provider, then with
   a wrong key, a wrong model name, and the network disabled (`--network none`). Check that every
   failure message tells you what to fix.
2. Add a `check_proxy` to preflight: if `HTTPS_PROXY` is set, make a request through it and report
   whether TLS interception is happening (an unexpected certificate issuer) and whether
   `SSL_CERT_FILE` points to a bundle that trusts it.
3. Write a Kubernetes manifest (Deployment, Service, Secret, PVC) for the image with a readiness
   probe on `/health`, a `securityContext` (non-root, read-only root filesystem), and preflight as an
   init container.
4. Run the compose stack, pull a small model, and verify that a container on the `internal`
   network can't reach the internet (`docker compose exec hermes python -c "import urllib.request; urllib.request.urlopen('https://example.com')"`).

Next: [Lesson 83: Security reviews and audit trails](83-security-audit.md)
