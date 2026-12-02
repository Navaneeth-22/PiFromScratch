# Security policy

Hermes Lite runs shell commands and reads files on behalf of a language model, so security
issues matter even in a learning project.

## Reporting a vulnerability

Please **don't** open a public issue. Use GitHub's private reporting instead:
**Security → Report a vulnerability** on this repository. Include a description, the impact,
and minimal reproduction steps. Expect an acknowledgement within a week.

## In scope

- Ways untrusted content (files, tool output, MCP servers) can bypass the permission policy,
  spotlighting or secret redaction in `hermes_lite/security.py`.
- Secrets leaking into model requests, traces, the session database or exported training data.
- Path traversal out of skill folders or the workspace; injection in the HTTP server.

## Out of scope

- The agent doing what a user approved, or anything in `yolo` permission mode.
- Prompt injection that only changes the model's text, without bypassing a code-enforced control.
  (Defenses here are layered and documented as incomplete; see lesson 22.)
