# Lesson 84: Prototypes and demos

**Code:** [`fde/demo.html`](../hermes_lite/fde/demo.html), served at `/demo` by [`server.py`](../hermes_lite/server.py) · **Tests:** `tests/test_fde.py`

Customers decide with their eyes. A working prototype on *their* data, shown live, does more in
twenty minutes than a month of slides. It's also the moment most engagements stall, when the demo
that wowed the room turns out to need six months of work to be real. This lesson covers building
demos fast, running them well, and making sure a good demo leads to a pilot rather than a promise
you can't keep.

## The fastest UI is one file

`hermes-lite serve` now serves a small browser UI at `/demo`:

```bash
export HERMES_SQL_DB=~/harbor/harbor.db HERMES_SQL_BLOCKED_COLUMNS=policyholders.ssn,policyholders.date_of_birth
HERMES_SERVER_TOKEN=demo-token hermes-lite serve
open http://127.0.0.1:8000/demo         # paste the token, click a sample question
```

It's one HTML file with no build step and no dependencies, and it uses exactly the API a real
integration would: `POST /v1/sessions`, then `POST /v1/sessions/{id}/messages` and read the
Server-Sent Events stream (lesson 24). Things worth copying from it:

- **Show the work.** Tool calls appear as they happen (`⚡ sql_query SELECT ...` then `↳ result`).
  The audience sees an agent look things up and reason, which builds more trust than a spinner
  followed by an answer, and makes failures understandable instead of mysterious.
- **Sample questions as buttons.** Rehearsed, known-good questions (`SAMPLES` at the top of the
  script) keep the demo on the golden path and save typing in front of an audience.
- **`fetch` + a stream reader, not `EventSource`**: `EventSource` can't send a POST body or an
  `Authorization` header. The parser splits on blank lines, exactly as the SSE format specifies.
- **Every model or tool string goes in via `textContent`, never `innerHTML`.** Model output is
  untrusted (lesson 22). An email containing `<img src=x onerror=...>` must render as text, not run
  in the claims director's browser. `test_demo_page_is_served` checks the page doesn't render
  markdown into `innerHTML`.
- **Latency shown** after each answer, because someone will ask.

For richer internal tools, Streamlit or Gradio get you a form-and-table UI in an afternoon; for
anything customer-facing that lives on, build in the customer's front-end stack or your product's.
Match the tool to the lifetime of the thing.

## Prototype on their data, in days

A prototype answers one question: **can this work on their data?** Rules:

1. **Their data, from day one.** A demo on public sample data proves nothing to them and hides every
   problem from lesson 77. A sanitised export of 50 real documents is enough.
2. **One workflow, end to end, thinly.** Email in → fields out → shown next to the source. Not
   five features at 20%.
3. **Measure from the start.** Even a 20-document gold set (lesson 80) beats impressions. "It got 17
   of 20 right, and here are the three it missed" is a credible prototype readout.
4. **Hardcode freely; write down what you hardcoded.** The prototype can have the policy lookup
   mocked. The list of mocks *is* the pilot plan.

## Running a demo

**Before:**

- Know the audience. Executives: outcome and numbers (lesson 76's business case), 10 minutes, one
  wow moment. Team leads and users: their workflow, their edge cases, their questions. IT and
  security: the architecture and data flow (lessons 78, 82, 83).
- Write a **script**: the 3-5 questions or documents you'll show, in order, each making one point.
  Rehearse it twice, end to end, on the machine and network you'll use.
- **Plan for failure.** Live models are nondeterministic and APIs have outages. Have a recording of
  the golden path, and pre-run results you can show if the network dies. Warm up the model
  (the first call is often slower) right before you start.
- Check the boring things: screen resolution, font size (zoom to 150%), notifications off, test
  data with no real PII on screen.

**During:**

- **Start with their problem**, in their words, with their numbers: "9,000 emails a month, 14
  minutes each." Then show it solved.
- **Show one real failure on purpose**, and what happens: "This email has no policy number; the
  system flags it and sends it to a handler." A demo where everything is perfect makes experienced
  people suspicious. Showing the failure path builds trust.
- **Let them drive.** When the claims director asks to try his own question, let him, after the
  script. Their question going right is worth ten of yours; going wrong, handled calmly
  ("good one, let me see why... this is the kind of case we'd tune in the pilot"), is fine too.
- **Write down every request.** Don't promise in the room. "Great idea, I'll add it to the list
  for the pilot scope" (lesson 76) is the answer to nearly everything.

**After:**

- Send a one-page summary within a day: what you showed, what worked, what didn't, what they
  asked for, and the proposed next step with a date.

## From demo to pilot: avoid the demo trap

A demo shows what's possible on the golden path. Production needs the other 95%: messy inputs,
integrations, security review, monitoring, users who weren't in the room. The classic failure is a
sponsor who saw the demo believing it's nearly done. Prevent it explicitly:

> "What you saw runs on 50 sample emails with the policy lookup mocked. To run it on live email we
> need: mailbox access (IT, ~2 weeks), read-only database access (Kenji), the security review (Sam,
> ~3 weeks), and a 6-week pilot with 20 handlers. Here's the plan."

That sentence, said in the demo meeting, sets expectations that the pilot can meet.

## Interview questions

1. You have one week to show a skeptical customer that AI can help their contract review team.
   What do you build, and what do you show?
2. Your live demo breaks in front of the customer's CEO. What do you do?
3. Why show tool calls and intermediate steps in an agent demo?
4. A prospect loved the demo and asks when it can go live. It ran on 30 hand-picked documents. What do you say?
5. What's wrong with rendering model output as HTML in a demo UI?

## Exercises

1. Run the demo against the Harbor database with a free model. Edit `SAMPLES` to five questions
   that tell a story for Marcus Bell: from a simple count, to a join, to a refusal on restricted data.
2. Add a "sources" panel to `demo.html` that shows the last `sql_query` SQL and its row count in a
   side box, so the business user can see exactly where a number came from.
3. Write the demo script for Dana Whitlock (COO, 10 minutes) and for Ruth Adeyemi (intake team lead,
   30 minutes). What's different?
4. Record a 3-minute screen capture of the golden path as your backup.

Next: [Lesson 85: Pilots, adoption and stakeholders](85-pilots-adoption.md)
