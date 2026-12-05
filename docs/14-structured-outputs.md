# Lesson 14: Structured outputs

**Code:** [`structured.py`](../hermes_lite/structured.py) · **Tests:** `tests/test_production.py` (lesson 14 section)

Most production LLM features aren't chat. They're "turn this support email into
`{category, priority, summary}`", "extract the line items from this invoice", "decide which of
these five tools to route to". The output feeds code, not a person, so it has to parse and match a
schema *every time*, not 95% of the time. This lesson builds a small, complete structured-output
layer: schema definition, three levels of provider enforcement, a validate-and-repair loop, and
graceful degradation.

## What you'll learn

- Why "ask for JSON" fails in production, and the specific ways it fails.
- The three levels of enforcement providers offer, and how constrained decoding works.
- How a validate-and-repair loop turns a 95%-reliable model into a ~99.9%-reliable component.
- How to extract JSON from messy replies correctly (it's harder than a regex).
- Schema design choices that change accuracy: field order, enums, "unknown".
- When to use structured outputs and when to use tool calls.

## 1. The task and the API

```python
from typing import Literal
from pydantic import BaseModel, Field

class Ticket(BaseModel):
    category: Literal["bug", "feature", "question"]
    priority: int = Field(ge=1, le=5)
    summary: str

ticket = generate_structured(client, model, [{"role": "user", "content": email}], Ticket)
ticket.priority   # an int between 1 and 5, guaranteed, or an exception
```

The schema is a **Pydantic model**, which gives you three things from one definition:

1. **A JSON Schema** (`Ticket.model_json_schema()`) to show the model or send to the provider.
2. **A validator** (`Ticket.model_validate_json(raw)`) that checks types, enums and constraints,
   with precise error messages.
3. **A typed Python object** for the rest of your code: `ticket.category` autocompletes, and mypy
   checks it.

The caller never sees raw text. It gets a valid `Ticket` or a `StructuredOutputError`.

## 2. How "just ask for JSON" fails

With only a prompt ("Respond in JSON with fields category, priority, summary"), real models
produce, at some low but non-zero rate:

| Failure | Example |
|---|---|
| prose around the JSON | `Sure! Here's the ticket: {...} Let me know if...` |
| code fences | the JSON wrapped in a triple-backtick `json` block |
| invalid syntax | trailing commas, single quotes, unescaped newlines in strings |
| truncation | the reply hits `max_tokens` mid-object (`finish_reason="length"`, lesson 1) |
| wrong types | `"priority": "high"` or `"priority": "3"` |
| values outside the schema | `"category": "complaint"`, `"priority": 7` |
| missing or extra fields | no `summary`; an invented `"urgency"` field |

At 10,000 calls a day, a 2% failure rate is 200 broken records a day. Each failure needs handling,
and the right handling depends on the kind of failure.

## 3. Three levels of enforcement

| Mode | Guarantee | How it works | Support |
|---|---|---|---|
| `prompt` | none | the schema is described in the system prompt | every model |
| `json_object` | valid JSON *syntax* | the provider constrains output to some JSON object | most providers |
| `json_schema` (strict) | valid against *your* schema | **constrained decoding** | OpenAI and some others; a subset of JSON Schema |

In code, the mode only changes the request's `response_format`:

```python
if mode == "json_object":
    kwargs["response_format"] = {"type": "json_object"}
elif mode == "json_schema":
    kwargs["response_format"] = {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": strict_json_schema(schema), "strict": True},
    }
```

Note `strict_json_schema(schema)`, not `schema.model_json_schema()`. Strict mode rejects a schema unless
every object sets `additionalProperties: false` and lists *all* its properties in `required`, and it
doesn't accept `default`. Pydantic emits none of that, so sending its schema as-is gets a 400 on every
call. The original version of this code did exactly that, and because the client degrades on 400 (§5),
nothing ever failed: strict mode was silently never used. `strict_json_schema` deep-copies the pydantic
schema and fixes every object node:

```python
def fix(node):
    if isinstance(node, dict):
        node.pop("default", None)
        if node.get("type") == "object" and "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node["properties"])     # optional fields become required...
        ...
```

...which raises a modelling question: how do you express an optional field when everything is required?
Make it nullable (`str | None`, emitted as `anyOf: [{type: string}, {type: null}]`) and let the model
write `null`. This is the convention OpenAI documents for strict mode.

In every mode, the schema also goes into the system prompt (`schema_instructions`), because even
with enforcement the model writes better values when it knows what the fields mean.

### How constrained decoding works

Recall lesson 13: at each step the model outputs a probability for every token, and the server
samples one. With a schema, the server tracks where it is in the JSON grammar and, **before
sampling, sets the probability of every token that would break the schema to zero.** After
`{"category": "`, only tokens that can begin `bug`, `feature` or `question` remain possible. After
`"priority": `, only digits 1-5. The output can't be invalid because invalid tokens are never
sampled.

Its limits are worth knowing for interviews:

- **Shape, not correctness.** It guarantees `priority` is 1-5, not that 4 is the *right* priority.
- **Schema subset.** Strict modes support a restricted JSON Schema (often: all fields required,
  no `additionalProperties`, limited `pattern` and `format` support, depth limits). Complex
  Pydantic models may be rejected.
- **Quality can drop.** Forcing a model away from tokens it "wanted" can produce worse content
  than letting it write freely and repairing; measure on your task.
- **Provider-specific.** Not every OpenAI-compatible server supports it, which is why the code
  must degrade (section 5).

Tool calling uses the same machinery: a tool's `parameters` schema *is* a structured output. Many
providers implement strict tool arguments with the same constrained decoding.

## 4. Validate and repair

Whatever the provider promises, **validate in your own code** and repair on failure:

```
generate → extract JSON → validate (pydantic) ──valid──► return Ticket
   ▲                         │ invalid
   └── "That output is invalid: - priority: Input should be less than or equal to 5
        Return the corrected JSON object only." ◄┘
```

```python
convo = [{"role": "system", "content": schema_instructions(schema)}, *messages]
for _ in range(max_attempts):
    response = client.chat.completions.create(**kwargs)
    raw = response.choices[0].message.content or ""
    attempts.append(raw)
    try:
        return schema.model_validate_json(extract_json(raw))
    except (ValidationError, ValueError) as exc:
        convo += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"That output is invalid:\n{_format_errors(exc)}\nReturn the corrected JSON object only."},
        ]
raise StructuredOutputError(f"No valid {schema.__name__} after {max_attempts} attempts", attempts)
```

The details that make it work (and that interviews ask about):

- **The model sees its own output.** The invalid reply is appended as an assistant message, so the
  repair is a correction ("change priority to a valid value"), not a fresh attempt that may fail
  differently.
- **Specific errors, not "invalid".** `_format_errors` turns Pydantic's errors into one line per
  field: `- priority: Input should be less than or equal to 5`, `- category: Input should be 'bug',
  'feature' or 'question'`. Models fix precise errors almost always on the first repair.
- **Bounded retries** (3 by default). If the third attempt fails, something is wrong with the
  input, the schema or the model, and retrying forever just burns money.
- **A typed error carrying every raw attempt.** `StructuredOutputError.attempts` lets the caller
  log them, show them in a trace, or add them to an eval set. Never throw away the evidence of a
  failure.
- **temperature 0** by default: for extraction you want the most likely parse, not creativity.

Why does this reach ~99.9%? If the first attempt fails 5% of the time and a repair with precise
errors succeeds, say, 95% of the time, two repairs leave about 0.05 × 0.05 × 0.05 ≈ 0.01% failures,
assuming failures are independent. They aren't fully (a genuinely ambiguous input fails
repeatedly), which is exactly what the `attempts` record helps you find.

Costs: each repair is another request with a longer conversation, so latency and cost on the
failure path roughly double or triple. Track the attempt count (exercise 3): a rising average is an
early warning that a model or prompt change hurt.

## 5. Degrade gracefully

```python
FALLBACK = {"json_schema": "json_object", "json_object": "prompt"}

attempt = 0
while attempt < max_attempts:
    ...
    try:
        response = client.chat.completions.create(**kwargs)
    except openai.BadRequestError:
        if mode == "prompt":
            raise
        mode = FALLBACK[mode]   # step down ONE level and keep validating
        continue                # doesn't use up a repair attempt
    attempt += 1
```

Not every OpenAI-compatible server accepts `response_format`. Instead of failing, a 400 steps down
**one** level: `json_schema` → `json_object` → `prompt`. Validation and repair still guarantee the
result in every mode. Two details matter:

- **One level, not straight to prompt.** A server that rejects strict schemas often still supports
  JSON mode, which is far more reliable than prompting alone. Jumping to `prompt` throws that away.
- **Degrading isn't a repair attempt.** The counter only increments after a response arrives, so a
  provider that needs two step-downs still gets all `max_attempts` repairs. A 400 that has nothing to
  do with `response_format` (a too-long prompt) still surfaces, from `prompt` mode, after at most two
  extra requests.

In production, log every step-down: a silent degrade is how the strict-schema bug above stayed
invisible. `test_structured_output_degrades_when_json_mode_unsupported` and
`test_structured_output_steps_down_one_mode_at_a_time` cover both paths.

## 6. Extracting JSON correctly

Weaker models (and prompt mode) wrap JSON in prose or fences. `extract_json`:

1. If there's a triple-backtick fence (with or without a `json` tag), take its contents.
2. Find the first `{`.
3. Walk forward counting braces **while tracking whether it's inside a string and whether the
   previous character was a backslash**, and stop at the brace that closes the first one.

Why not a regex like `\{.*\}`? Greedy matching swallows everything up to the *last* brace in the
reply, including trailing prose with braces in it. Non-greedy `\{.*?\}` stops at the first `}`,
which breaks on nested objects. And either breaks on `{"note": "use } carefully"}`, where the brace
is inside a string. A tiny state machine gets all three right. `test_extract_json_handles_fences_and_prose`
covers fences, chatter and braces inside strings.

## 7. Schema design that improves accuracy

- **Enums and constraints in the schema, not just the prompt.** `Literal[...]`, `Field(ge=, le=)`,
  regex `pattern`. The schema becomes executable documentation: it's both what the model is told
  and what the validator enforces.
- **Put a `reasoning` field first** when the task needs thought. Models generate left to right, so
  `{"reasoning": "...", "answer": ...}` lets them think before committing. Put it *last* and you get
  post-hoc rationalisation of an answer already written.
- **Allow "unknown".** `category: Literal["bug", "feature", "question", "unknown"]` or
  `Optional` fields. Forcing a choice when the input is ambiguous causes confident hallucinations,
  and you can't distinguish them from real answers later.
- **Describe fields.** `Field(description="1 = cosmetic, 5 = data loss or outage")` goes into the
  JSON Schema, and the model reads it. Many accuracy problems are definition problems.
- **Keep schemas small and flat.** Deeply nested optional structures are where models fail. Split
  a complex extraction into two calls if needed.
- **Measure** with an eval set (lesson 20): field-level accuracy per category, not just "parsed".
  A 100% parse rate with 70% correct priorities is a broken feature.

## 8. Tool call or structured output?

| Use a structured output when | Use a tool call when |
|---|---|
| the JSON *is* the result (extraction, classification) | the JSON is a request for an *action* |
| you call the model specifically to get data | the model decides *whether* and *which* action to take |
| one fixed schema per call | several possible tools, or none |

Under the hood they're the same capability. Some teams even implement extraction as a single
forced tool call, which works on providers that support strict tool schemas but not
`response_format`.

## Interview questions

1. **How do you guarantee an LLM returns valid JSON?** Three levels (prompt, JSON mode, strict
   schema with constrained decoding) plus validate-and-repair in your own code with bounded
   retries and a typed error.
2. **How does constrained decoding work, and what are its limits?** Token masking against a
   grammar at each sampling step; supports a schema subset; guarantees *shape*, not *correctness*.
3. **A field comes back wrong 5% of the time. How do you find out which inputs, and fix it?** Build
   a labelled eval set, measure field-level accuracy, slice by input type, read the failures; then
   fix the definition (field description, enum, "unknown"), add a reasoning field, or add examples.
4. **When would you use a tool call vs a structured output?** See section 8.

## Exercises

1. Add `mode="json_schema"` against a provider that supports it and compare repair rates with
   `json_object` on 50 inputs.
2. Add an `instructor`-style `generate_list(schema)` that returns `list[Ticket]` from one email
   containing several issues. (Hint: wrap it in a model with a `tickets: list[Ticket]` field.)
3. Track the average number of attempts per call in a trace attribute (lesson 16).
4. Add a `reasoning: str` field first in `Ticket`, then last, and compare priority accuracy on a
   small labelled set.
5. Make `generate_structured` check `finish_reason == "length"` and, instead of a repair, retry
   with a higher `max_tokens`. Why is a repair the wrong response to truncation?

Next: [Lesson 15: Resilience](15-resilience.md)
