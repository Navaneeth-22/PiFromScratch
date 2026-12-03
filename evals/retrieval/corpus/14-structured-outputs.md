# Lesson 14: Structured outputs

**Code:** [`structured.py`](../hermes_lite/structured.py) · **Tests:** `tests/test_production.py` (lesson 14 section)

Most production LLM features aren't chat. They're "turn this support email into
`{category, priority, summary}`", and the output feeds code. It has to parse and match a schema
every time, not 95% of the time.

```python
class Ticket(BaseModel):
    category: Literal["bug", "feature", "question"]
    priority: int = Field(ge=1, le=5)
    summary: str

ticket = generate_structured(client, model, [{"role": "user", "content": email}], Ticket)
```

## Three levels of enforcement

| Mode | Guarantee | How it works | Support |
|---|---|---|---|
| `prompt` | none | schema described in the prompt | every model |
| `json_object` | valid JSON syntax | provider constrains output to JSON | most providers |
| `json_schema` (strict) | valid against *your* schema | **constrained decoding**: at each step, tokens that would break the schema are masked out (lesson 13) | OpenAI, some others; schema subset only |

Tool calling is the same machinery: a tool's `parameters` schema is a structured output.

## Validate and repair

Whatever the provider promises, validate in your own code and repair on failure:

```
generate → extract JSON → validate (pydantic)
   ▲                         │ invalid
   └── "That output is invalid: priority: must be ≤ 5. Return corrected JSON only." ◄┘
```

Implementation details that show up in interviews:

- **Feed back the specific errors** (`priority: Input should be less than or equal to 5`), not
  just "invalid". Models fix precise errors almost always.
- **Bound the retries** (3) and raise a typed error that carries every raw attempt, for
  debugging and evals.
- **Degrade gracefully**: if the provider rejects `response_format` (HTTP 400), fall back to
  `prompt` mode and keep validating. The test covers it.
- **`extract_json`** tolerates fences and chatter, and matches braces while respecting strings
  (`{"b": "}"}`). Weaker models wrap JSON in prose.
- **temperature 0** for extraction: you want the most likely parse, not creativity.

## Design tips

- **Enums and constraints in the schema, not just the prompt.** `Literal[...]`, `ge/le`, regex
  patterns. The schema becomes executable documentation.
- **Put a `reasoning` field first** when the task needs thought: models generate left to right, so
  `{"reasoning": "...", "answer": ...}` lets them think before committing. (Put it last and you
  get post-hoc rationalisation.)
- **Allow "unknown"**: `category: Literal[..., "unknown"]` or `Optional` fields. Forcing a choice
  when the input is ambiguous causes confident hallucinations.
- **Keep schemas small and flat.** Deeply nested optional structures are where models fail.
- **Measure** with an eval set (lesson 20): field-level accuracy per category, not just "parsed".

## Interview questions

1. How do you guarantee an LLM returns valid JSON? (Three levels + validate-and-repair.)
2. How does constrained decoding work, and what are its limits? (Token masking; schema subset;
   it guarantees *shape*, not *correctness*.)
3. A field comes back wrong 5% of the time. How do you find out which inputs, and fix it?
4. When would you use a tool call vs. a structured output?

## Exercises

1. Add `mode="json_schema"` against a provider that supports it and compare repair rates.
2. Add an `instructor`-style `generate_list(schema)` that returns `list[Ticket]` from one email
   containing several issues.
3. Track the average number of attempts per call in a trace attribute (lesson 16).
