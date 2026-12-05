"""Structured outputs (lesson 14): getting reliable JSON out of a language model.

Most LLM features in production aren't chat. They're "read this ticket and
give me {category, priority, summary}". The output feeds code, so it must
parse and match a schema every time.

Three levels of enforcement, from weakest to strongest:

  prompt       Describe the schema in the prompt and hope. Works with any model.
  json_object  The provider guarantees syntactically valid JSON (not your schema).
  json_schema  The provider *constrains decoding* so only schema-valid tokens can
               be generated (lesson 13: it masks invalid tokens at each step).
               Strongest, but not every provider or model supports it.

Whatever the provider promises, **validate in your code** (pydantic here) and
**repair on failure**: send the validation errors back to the model and let it
fix its output. A validate-and-repair loop turns a 95%-reliable model into a
99.9%-reliable component, with a bounded number of retries.
"""

from __future__ import annotations

import json
import re
from typing import Literal, TypeVar

import openai
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
Mode = Literal["prompt", "json_object", "json_schema"]

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(Exception):
    def __init__(self, message: str, attempts: list[str]):
        super().__init__(message)
        self.attempts = attempts  # the raw outputs, for debugging and evals


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may have prose or ``` fences around it."""
    fenced = FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start == -1:
        return text.strip()
    # Walk to the matching closing brace, respecting strings and escapes.
    depth, in_str, escape = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return text[start:].strip()


def schema_instructions(schema: type[BaseModel]) -> str:
    return (
        "Respond with ONLY a JSON object (no prose, no code fences) that matches this JSON Schema:\n"
        + json.dumps(schema.model_json_schema(), indent=2)
    )


def _format_errors(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "\n".join(f"- {'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}" for e in exc.errors())
    return f"- {exc}"


def strict_json_schema(schema: type[BaseModel]) -> dict:
    """Make a pydantic schema acceptable to strict structured outputs.

    Strict mode (OpenAI ``"strict": true`` and similar) rejects a schema unless EVERY object has
    ``additionalProperties: false`` and lists ALL its properties as required, and it doesn't take
    ``default``. Pydantic emits none of that, so sending ``model_json_schema()`` as-is gets a 400,
    and a client that "degrades gracefully" on 400 silently never uses strict mode at all.
    """
    import copy

    def fix(node):
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for value in node.values():
                fix(value)
        elif isinstance(node, list):
            for value in node:
                fix(value)
        return node

    return fix(copy.deepcopy(schema.model_json_schema()))


FALLBACK: dict[str, Mode] = {"json_schema": "json_object", "json_object": "prompt"}


def generate_structured(
    client: openai.OpenAI,
    model: str,
    messages: list[dict],
    schema: type[T],
    mode: Mode = "json_object",
    max_attempts: int = 3,
    temperature: float | None = 0.0,
) -> T:
    """Return a validated instance of ``schema``, repairing invalid output up to max_attempts times."""
    convo = [{"role": "system", "content": schema_instructions(schema)}, *messages]
    attempts: list[str] = []

    attempt = 0
    while attempt < max_attempts:
        kwargs: dict = {"model": model, "messages": convo}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if mode == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        elif mode == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": strict_json_schema(schema), "strict": True},
            }
        try:
            response = client.chat.completions.create(**kwargs)
        except openai.BadRequestError:
            if mode == "prompt":
                raise
            # The provider rejected this response_format: step down ONE level (json_schema ->
            # json_object -> prompt) and keep validating. Doesn't use up a repair attempt.
            mode = FALLBACK[mode]
            continue
        attempt += 1

        raw = response.choices[0].message.content or ""
        attempts.append(raw)
        try:
            return schema.model_validate_json(extract_json(raw))
        except (ValidationError, ValueError) as exc:
            # The repair step: show the model its own output and exactly what was wrong.
            convo += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"That output is invalid:\n{_format_errors(exc)}\nReturn the corrected JSON object only."},
            ]

    raise StructuredOutputError(f"No valid {schema.__name__} after {max_attempts} attempts", attempts)
