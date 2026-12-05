"""Graph state: channels and reducers (lesson 63).

A graph's state is one dict shared by every node. Nodes never mutate it; they
return *updates*, and the engine merges them. How each key merges is decided by
its **reducer**:

    last value (default)   the update replaces the old value; two writes to the
                           same key in one superstep is an error (which one wins?)
    operator.add / append  lists concatenate, numbers add: safe for parallel writes
    add_messages           append chat messages, replacing any with the same id
    merge_dict             shallow dict merge

Declare the schema as a ``TypedDict`` with ``Annotated`` reducers (the same
convention LangGraph uses), or as a plain ``{key: reducer_or_None}`` dict:

    class State(TypedDict):
        question: str
        notes: Annotated[list[str], operator.add]
        messages: Annotated[list[dict], add_messages]
"""

from __future__ import annotations

import typing
from collections.abc import Callable, Mapping
from typing import Any

Reducer = Callable[[Any, Any], Any]


class InvalidUpdateError(Exception):
    """A node wrote a key that doesn't exist, or two nodes wrote one last-value key in the same superstep."""


def append(old: Any, new: Any) -> list:
    """Reducer: concatenate lists; a single non-list value is appended."""
    old = list(old or [])
    return old + (list(new) if isinstance(new, (list, tuple)) else [new])


def merge_dict(old: Any, new: Any) -> dict:
    """Reducer: shallow dict merge, new keys win."""
    return {**(old or {}), **(new or {})}


REMOVE = "__remove__"


def add_messages(old: Any, new: Any) -> list[dict]:
    """Reducer for chat histories: append messages; a message whose "id" matches an existing one replaces it
    (edit in place); {"id": X, "role": "__remove__"} deletes message X. Order is preserved."""
    out = [dict(m) for m in (old or [])]
    index = {m.get("id"): i for i, m in enumerate(out) if m.get("id") is not None}
    for m in new if isinstance(new, (list, tuple)) else [new]:
        mid = m.get("id")
        if mid is not None and mid in index:
            if m.get("role") == REMOVE:
                out[index[mid]] = {}
            else:
                out[index[mid]] = dict(m)
        elif m.get("role") != REMOVE:
            if mid is not None:
                index[mid] = len(out)
            out.append(dict(m))
    return [m for m in out if m]


def channels_from_schema(schema: type | Mapping[str, Reducer | None]) -> dict[str, Reducer | None]:
    """{key: reducer or None} from a TypedDict (reading Annotated metadata) or a plain mapping."""
    if isinstance(schema, Mapping):
        return dict(schema)
    hints = typing.get_type_hints(schema, include_extras=True)
    channels: dict[str, Reducer | None] = {}
    for key, hint in hints.items():
        reducer = next((m for m in getattr(hint, "__metadata__", ()) if callable(m)), None)
        channels[key] = reducer
    if not channels:
        raise TypeError(f"{schema!r} declares no keys")
    return channels


def apply_writes(state: dict[str, Any], writes: list[tuple[str, dict[str, Any]]],
                 channels: Mapping[str, Reducer | None]) -> dict[str, Any]:
    """Merge one superstep's writes, given as [(writer, update), ...] in a deterministic order, into a NEW state.

    Reducer keys fold every write in order. A last-value key may be written once per superstep: two writers
    is an InvalidUpdateError, because the result would depend on thread timing."""
    out = dict(state)
    last_value_writer: dict[str, str] = {}
    for writer, update in writes:
        for key, value in update.items():
            if key not in channels:
                raise InvalidUpdateError(f"{writer} wrote unknown key {key!r}; the schema has {sorted(channels)}")
            reducer = channels[key]
            if reducer is None:
                if key in last_value_writer:
                    raise InvalidUpdateError(
                        f"{last_value_writer[key]} and {writer} both wrote {key!r} in the same superstep. "
                        f"Give {key!r} a reducer (e.g. Annotated[list, operator.add]) or route so only one writes it.")
                last_value_writer[key] = writer
                out[key] = value
            else:
                out[key] = reducer(out[key], value) if key in out else _initial(reducer, value)
    return out


def _initial(reducer: Reducer, value: Any) -> Any:
    """First write to a reducer key: reduce against an empty value of the same kind, so add_messages still
    normalises and operator.add on lists still copies."""
    empty: Any = [] if isinstance(value, (list, tuple)) else {} if isinstance(value, dict) else None
    if empty is None:
        return value
    try:
        return reducer(empty, value)
    except Exception:  # noqa: BLE001 - a reducer that can't take an empty start just gets the value
        return value
