# P3: Python core: functions and data

**Time:** about 40 minutes · **Practice:** [`prereqs/exercises/p3_python.py`](../../prereqs/exercises/p3_python.py) · **Check:** `uv run pytest prereqs/tests/test_p3_python.py`

The whole course is Python. Chat messages are lists of dictionaries, tool calls are dictionaries of arguments,
settings merge in layers, and results get counted, sorted and grouped. This module makes sure the core language is
automatic, so the lessons can focus on AI engineering.

**Skip test:** if you can finish the practice file in 20 minutes without looking anything up, move on to P4.

## 1. Functions

```python
def complete(prompt: str, model: str = "small", *, temperature: float = 0.7, **extra) -> str:
    ...

complete("hi")                                  # defaults fill the rest
complete("hi", "large", temperature=0.2)        # positional, then keyword
complete("hi", max_tokens=100)                  # unknown keywords land in extra as a dict
```

The parts of a signature:
- Parameters after `*` are **keyword-only**, so callers must write `temperature=0.2`. That makes calls readable and
  lets you reorder parameters safely.
- `*args` collects extra positional arguments into a tuple, and `**kwargs` collects extra keyword arguments into a
  dict. Calls can unpack too: `f(*items)` and `f(**settings)`.
- **Type hints** (`str`, `list[dict[str, str]]`, `int | None`) don't change how the code runs. They document it,
  and `mypy` checks them (P6).
- Return several values as a tuple: `return url, headers, body`, then `url, headers, body = build()`.

**The mutable default trap.** Defaults are created once, when the function is defined:

```python
def add_tag(tag, tags=[]):      # BUG: every call shares the same list
    tags.append(tag)
    return tags

add_tag("a")  # ['a']
add_tag("b")  # ['a', 'b']  <- surprise

def add_tag(tag, tags=None):    # fix: use None and create the list inside
    tags = [] if tags is None else tags
    ...
```

Functions are values: you can pass them as arguments (`sorted(items, key=len)`), store them in dicts (the tool
registry in lesson 4 maps names to functions), and return them (P5).

## 2. The four collections

| Type | Literal | Use for | Key operations |
|---|---|---|---|
| list | `[1, 2, 3]` | ordered items, duplicates allowed | `append`, `extend`, `x[0]`, `x[-1]`, `x[1:3]` |
| dict | `{"role": "user"}` | key → value lookup | `d["k"]`, `d.get("k", default)`, `d.items()`, `d.setdefault` |
| set | `{"a", "b"}` | membership, removing duplicates | `in`, `|` union, `&` intersection, `-` difference |
| tuple | `(1, "a")` | fixed groups of values, dict keys | unpacking: `a, b = pair` |

A chat conversation, the central data structure of the course:

```python
messages = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "What's 2 + 2?"},
]
messages.append({"role": "assistant", "content": "4"})
last = messages[-1]["content"]
users = [m for m in messages if m["role"] == "user"]
```

**Slicing** works on lists, tuples and strings: `x[start:stop:step]`, with the stop excluded. `x[-3:]` is the last
three items and `x[::-1]` is reversed.

## 3. Loops and comprehensions

```python
for i, msg in enumerate(messages):            # index and item
    print(i, msg["role"])
for a, b in zip(values, values[1:]):          # neighbours, without index arithmetic
    print(b - a)
for key, value in settings.items():
    ...

squares = [x * x for x in range(10)]                     # list comprehension
evens = [x for x in range(10) if x % 2 == 0]             # with a filter
lengths = {name: len(name) for name in ["ana", "bo"]}    # dict comprehension
unique_roles = {m["role"] for m in messages}             # set comprehension
```

Use a comprehension when it fits on one readable line, and a loop otherwise.

## 4. Sorting, counting and grouping

```python
sorted(words)                                   # a new sorted list
sorted(counts.items(), key=lambda kv: -kv[1])   # by count, descending
sorted(pairs, key=lambda kv: (-kv[1], kv[0]))   # by count desc, then name asc: tuples compare in order

from collections import Counter, defaultdict
Counter("the cat the hat".split()).most_common(1)   # [('the', 2)]
groups = defaultdict(list)                          # missing keys start as []
for word in words:
    groups[word[0]].append(word)
```

`key=` is how you sort by anything. Returning a tuple sorts by several things at once, which is the usual way to
break ties.

## 5. Strings

```python
name, n = "agent", 3
f"{name} ran {n} tools in {1.23456:.2f}s"   # f-strings with formatting: 'agent ran 3 tools in 1.23s'
"  Hello ".strip().lower()                  # 'hello'
"a,b,c".split(",")                          # ['a', 'b', 'c']
", ".join(["a", "b"])                       # 'a, b'
"hello world".startswith("hello")           # True
text[:40] + "..." if len(text) > 40 else text   # truncate for display
```

## 6. Truthiness and None

Empty collections, `0`, `""` and `None` are falsy; everything else is truthy. `if messages:` means "if there are
any". Compare with `None` using `is`: `if result is None:`. Watch out when 0 or an empty string is a valid value:
`value or default` replaces them too.

## Practice

Open `prereqs/exercises/p3_python.py` and implement the nine functions:
- word counting and the top-k words with tie-breaking
- chunking a list
- merging settings in layers without mutating the inputs
- grouping by a key function
- fixing the mutable default
- formatting a chat transcript
- inverting a dict
- neighbour differences with `zip`

```bash
uv run pytest prereqs/tests/test_p3_python.py -v
```

Each docstring is the specification; each test failure tells you which part you missed.

## Key takeaways

- Keyword-only parameters, `*args`/`**kwargs` and unpacking make flexible, readable APIs.
- Never use a mutable default; use `None`.
- Lists of dicts are the shape of chat conversations; know how to filter, transform and index them.
- `sorted(..., key=...)` with tuple keys, `Counter` and `defaultdict` cover most data wrangling.
- f-strings for output; `is None` for None checks.

Next: [P4: Python for real programs](p4-python-programs.md)
