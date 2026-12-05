# P15: Python internals, performance and interview classics

**Time:** about 75 minutes · **Practice:** [`prereqs/exercises/p15_internals.py`](../../prereqs/exercises/p15_internals.py) · **Check:** `uv run pytest prereqs/tests/test_p15_internals.py`

Python coding rounds for AI engineering roles rarely ask about obscure syntax. They ask whether you understand the
language well enough not to write subtle bugs, and whether you know what things cost. "What does this print?"
questions test the object model. "Make it faster" questions test complexity, data structures and profiling. "Design a
class that behaves like a built-in" tests the data model. This module covers those areas and ends with the classic
problems (LRU cache, top-k, two-sum) in idiomatic Python.

**Skip test:** you can explain why a mutable default argument is shared, the difference between `is` and `==`, the
`__eq__`/`__hash__` contract, the complexity of `x in list` vs `x in set`, and what `except*` does.

## What you'll learn

- Names, objects and references; mutability; how arguments are passed.
- Identity vs equality; shallow vs deep copy.
- The data model: dunder methods that make a class behave like a built-in, and `NotImplemented`.
- Hashing: the `__eq__`/`__hash__` contract, and why mutable objects shouldn't be keys.
- Complexity of built-in operations; choosing data structures.
- Memory: reference counting, the cycle collector, `__slots__`, `weakref`, `tracemalloc`.
- Profiling and speeding up: `cProfile`, `timeit`, vectorisation, the right algorithm first.
- Exceptions: EAFP, chaining, exception groups and `except*`.
- The classics: LRU cache, top-k frequent, two-sum, and "what does this print?".

## 1. Names point to objects

Assignment never copies. It binds a name to an object:

```python
a = [1, 2]
b = a              # same list, two names
b.append(3)
a                  # [1, 2, 3]
```

Function arguments are passed the same way ("call by object reference"). A function can *mutate* a list you pass in,
but rebinding the parameter (`items = [...]`) doesn't affect the caller.

**The mutable default argument.** Defaults are evaluated **once**, when the `def` runs:

```python
def add_message(msg, history=[]):   # one list, created at definition time, shared by every call
    history.append(msg)
    return history

add_message("hi")                   # ['hi']
add_message("there")                # ['hi', 'there']  <- surprise: conversations leak into each other

def add_message(msg, history=None):
    if history is None:
        history = []
    ...
```

In an agent server this bug means users see each other's messages. It's the most-asked Python gotcha.

**Identity vs equality.** `==` calls `__eq__` (same value). `is` checks the same object. Use `is` only for singletons:
`None`, `True`/`False`, sentinels. `256 is 256` may be True because CPython caches small ints, but never rely on it.

**Copies.** `list(x)`, `x[:]`, `x.copy()` and `copy.copy(x)` are *shallow*: a new outer container, the same inner
objects. Nested config dicts need `copy.deepcopy`, or functions that build new dicts instead of mutating
(`deep_merge` in the practice file).

## 2. The data model: making objects behave like built-ins

Python's syntax maps to "dunder" methods:

| You write | Python calls |
|---|---|
| `len(v)`, `v[i]`, `for x in v`, `x in v` | `__len__`, `__getitem__`, `__iter__`, `__contains__` |
| `v + w`, `v * 2`, `2 * v` | `__add__`, `__mul__`, `__rmul__` (when the left side returns NotImplemented) |
| `v == w`, `hash(v)`, `abs(v)`, `bool(v)` | `__eq__`, `__hash__`, `__abs__`, `__bool__` (falls back to `__len__`) |
| `repr(v)` / `str(v)` | `__repr__` (for developers: unambiguous) / `__str__` (for users) |
| `with v:`, `v(...)`, `v.x` | `__enter__`/`__exit__`, `__call__`, `__getattr__` (only when normal lookup fails) |

Return `NotImplemented` (not `False`, and don't raise) from binary methods when you don't handle the other type. Python
then tries the reflected method on the other operand, and finally falls back to identity for `==` or raises
`TypeError` for `+`. That's how `2 * v` reaches `Vector.__rmul__`.

## 3. Hashing

Dicts and sets find keys by `hash()` first, then confirm with `==`. The contract:

- **If `a == b`, then `hash(a) == hash(b)`.** Break it and lookups silently fail.
- Defining `__eq__` sets `__hash__` to `None` (unhashable) unless you define `__hash__` too.
- Hash only immutable state. If an object's hash changes while it's in a set, it gets lost in the wrong bucket.
  That's why lists are unhashable and tuples (of hashables) are hashable.

A good recipe: `__hash__` returns `hash(tuple_of_the_fields___eq___compares)`. Frozen dataclasses generate exactly this.

## 4. What things cost

| Operation | list | dict / set | deque |
|---|---|---|---|
| index `x[i]` | O(1) | n/a | O(n) in the middle |
| append / pop at end | O(1) amortised | add O(1) average | O(1) both ends |
| insert / pop at front | **O(n)** | n/a | O(1) |
| `x in c` | **O(n)** | O(1) average | O(n) |
| sort | O(n log n) (Timsort, stable) | n/a | n/a |

Things that turn O(n) into O(n²):
- `if x in some_list` inside a loop. Make a set once.
- `list.pop(0)` as a queue. Use `collections.deque`.
- String building with `+=` in a loop. Collect the pieces and `"".join` them.
- Repeated `sorted(...)[:k]` when `heapq.nsmallest/nlargest(k, ...)` costs O(n log k).

Other tools worth knowing: `Counter` (counting, `most_common`), `defaultdict` (grouping), `OrderedDict` (`move_to_end`
for LRU), `heapq` (top-k, priority queues, merging sorted streams), and `bisect` (sorted insert and search).

## 5. Memory

CPython frees an object when its **reference count** hits zero. That's immediate and deterministic. A separate
**cycle collector** finds groups of objects that only reference each other. Practical consequences:

- Big lists of small objects are expensive. Each Python object carries a header of tens of bytes, and floats and ints
  are objects. A million float embeddings as Python lists is far bigger than a numpy array (P8).
- `__slots__ = ("a", "b")` removes the per-instance `__dict__`. Use it for classes with millions of instances (chunks,
  graph nodes).
- Caches keep things alive. `functools.lru_cache` on a method keeps every `self` alive. `weakref.WeakValueDictionary`
  lets cached objects die when nobody else uses them.
- Measure, don't guess: `sys.getsizeof` (shallow size only), `tracemalloc` (allocation snapshots and diffs), and for
  servers `memray` or `py-spy`.

## 6. Making Python fast

1. **Measure first.** `python -m cProfile -s cumtime script.py`, `timeit` for micro-benchmarks, and `py-spy top --pid`
   for a live server. Most time sits in a place you didn't expect.
2. **A better algorithm** beats any micro-optimisation: a set instead of list lookups, a heap instead of a sort, an
   index instead of a scan.
3. **Vectorise numeric work** with numpy: one matrix multiply instead of a Python loop over vectors is commonly 50 to
   100 times faster (lesson 17's brute-force search).
4. **Avoid repeated work**: cache (P11), batch API calls, compile regexes once.
5. **Then** concurrency (P12, P13), or moving hot loops into compiled code (numpy, Rust via PyO3, Cython).

In LLM applications the model call usually dominates by orders of magnitude, so "make it faster" often means fewer or
smaller model calls (lesson 26), not faster Python. Say so in interviews.

## 7. Exceptions done well

- **EAFP** ("easier to ask forgiveness than permission", `try: d[k] except KeyError:`) is idiomatic, and race-free
  where LBYL (`if k in d`) is not.
- Catch the narrowest exception you can handle. A bare `except:` also catches `KeyboardInterrupt` and `SystemExit`.
- Chain with `raise NewError("context") from exc` so the original traceback survives. `from None` hides it on purpose.
- **Exception groups (3.11+).** When several things fail at once (a `TaskGroup`, a batch of tool calls), raise them
  together, and let callers handle each kind:

```python
try:
    run_all(calls)
except* TimeoutError as group:      # handles only the TimeoutErrors in the group
    retry(group.exceptions)
except* Exception as group:         # the rest
    log(group.exceptions)
```

## 8. "What does this print?"

```python
x = [[0] * 3] * 3; x[0][0] = 1; print(x)      # [[1,0,0],[1,0,0],[1,0,0]]: three references to ONE row
                                              # fix: [[0] * 3 for _ in range(3)]
print(0.1 + 0.2 == 0.3)                       # False: binary floats; use math.isclose
def f(): return [lambda: i for i in range(3)]
print([g() for g in f()])                     # [2, 2, 2]: late binding (P11)
d = {}; d[1] = "a"; d[1.0] = "b"; print(d)    # {1: 'b'}: 1 == 1.0 and hash(1) == hash(1.0)
print(bool([]), bool([0]), bool(""), bool("0"))   # False True False True
a = (1, [2]); a[1].append(3); print(a)        # (1, [2, 3]): the tuple is immutable, its contents may not be
```

## 9. The classics

- **LRU cache, O(1) get and put**: an `OrderedDict` with `move_to_end` on access and `popitem(last=False)` to evict, or a
  dict plus a doubly linked list. Be ready to write the linked-list version if asked "without OrderedDict".
- **Top-k frequent**: `Counter`, then `heapq.nsmallest(k, counts, key=lambda w: (-counts[w], w))` for O(n log k) with
  deterministic ties.
- **Two-sum in one pass**: a dict from value to index; for each x, check whether `target - x` was seen.
- **Sliding window / two pointers**: substring and subarray problems (see [DSA for AI engineers](../interview/dsa-for-ai-engineers.md)).

## Common mistakes

- Mutable default arguments. Aliasing nested lists (`[[0]*3]*3`).
- `is` for value comparison. `==` on floats.
- `__eq__` without `__hash__`, or hashing mutable state.
- O(n) membership tests inside loops; `pop(0)` on lists.
- Optimising Python when the model call dominates.
- `except Exception: pass`, which hides the bug you'll spend tomorrow looking for.

## Interview questions

1. **Why is a mutable default argument shared?** Defaults are evaluated once, when the function is defined. Use `None`
   and create the object inside.
2. **What's the `__eq__`/`__hash__` contract?** Equal objects must have equal hashes. Hash only immutable fields.
   Defining `__eq__` alone makes instances unhashable.
3. **How do dicts give O(1) lookup?** A hash table: the key's hash picks a slot, with open addressing for collisions,
   and the table resizes to keep the load factor low. Worst case O(n) with pathological collisions. Insertion order
   is preserved (3.7+).
4. **How would you find why a Python service uses 4 GB?** `tracemalloc` snapshots compared over time, or `memray`.
   Look for unbounded caches, accumulating lists (message histories), and objects that should be numpy arrays.
5. **Implement an LRU cache with O(1) operations.** See section 9. Discuss thread safety (P13) and TTLs.
6. **When would you use `except*`?** When handling an `ExceptionGroup`, from a `TaskGroup` or a batch of concurrent
   tool calls, where several different failures can happen at once and each kind needs its own handling.

## Practice

Open `prereqs/exercises/p15_internals.py` and write:
- `append_item`, without the shared default
- a non-mutating `deep_merge`
- a `Vector` that behaves like a built-in (arithmetic, `abs`, `len`, iteration, indexing, hashing, `repr`, `NotImplemented`)
- an O(1) `LRUCache`
- `top_k_frequent` with deterministic ties
- a one-pass `two_sum`
- `run_all` and `split_errors`, with exception groups
- a hashable, iterable tree `Node`

```bash
uv run pytest prereqs/tests/test_p15_internals.py -v
```

## Key takeaways

- Names are references. Defaults are evaluated once. Copies are shallow unless you deep-copy.
- Dunder methods plug your classes into Python's syntax. Return `NotImplemented` for foreign types.
- Equal objects need equal hashes, and only immutable state should be hashed.
- Know what built-in operations cost. Choose sets, deques and heaps deliberately.
- Measure before optimising, and remember the model call usually dominates.

Next: back to [the course](../../README.md#the-course), or Part 13, [graph engineering](../69-loops-to-graphs.md).
