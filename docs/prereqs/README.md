# Part 0: Prerequisites

Fifteen modules in two tiers. **P1–P9** are short refreshers covering the skills every later lesson assumes (30–40
minutes each). **P10–P15 take Python to interview depth**: iteration, decorators, asyncio, threads and processes,
typing and pydantic, and internals (60–75 minutes each). Each module is a page of
concepts with examples, then a practice file of small functions that automated checks grade for you.

| Module | You'll use it in | Practice file |
|---|---|---|
| [P1: The terminal and bash](p1-terminal.md) | every lesson; the agent's shell tool (4); codebase reading (29) | `p1_bash.sh` |
| [P2: Git essentials](p2-git.md) | your own work; open-source contributions (28–35) | `p2_git.sh` |
| [P3: Python core: functions and data](p3-python-core.md) | everything: messages are lists of dicts | `p3_python.py` |
| [P4: Python for real programs](p4-python-programs.md) | sessions, config, datasets (0, 2, 8, 19, 25) | `p4_programs.py` |
| [P5: Python power tools](p5-python-power-tools.md) | streaming, tool registry, tracing, parsing model output | `p5_power_tools.py` |
| [P6: Tooling, testing and debugging](p6-tooling-testing.md) | every lesson's tests; lesson 31; your pull requests | `p6_testing.py` |
| [P7: HTTP, APIs and async](p7-http-apis.md) | model calls (1, 2), resilience (15), serving (24), concurrency (37–38) | `p7_http.py` |
| [P8: Maths and numpy for AI engineers](p8-math-numpy.md) | embeddings (17–18), internals (13), evals and A/B tests (19, 52), training and DP-SGD (25, 53, 66), release gates (67) | `p8_math.py` |
| [P9: SQL in 40 minutes](p9-sql.md) | sessions (8), queues (39), text-to-SQL (50) | `p9_sql.py` |
| **Python in depth** | | |
| [P10: Iteration in depth: iterators, generators, streams](p10-iteration.md) | streaming (2, 24), ingestion pipelines (61), context packing (68) | `p10_iteration.py` |
| [P11: Decorators, closures and functools in depth](p11-decorators.md) | the tool registry (4), retries (15), tracing (16), agent SDKs (74) | `p11_decorators.py` |
| [P12: asyncio in depth](p12-asyncio.md) | serving (24), async batches (37), rate limits (38), graph runs (55–60) | `p12_asyncio.py` |
| [P13: Concurrency and parallelism: threads, processes, the GIL](p13-concurrency.md) | parallel tools (42), subagents (11), tracing context (16) | `p13_concurrency.py` |
| [P14: Type hints and data modelling](p14-typing.md) | structured outputs (14), tool schemas (4), graph state (56) | `p14_typing.py` |
| [P15: Python internals, performance and interview classics](p15-internals.md) | coding rounds; [DSA for AI engineers](../interview/dsa-for-ai-engineers.md) | `p15_internals.py` |

## How to work through them

1. Set up the project first (`uv sync`, from [lesson 00](../00-setup.md)). The checks need nothing else:
   no API key and no network.
2. Read a module, then open its practice file in `prereqs/exercises/`. Every function has a docstring that is
   its specification and a body that raises `NotImplementedError` (or prints a TODO, in the bash files).
3. Fill in the functions and run that module's checks:

   ```bash
   uv run pytest prereqs/tests/test_p3_python.py -v
   ```

4. When everything passes, move on. Run them all at once with `uv run pytest prereqs/tests -q`.

Each module starts with a **skip test**: if you can already do the practice file quickly, skip ahead. Reference
solutions are in `prereqs/solutions/`. Try for ten minutes before you look; struggling with the exercise is the point.
You can also check a solution file against the same tests:

```bash
PREREQ_TARGET=solutions uv run pytest prereqs/tests -q
```

P1–P9 are enough to start the course. Come back for P10–P15 before Part 8 (scaling) and before Python coding
interviews: they cover what interviewers probe and what production AI code is made of.

If you're new to programming altogether, these modules will be too fast. Do an introductory Python course first,
then come back.

Start with [P1: The terminal and bash](p1-terminal.md).
