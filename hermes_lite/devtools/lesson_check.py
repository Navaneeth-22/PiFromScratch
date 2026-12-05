"""Keep the numbers in the lessons honest: labelled, and in step with the code that produces them.

Every quoted result in a lesson (from lesson 13 on) sits in one of two kinds of block:

    <!-- result: DEMO | KIND -->            numbers produced by a demo; each is checked against its output
                                            (add `| ignore=1,024 0.5` for inputs quoted inside the block)
    ...table or output...
    <!-- /result -->

    <!-- lesson-results: simulated -->      optional, near the top, followed by a label line: the whole lesson
                                            works on a stand-in, so body paragraphs may quote its figures

    <!-- figures: KIND -->                  numbers no demo produces (worked arithmetic, published sources,
    ...                                     made-up illustrations)
    <!-- /figures -->

DEMO names a command in DEMOS below. KIND says where the numbers come from, and every kind except `measured`,
`real`, `worked` and `reference` must open with a visible label, so a reader can never mistake an assumption
for a finding:

    measured     real code run on the course's own data (a benchmark, a statistic)
    real         real models or APIs, recorded with model names and dates
    synthetic    real code run on generated data                    > **Synthetic data.** ...
    simulated    model behaviour whose success rates are set in code > **Simulated.** ...
    analytical   computed from formulas and hardware specs          > **Analytical.** ...
    toy          real training or optimisation of a toy model       > **Toy model.** ...
    illustrative made-up numbers that show a shape                  > **Illustrative.** ...
    worked       arithmetic shown in the text
    reference    published figures (papers, provider docs, price lists), with the source named nearby

`uv run python -m hermes_lite.devtools.lesson_check [docs/NN-*.md ...]` reports problems; tests/test_lesson_numbers.py
fails on them.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from hermes_lite.devtools.lesson_demos import LESSONS as LESSON_DEMOS

ROOT = Path(__file__).resolve().parents[2]

LABELS = {
    "synthetic": "**Synthetic data.**",
    "simulated": "**Simulated.**",
    "analytical": "**Analytical.**",
    "toy": "**Toy model.**",
    "illustrative": "**Illustrative.**",
}
UNLABELLED = {"measured", "real", "worked", "reference"}
KINDS = set(LABELS) | UNLABELLED
FIRST_CHECKED_LESSON = 13

PY = [sys.executable]
# Demo name -> argv. Each must be deterministic (seeded) and finish in seconds.
DEMOS: dict[str, list[str]] = {
    "workflows": [*PY, "-m", "hermes_lite.workflows"],
    "graph": [*PY, "-m", "hermes_lite.graph"],
    "data": [*PY, "-m", "hermes_lite.data"],
    "finetune": [*PY, "-m", "hermes_lite.data.ft_demo"],
    "multiagent": [*PY, "-m", "hermes_lite.multiagent"],
    "prompts": [*PY, "-m", "hermes_lite.prompts"],
    "guardrails": [*PY, "-m", "hermes_lite.guardrails"],
    "sql_agent": [*PY, "-m", "hermes_lite.sql_agent"],
    "multimodal": [*PY, "-m", "hermes_lite.multimodal"],
    "experiments": [*PY, "-m", "hermes_lite.experiments"],
    "ml_basics": [*PY, "-m", "hermes_lite.internals.ml_basics"],
    "lora": [*PY, "-m", "hermes_lite.internals.lora"],
    "attention": [*PY, "-m", "hermes_lite.internals.attention"],
    "sampling": [*PY, "-m", "hermes_lite.internals.sampling"],
    "hnsw": [*PY, "-m", "hermes_lite.rag.hnsw"],
    "costs": [*PY, "-m", "hermes_lite.internals.costs"],
}
HEAVY_DEMOS = {"lesson40"}  # numpy-heavy: keeps every core and starts first
# Lessons without a demo of their own get one in lesson_demos.py, named "lessonNN".
DEMOS.update({f"lesson{n}": [*PY, "-m", "hermes_lite.devtools.lesson_demos", n] for n in LESSON_DEMOS})

NUM_IN_LESSON = re.compile(r"(?<![\w.\-/#])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
NUM_IN_OUTPUT = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
BLOCK_OPEN = re.compile(r"<!--\s*(result|figures):\s*([^>]*?)\s*-->")
BLOCK_CLOSE = re.compile(r"<!--\s*/(result|figures)\s*-->")
# A decimal or a percentage that reads as a result: not a version ("Apache-2.0", "jsonrpc": "2.0", v1.2.3).
DECIMAL = re.compile(r'(?<![\w.\-/#"=])\d+\.\d+(?![\w\-"]|\.\d)|(?<![\w.\-/#])\d+%')
LESSON_BANNER = re.compile(r"<!--\s*lesson-results:\s*(simulated|synthetic|toy)\s*-->")
# With a lesson-wide banner, body paragraphs may quote its figures freely; these sections still need a label each
# time, because they're the parts people repeat in interviews.
REPEATED_SECTIONS = ("key takeaways", "common mistakes", "interview questions", "exercises")
LABEL_WORDS = re.compile(r"simulat|synthetic|toy model|toy task|\bassumed\b|assumption|set in code|illustrat|made-up|hypothetical|stand-in", re.I)


@dataclass
class Block:
    kind_of_block: str  # result | figures
    demo: str | None
    kind: str
    start: int  # 1-based line of the opening comment
    lines: list[str]
    ignore: set[str] = field(default_factory=set)


@dataclass
class Problem:
    file: str
    line: int
    message: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.message}"


def parse(text: str, name: str = "") -> tuple[list[Block], list[Problem], set[int]]:
    """Blocks, structural problems, and the set of line numbers inside any block."""
    blocks: list[Block] = []
    problems: list[Problem] = []
    inside: set[int] = set()
    current: Block | None = None
    for i, line in enumerate(text.splitlines(), 1):
        if m := BLOCK_OPEN.search(line):
            if current:
                problems.append(Problem(name, i, f"block opened inside the block from line {current.start}"))
            parts = [p.strip() for p in m.group(2).split("|")]
            demo = parts.pop(0) if m.group(1) == "result" else None
            kind = parts.pop(0) if parts else ""
            ignore = {x for p in parts if p.startswith("ignore=") for x in p[7:].split()}  # space-separated
            current = Block(m.group(1), demo, kind, i, [], ignore)
            if kind not in KINDS:
                problems.append(Problem(name, i, f"unknown kind {kind!r}; use one of {sorted(KINDS)}"))
            if demo is not None and demo not in DEMOS:
                problems.append(Problem(name, i, f"unknown demo {demo!r}; add it to DEMOS in lesson_check.py"))
            continue
        if m := BLOCK_CLOSE.search(line):
            if not current or current.kind_of_block != m.group(1):
                problems.append(Problem(name, i, "closing comment without a matching opening"))
            else:
                blocks.append(current)
            current = None
            continue
        if current:
            current.lines.append(line)
            inside.add(i)
    if current:
        problems.append(Problem(name, current.start, "block never closed"))
    return blocks, problems, inside


@lru_cache(maxsize=None)
def demo_output(demo: str) -> str:
    env = dict(os.environ)
    if demo not in HEAVY_DEMOS:  # one BLAS thread each, so demos running in parallel don't fight over cores
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run(DEMOS[demo], cwd=ROOT, capture_output=True, text=True, timeout=300, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"demo {demo!r} failed:\n{proc.stderr[-2000:]}")
    return proc.stdout


def prefetch_demos(names: list[str] | None = None) -> None:
    """Run demos in parallel (they're subprocesses), so a full check takes as long as the slowest one."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as pool:
        names = sorted(names or DEMOS, key=lambda n: n not in HEAVY_DEMOS)
        list(pool.map(demo_output, names))


def _values(text: str, pattern: re.Pattern[str]) -> list[tuple[str, float, int]]:
    out = []
    for m in pattern.finditer(text):
        whole, frac = m.group(1).replace(",", ""), m.group(2) or ""
        out.append((m.group(0), float(f"{whole}.{frac}" if frac else whole), len(frac)))
    return out


def _matches(value: float, decimals: int, candidates: set[float]) -> bool:
    tol = 0.5 * 10 ** -decimals + 1e-9
    return any(abs(value - c) <= tol or abs(value - 100 * c) <= tol or abs(value - c / 100) <= tol for c in candidates)


# A duration measured on the wall clock ("0.80s", "445 ms") varies with machine load, so it only has to be close.
DURATION = re.compile(r"\s?(s|ms)\b")
DURATION_TOLERANCE = 0.15


def unmatched_numbers(block: Block, output: str) -> list[str]:
    candidates = {v for _, v, _ in _values(output, NUM_IN_OUTPUT)}
    missing = []
    for line in block.lines:
        if line.lstrip().startswith(">") or line.lstrip().startswith("<!--"):
            continue  # the label and notes may mention assumptions
        for m in NUM_IN_LESSON.finditer(line):
            raw = m.group(0)
            whole, frac = m.group(1).replace(",", ""), m.group(2) or ""
            value, decimals = float(f"{whole}.{frac}" if frac else whole), len(frac)
            if raw in block.ignore or (decimals == 0 and value < 10):
                continue
            if DURATION.match(line, m.end()) and any(abs(value - c) <= DURATION_TOLERANCE * c for c in candidates):
                continue
            if not _matches(value, decimals, candidates):
                missing.append(raw)
    return missing


def _flaggable(line: str) -> list[tuple[float, int]]:
    """Decimals with 2+ places, and percentages (as fractions), that would be risky to repeat unlabelled."""
    out = []
    for m in NUM_IN_LESSON.finditer(line):
        whole, frac = m.group(1).replace(",", ""), m.group(2) or ""
        value = float(f"{whole}.{frac}" if frac else whole)
        if line[m.end():m.end() + 1] == "%":
            out.append((value / 100, len(frac) + 2))
        elif len(frac) >= 2:
            out.append((value, len(frac)))
    return [(v, d) for v, d in out if not _round(v)]


def _round(value: float) -> bool:
    """Round values (5%, 25%, 0.05, 0.5) are usually parameters or thresholds, not results worth tracking."""
    whole_percent = abs(value * 100 - round(value * 100)) < 1e-9
    return abs(value * 20 - round(value * 20)) < 1e-9 or (whole_percent and value <= 0.02)


def _first_text_line(block: Block) -> str:
    return next((ln.strip() for ln in block.lines if ln.strip()), "")


def check_text(text: str, name: str, run_demos: bool = True) -> list[Problem]:
    blocks, problems, inside = parse(text, name)
    lines = text.splitlines()
    for b in blocks:
        label = LABELS.get(b.kind)
        if label and not _first_text_line(b).startswith(f"> {label}"):
            problems.append(Problem(name, b.start, f"a {b.kind} block must start with the label line '> {label} ...'"))
        if b.kind_of_block == "result" and b.demo in DEMOS and run_demos:
            missing = unmatched_numbers(b, demo_output(b.demo))
            if missing:
                problems.append(Problem(name, b.start, f"numbers not in the output of demo {b.demo!r}: {', '.join(missing[:12])}"))
    # Coverage: every numeric table row or output line sits in a block.
    in_code = fence_lang = None
    for i, line in enumerate(lines, 1):
        if line.startswith("```"):
            if in_code:
                in_code = None
            else:
                in_code, fence_lang = True, line[3:].strip()
            continue
        numeric = DECIMAL.search(line)
        if not numeric or i in inside:
            continue
        is_table = line.startswith("|") and not re.fullmatch(r"[|\s:\-]+", line)
        is_output = bool(in_code) and fence_lang in ("", "text", "console")
        if is_table or is_output:
            problems.append(Problem(name, i, "numeric result outside a result/figures block: " + line.strip()[:90]))
    # Simulated or synthetic figures repeated in prose (exactly or rounded) need a label word in the paragraph.
    flagged = [(v, d) for b in blocks if b.kind in ("simulated", "synthetic", "toy", "illustrative")
               for ln in b.lines if not ln.lstrip().startswith(">")
               for v, d in _flaggable(ln)]
    banner = LESSON_BANNER.search(text)
    if banner and not re.search(r"^> \*\*Simulated|^> \*\*Synthetic|^> \*\*Toy", text[banner.end():banner.end() + 400].lstrip(), re.M):
        problems.append(Problem(name, text[: banner.start()].count("\n") + 1, "a lesson-results banner must be followed by its label line"))
    section = ""
    paragraph: list[tuple[int, str]] = []
    for i, line in enumerate([*lines, ""], 1):
        if line.startswith("## "):
            section = line[3:].strip().lower()
        if line.strip():
            paragraph.append((i, line))
            continue
        if banner and not section.startswith(REPEATED_SECTIONS):
            paragraph = []
            continue
        para = " ".join(ln for _, ln in paragraph)
        start = paragraph[0][0] if paragraph else i
        paragraph = []
        if start in inside or not para or para.lstrip().startswith(("|", "```", "<!--", ">")):
            continue
        hits = []
        for m in re.finditer(r"(?<![\w.])(\d+)\.(\d+)|(?<![\w.])(\d+)%", para):
            if m.group(3):
                value, d, pct = float(m.group(3)) / 100, 2, True
            else:
                value, d, pct = float(m.group(0)), len(m.group(2)), False
            if (d >= 2 or pct) and not _round(value) and any(abs(value - v) <= 0.5 * 10 ** -d + 1e-9 for v, vd in flagged if vd >= d or pct):
                hits.append(m.group(0))
        if hits and not LABEL_WORDS.search(para):
            problems.append(Problem(name, start, f"simulated figures {', '.join(hits[:5])} repeated without saying so"))
    return problems


def lesson_files() -> list[Path]:
    return [p for p in sorted((ROOT / "docs").glob("[0-9][0-9]-*.md")) if int(p.name[:2]) >= FIRST_CHECKED_LESSON]


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv] or lesson_files()
    if not argv:
        prefetch_demos()
    problems = [p for f in files for p in check_text(f.read_text(), str(f.relative_to(ROOT) if f.is_absolute() else f))]
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s) in {len(files)} lesson(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
