"""Prompt engineering as engineering: versioned templates, few-shot selection, evaluation (lesson 48).

Prompts are code that a model executes. They deserve what code gets: version
control, review, tests and measurement. This module provides:

* ``PromptTemplate`` / ``PromptRegistry``: named, versioned templates loaded
  from YAML (``prompt_library/``), with variable checking, a content hash for
  logging, and diffs between versions. Callers pin a version.
* ``FewShotSelector``: choose examples per input: random, most similar,
  similar-but-diverse (MMR) or one per class.
* ``evaluate_prompt``: run a template over a labelled dataset and report
  accuracy, parse failures and prompt size, so every prompt change is a
  measured change.
* ``search_fewshot``: the simplest automatic prompt optimiser (try candidate
  example sets on a dev set, keep the best), and the trap it falls into.

``InContextModel`` is a transparent stand-in for an LLM doing classification:
it can only use what is in the prompt (label descriptions and examples), and
it follows (or ignores) an output-format instruction. That makes prompt
changes have real, measurable effects offline. With a real model the effects
are bigger and noisier, which is why you measure.

    uv run python -m hermes_lite.prompts
"""

from __future__ import annotations

import difflib
import hashlib
import random
import re
import string
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from hermes_lite.llm import Completion, estimate_tokens
from hermes_lite.rag.embeddings import HashingEmbedder

LIBRARY = Path(__file__).parent / "prompt_library"


# ---- templates and the registry ---------------------------------------------------------------
class PromptError(ValueError):
    pass


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    version: int
    text: str
    note: str = ""

    @property
    def variables(self) -> set[str]:
        return {f for _, f, _, _ in string.Formatter().parse(self.text) if f}

    @property
    def sha(self) -> str:
        """Log this with every call: it identifies exactly which prompt text produced an output."""
        return hashlib.sha256(self.text.encode()).hexdigest()[:10]

    @property
    def id(self) -> str:
        return f"{self.name}@v{self.version}"

    def render(self, **values: Any) -> str:
        missing = self.variables - values.keys()
        extra = values.keys() - self.variables
        if missing:
            raise PromptError(f"{self.id}: missing variables {sorted(missing)}")
        if extra:  # a typo'd variable name would otherwise be silently ignored
            raise PromptError(f"{self.id}: unexpected variables {sorted(extra)}")
        return self.text.format(**values)


class PromptRegistry:
    def __init__(self) -> None:
        self._prompts: dict[str, dict[int, PromptTemplate]] = {}

    @classmethod
    def from_dir(cls, directory: Path = LIBRARY) -> PromptRegistry:
        reg = cls()
        for path in sorted(directory.glob("*.yaml")):
            doc = yaml.safe_load(path.read_text())
            for v in doc["versions"]:
                reg.register(PromptTemplate(doc["name"], int(v["version"]), v["text"], v.get("note", "")))
        return reg

    def register(self, t: PromptTemplate) -> None:
        versions = self._prompts.setdefault(t.name, {})
        if t.version in versions and versions[t.version].text != t.text:
            raise PromptError(f"{t.id} already exists with different text: published versions are immutable")
        versions[t.version] = t

    def get(self, name: str, version: int | None = None) -> PromptTemplate:
        versions = self._prompts.get(name)
        if not versions:
            raise PromptError(f"unknown prompt {name!r}")
        if version is None:
            return versions[max(versions)]
        if version not in versions:
            raise PromptError(f"{name} has no version {version} (have {sorted(versions)})")
        return versions[version]

    def versions(self, name: str) -> list[int]:
        return sorted(self._prompts.get(name, {}))

    def diff(self, name: str, a: int, b: int) -> str:
        ta, tb = self.get(name, a), self.get(name, b)
        return "".join(difflib.unified_diff(ta.text.splitlines(True), tb.text.splitlines(True), ta.id, tb.id))


# ---- the stand-in model ----------------------------------------------------------------------------
_EMB = HashingEmbedder(512)


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T  # rows are already unit length


@dataclass
class InContextModel:
    """Classifies the last 'Ticket:' in the prompt using only what the prompt contains.

    Zero-shot it compares the ticket with each label's line ("- billing: charges, refunds, ..."), so
    better label descriptions help, as they do for real models. With examples it takes a similarity-
    weighted vote of the 3 most similar examples, so which examples you show matters. Without an
    explicit output-format instruction it answers in a sentence, like a chatty model.
    """

    calls: int = 0
    prompt_tokens: int = 0

    def complete(self, messages: list[dict], tools: list[dict] | None = None, **_kw) -> Completion:
        prompt = messages[-1]["content"]
        self.calls += 1
        self.prompt_tokens += estimate_tokens(messages)
        labels = re.findall(r"^- (\w+)(?::\s*(.*))?$", prompt, flags=re.M)
        examples = re.findall(r"^Ticket: (.*)\nIntent: (\w+)$", prompt, flags=re.M)
        query = re.findall(r"^Ticket: (.*)$", prompt, flags=re.M)[-1]
        names = [n for n, _ in labels]
        q = _EMB.embed([query])
        desc = _EMB.embed([f"{n} {d or ''}" for n, d in labels])
        scores = dict(zip(names, _cos(q, desc)[0] * 0.5, strict=True))
        if examples:
            ex = _EMB.embed([t for t, _ in examples])
            sims = _cos(q, ex)[0]
            for i in np.argsort(-sims)[:3]:
                if examples[i][1] in scores:
                    scores[examples[i][1]] += float(sims[i])
        label = max(scores, key=lambda k: scores[k])
        if re.search(r"only the intent", prompt, flags=re.I):
            return Completion(content=label, finish_reason="stop")
        return Completion(content=f"The intent of this ticket is {label}.", finish_reason="stop")


def parse_label(reply: str, labels: list[str], strict: bool = True) -> str | None:
    """strict: the reply must be exactly a label. lenient: accept a reply mentioning exactly one label."""
    text = reply.strip().lower().rstrip(".")
    if strict:
        return text if text in labels else None
    found = [lab for lab in labels if re.search(rf"\b{lab}\b", text)]
    return found[0] if len(found) == 1 else None


# ---- few-shot selection ---------------------------------------------------------------------------
@dataclass
class FewShotSelector:
    pool: list[tuple[str, str]]
    k: int = 5
    strategy: str = "similar"  # random | similar | mmr | balanced
    seed: int = 0
    _vecs: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._vecs = _EMB.embed([t for t, _ in self.pool])
        self._rng = random.Random(self.seed)

    def select(self, query: str) -> list[tuple[str, str]]:
        if self.k <= 0:
            return []
        if self.strategy == "random":
            return self._rng.sample(self.pool, self.k)
        sims = _cos(_EMB.embed([query]), self._vecs)[0]
        order = list(np.argsort(-sims))
        if self.strategy == "similar":
            return [self.pool[i] for i in order[: self.k]]
        if self.strategy == "mmr":  # relevance minus redundancy with what's already chosen
            chosen: list[int] = []
            for _ in range(self.k):
                best = max((i for i in order[:50] if i not in chosen), key=lambda i: 0.7 * sims[i] - 0.3 * max(
                    (float(self._vecs[i] @ self._vecs[j]) for j in chosen), default=0.0))
                chosen.append(best)
            return [self.pool[i] for i in chosen]
        if self.strategy == "balanced":  # the most similar example of each class, best classes first
            seen: dict[str, int] = {}
            for i in order:
                seen.setdefault(self.pool[i][1], i)
            return [self.pool[i] for i in list(seen.values())[: self.k]]
        raise ValueError(self.strategy)


def format_examples(examples: list[tuple[str, str]]) -> str:
    return "".join(f"Ticket: {t}\nIntent: {lab}\n\n" for t, lab in examples)


# ---- evaluation ---------------------------------------------------------------------------------
@dataclass
class PromptEval:
    prompt: str
    accuracy: float
    parse_failures: float
    avg_prompt_tokens: float
    per_class: dict[str, float]
    correct: list[bool] = field(repr=False, default_factory=list)


def render_classifier(t: PromptTemplate, ticket: str, labels: list[str], descriptions: dict[str, str],
                      examples: list[tuple[str, str]] | None = None) -> str:
    values: dict[str, str] = {"ticket": ticket}
    if "labels" in t.variables:
        values["labels"] = "\n".join(f"- {lab}" for lab in labels)
    if "label_descriptions" in t.variables:
        values["label_descriptions"] = "\n".join(f"- {lab}: {descriptions[lab]}" for lab in labels)
    if "examples" in t.variables:
        values["examples"] = format_examples(examples or [])
    return t.render(**values)


def evaluate_prompt(model: Any, t: PromptTemplate, data: list[tuple[str, str]], labels: list[str],
                    descriptions: dict[str, str], selector: FewShotSelector | None = None,
                    fixed_examples: list[tuple[str, str]] | None = None, strict: bool = True) -> PromptEval:
    correct, failures, tokens = [], 0, 0
    by_class: dict[str, list[bool]] = {lab: [] for lab in labels}
    for text, gold in data:
        examples = fixed_examples if fixed_examples is not None else (selector.select(text) if selector else None)
        prompt = render_classifier(t, text, labels, descriptions, examples)
        reply = model.complete([{"role": "user", "content": prompt}]).content
        tokens += estimate_tokens([{"role": "user", "content": prompt}])
        pred = parse_label(reply, labels, strict=strict)
        failures += pred is None
        correct.append(pred == gold)
        by_class[gold].append(pred == gold)
    n = len(data)
    return PromptEval(t.id, sum(correct) / n, failures / n, tokens / n,
                      {k: sum(v) / len(v) for k, v in by_class.items() if v}, correct)


def search_fewshot(model: Any, t: PromptTemplate, pool: list[tuple[str, str]], dev: list[tuple[str, str]],
                   labels: list[str], descriptions: dict[str, str], candidates: int = 30, k: int = 5,
                   seed: int = 0) -> list[tuple[float, list[tuple[str, str]]]]:
    """Try `candidates` random fixed example sets on the dev set; return (dev accuracy, examples), best first."""
    rng = random.Random(seed)
    results = []
    for _ in range(candidates):
        ex = rng.sample(pool, k)
        acc = evaluate_prompt(model, t, dev, labels, descriptions, fixed_examples=ex).accuracy
        results.append((acc, ex))
    return sorted(results, key=lambda r: -r[0])


# ---- demo ---------------------------------------------------------------------------------------
def _demo() -> None:  # pragma: no cover
    from hermes_lite.datasets import DESCRIPTIONS, LABELS, split, support_tickets
    from hermes_lite.evals.stats import paired_bootstrap

    train, dev, test = split(support_tickets(600), (0.6, 0.2, 0.2))
    reg = PromptRegistry.from_dir()
    model = InContextModel()
    print(f"data: {len(train)} train (example pool), {len(dev)} dev, {len(test)} test")

    print("== the same model, four prompt versions (test set, strict parser)")
    results = {}
    for v in reg.versions("intent_classifier"):
        t = reg.get("intent_classifier", v)
        sel = FewShotSelector(train, k=5, strategy="similar") if "examples" in t.variables else None
        r = evaluate_prompt(model, t, test, LABELS, DESCRIPTIONS, selector=sel)
        lenient = evaluate_prompt(model, t, test, LABELS, DESCRIPTIONS, selector=sel, strict=False)
        results[v] = r
        print(f"  {t.id} ({t.note}): accuracy {r.accuracy:.3f}, parse failures {r.parse_failures:.0%}, "
              f"lenient-parser accuracy {lenient.accuracy:.3f}, ~{r.avg_prompt_tokens:.0f} prompt tokens  [sha {t.sha}]")

    print("== few-shot: how many examples, chosen how (v4, test set)")
    t4 = reg.get("intent_classifier", 4)
    for k in (0, 1, 3, 5, 10):
        row = []
        for strategy in ("random", "similar", "mmr", "balanced"):
            if k == 0 and strategy != "random":
                continue
            r = evaluate_prompt(model, t4, test, LABELS, DESCRIPTIONS, selector=FewShotSelector(train, k=k, strategy=strategy))
            row.append(f"{strategy} {r.accuracy:.3f}")
        tokens = evaluate_prompt(model, t4, test[:20], LABELS, DESCRIPTIONS, selector=FewShotSelector(train, k=k)).avg_prompt_tokens
        print(f"  k={k:<2} ~{tokens:4.0f} tokens   " + "   ".join(row))

    print("== the same comparison on tickets worded in ways the example pool never uses")
    pool6 = support_tickets(600, templates=(0, 6))
    unseen = support_tickets(200, seed=1, templates=(6, 8))
    t3 = reg.get("intent_classifier", 3)
    print(f"  v3 zero-shot {evaluate_prompt(model, t3, unseen, LABELS, DESCRIPTIONS).accuracy:.3f}")
    for strategy in ("random", "similar", "balanced"):
        r = evaluate_prompt(model, t4, unseen, LABELS, DESCRIPTIONS, selector=FewShotSelector(pool6, k=5, strategy=strategy))
        print(f"  v4 k=5 {strategy}: {r.accuracy:.3f}")

    print("== is v4 really better than v3? paired bootstrap on the test set")
    a = {str(i): float(c) for i, c in enumerate(results[3].correct)}
    b = {str(i): float(c) for i, c in enumerate(results[4].correct)}
    cmp = paired_bootstrap(a, b)
    print(f"  diff {cmp['mean_diff']:+.3f}, 95% CI ({cmp['ci95'][0]:+.3f}, {cmp['ci95'][1]:+.3f}), significant {cmp['significant']}")

    print("== automatic optimisation: best of 30 random static example sets, chosen on a small dev set")
    small_dev = dev[:40]
    ranked = search_fewshot(model, t4, train, small_dev, LABELS, DESCRIPTIONS, candidates=30, k=5)
    best_acc, best_ex = ranked[0]
    worst_acc = ranked[-1][0]
    test_best = evaluate_prompt(model, t4, test, LABELS, DESCRIPTIONS, fixed_examples=best_ex).accuracy
    test_avg = np.mean([evaluate_prompt(model, t4, test, LABELS, DESCRIPTIONS, fixed_examples=ex).accuracy for _, ex in ranked])
    print(f"  dev accuracy of candidates: worst {worst_acc:.3f}, best {best_acc:.3f}")
    print(f"  the winner on the test set: {test_best:.3f}   (average candidate on test: {test_avg:.3f})")

    print("== versions are immutable and diffable")
    print("  " + reg.diff("intent_classifier", 2, 3).replace("\n", "\n  ").rstrip())


if __name__ == "__main__":  # pragma: no cover
    _demo()
