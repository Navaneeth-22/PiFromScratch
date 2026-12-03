"""Retrieval benchmark (lesson 19): compare BM25, vector and hybrid search on labelled queries.

    uv run python -m hermes_lite.rag.bench                       # hashing embedder, offline
    HERMES_EMBEDDINGS=provider HERMES_EMBED_MODEL=nomic-embed-text uv run python -m hermes_lite.rag.bench

The labelled set (evals/retrieval/queries.jsonl) maps each query to the doc
files that answer it. Many queries are deliberate paraphrases ("stop sending
traffic to a provider that keeps failing" -> circuit breaker) that share few
words with the answer: that's where semantic embeddings should beat BM25.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from hermes_lite.rag.embeddings import make_embedder
from hermes_lite.rag.knowledge import KnowledgeBase
from hermes_lite.rag.metrics import dedupe, evaluate

ROOT = Path(__file__).resolve().parents[2]


CORPUS_LIST = ROOT / "evals/retrieval/corpus.txt"
# A frozen snapshot of lessons 00-27, so rewriting or adding lessons never silently moves the numbers.
CORPUS_DIR = ROOT / "evals/retrieval/corpus"


def corpus_files(docs: Path) -> list[Path]:
    """A FIXED corpus: the files listed in corpus.txt, read from a snapshot that doesn't change."""
    if CORPUS_LIST.is_file():
        return [docs / name for name in CORPUS_LIST.read_text().split() if (docs / name).is_file()]
    return sorted(docs.glob("*.md"))


def run(docs: Path, queries_file: Path, k: int = 5) -> dict[str, dict[str, float]]:
    queries = [json.loads(line) for line in queries_file.read_text().splitlines() if line.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        kb = KnowledgeBase(Path(tmp) / "kb.db", make_embedder())
        for f in corpus_files(docs):
            kb.add_path(f, base=docs)
        results = {}
        for mode in ("bm25", "vector", "hybrid"):
            runs = []
            for q in queries:
                hits = kb.search(q["query"], k=20, mode=mode)
                files = dedupe([Path(h.chunk.source).name for h in hits])  # file-level relevance
                runs.append((files, set(q["relevant"])))
            results[mode] = evaluate(runs, k)
        return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=Path, default=CORPUS_DIR)
    parser.add_argument("--queries", type=Path, default=ROOT / "evals/retrieval/queries.jsonl")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    results = run(args.docs, args.queries, args.k)
    metrics = list(next(iter(results.values())))
    print(f"{'mode':8}" + "".join(f"{m:>14}" for m in metrics))
    for mode, row in results.items():
        print(f"{mode:8}" + "".join(f"{row[m]:>14.3f}" for m in metrics))


if __name__ == "__main__":
    main()
