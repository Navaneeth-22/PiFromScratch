"""The knowledge base (lessons 17-18): index files, then retrieve with hybrid search.

    ingest:  files -> chunks -> (FTS5 index for BM25) + (embeddings for vectors) -> SQLite
    query:   query -> BM25 top-N  ─┐
                      vector top-N ─┴─> Reciprocal Rank Fusion -> (optional LLM rerank) -> top-k with citations

Why hybrid? The two retrievers fail differently:
* **BM25** (keyword, via SQLite FTS5) nails exact terms: error codes,
  function names, product SKUs. It misses paraphrases ("car" vs "automobile").
* **Vectors** catch paraphrases and meaning, but blur exact identifiers and
  rare words.
Fusing them is a cheap, reliable win, and it's what most production RAG does.

**Reciprocal Rank Fusion**: score(d) = Σ 1 / (k + rank_i(d)), k = 60. It uses
ranks, not raw scores, so you never have to calibrate BM25 scores against
cosine similarities, which live on unrelated scales.

Indexing is **incremental**: each file's content hash is stored, unchanged
files are skipped, and chunks of changed or deleted files are replaced.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hermes_lite.rag.chunking import Chunk, chunk_file
from hermes_lite.rag.embeddings import Embedder, HashingEmbedder
from hermes_lite.sessions import _to_fts_query

TEXT_EXTENSIONS = {".md", ".markdown", ".mdx", ".txt", ".rst", ".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java",
                   ".c", ".h", ".cpp", ".rb", ".sh", ".yaml", ".yml", ".toml", ".json", ".html", ".css", ".sql"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
MAX_FILE_BYTES = 1_000_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (path TEXT PRIMARY KEY, sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL, start_line INTEGER, end_line INTEGER, heading TEXT, text TEXT NOT NULL,
    vector BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    body, content='chunks', content_rowid='id', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


@dataclass
class Hit:
    chunk: Chunk
    score: float
    chunk_id: int
    signals: dict  # e.g. {"bm25_rank": 1, "vector_rank": 4, "rerank": 8}


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion over several ranked lists of ids (best first)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class KnowledgeBase:
    def __init__(self, db_path: Path, embedder: Embedder | None = None) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or HashingEmbedder()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()
        self._matrix: np.ndarray | None = None  # cached (n, dim) vectors for brute-force search
        self._ids: list[int] = []
        stored = self._conn.execute("SELECT value FROM meta WHERE key='embedder'").fetchone()
        if stored and stored[0] != self.embedder.name:
            # Vectors from different models live in different spaces; mixing them is silently wrong.
            raise ValueError(f"Index was built with {stored[0]}, not {self.embedder.name}. Rebuild it with --rebuild.")

    # ---- ingestion -------------------------------------------------------------------
    def _iter_files(self, root: Path):
        if root.is_file():
            yield root
            return
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for name in filenames:
                p = Path(dirpath) / name
                if p.suffix.lower() in TEXT_EXTENSIONS and p.stat().st_size <= MAX_FILE_BYTES:
                    yield p

    def add_path(self, root: Path, base: Path | None = None) -> dict:
        """Index a file or directory. Returns counts of added/updated/unchanged/removed files."""
        root = root.resolve()
        base = (base or (root if root.is_dir() else root.parent)).resolve()
        stats = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "chunks": 0}
        seen: set[str] = set()
        for path in self._iter_files(root):
            rel = str(path.relative_to(base)) if path.is_relative_to(base) else str(path)
            seen.add(rel)
            try:
                text = path.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            sha = hashlib.sha256(text.encode()).hexdigest()
            row = self._conn.execute("SELECT sha FROM files WHERE path=?", (rel,)).fetchone()
            if row and row[0] == sha:
                stats["unchanged"] += 1
                continue
            stats["updated" if row else "added"] += 1
            stats["chunks"] += self._replace_file(rel, sha, chunk_file(path, text, rel))
        # Files that disappeared from this directory get removed from the index.
        prefix = str(root.relative_to(base)) if root != base and root.is_relative_to(base) else ""
        for (rel,) in self._conn.execute("SELECT path FROM files").fetchall():
            if rel not in seen and (not prefix or rel.startswith(prefix)) and root.is_dir():
                self._replace_file(rel, None, [])
                stats["removed"] += 1
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO meta VALUES ('embedder', ?)", (self.embedder.name,))
        self._matrix = None
        return stats

    def _replace_file(self, rel: str, sha: str | None, chunks: list[Chunk]) -> int:
        vectors: np.ndarray | list = self.embedder.embed([c.embed_text for c in chunks]) if chunks else []
        with self._lock, self._conn:
            for (cid, body) in self._conn.execute("SELECT id, text FROM chunks WHERE path=?", (rel,)).fetchall():
                self._conn.execute("INSERT INTO chunks_fts(chunks_fts, rowid, body) VALUES('delete', ?, ?)", (cid, body))
            self._conn.execute("DELETE FROM chunks WHERE path=?", (rel,))
            if sha is None:
                self._conn.execute("DELETE FROM files WHERE path=?", (rel,))
                return 0
            for c, v in zip(chunks, vectors, strict=True):
                cur = self._conn.execute(
                    "INSERT INTO chunks (path, start_line, end_line, heading, text, vector) VALUES (?, ?, ?, ?, ?, ?)",
                    (rel, c.start_line, c.end_line, c.heading, c.text, np.asarray(v, dtype=np.float32).tobytes()),
                )
                self._conn.execute("INSERT INTO chunks_fts(rowid, body) VALUES (?, ?)", (cur.lastrowid, c.embed_text))
            self._conn.execute("INSERT OR REPLACE INTO files VALUES (?, ?)", (rel, sha))
        return len(chunks)

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    # ---- retrieval -------------------------------------------------------------------
    def _chunk(self, cid: int) -> Chunk:
        path, s, e, heading, text = self._conn.execute(
            "SELECT path, start_line, end_line, heading, text FROM chunks WHERE id=?", (cid,)
        ).fetchone()
        return Chunk(path, text, s, e, heading or "")

    def bm25(self, query: str, n: int = 20) -> list[int]:
        q = _to_fts_query(query)
        if not q:
            return []
        rows = self._conn.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?", (q, n)
        ).fetchall()
        return [r[0] for r in rows]

    def vector(self, query: str, n: int = 20) -> list[int]:
        if self._matrix is None:
            rows = self._conn.execute("SELECT id, vector FROM chunks WHERE vector IS NOT NULL ORDER BY id").fetchall()
            self._ids = [r[0] for r in rows]
            self._matrix = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]) if rows else np.zeros((0, 1), np.float32)
        if not self._ids:
            return []
        scores = self._matrix @ self.embedder.embed([query])[0]  # cosine similarity: vectors are normalised
        top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]  # O(n) top-n selection, then sort only those
        return [self._ids[i] for i in top[np.argsort(-scores[top])]]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", candidates: int = 30, reranker=None) -> list[Hit]:
        """mode: 'bm25' | 'vector' | 'hybrid'. A reranker reorders the fused candidates (lesson 18)."""
        bm = self.bm25(query, candidates) if mode in ("bm25", "hybrid") else []
        vec = self.vector(query, candidates) if mode in ("vector", "hybrid") else []
        fused = rrf([r for r in (bm, vec) if r])
        ranked = sorted(fused, key=lambda d: fused[d], reverse=True)
        hits = []
        for cid in ranked[: max(k, candidates if reranker else k)]:
            signals = {}
            if cid in bm:
                signals["bm25_rank"] = bm.index(cid) + 1
            if cid in vec:
                signals["vector_rank"] = vec.index(cid) + 1
            hits.append(Hit(self._chunk(cid), fused[cid], cid, signals))
        if reranker is not None and hits:
            hits = reranker(query, hits)
        return hits[:k]
