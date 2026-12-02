"""Embeddings (lesson 17): text -> vectors where "similar meaning" = "close".

Two embedders behind one interface:

* ``ProviderEmbedder``: a real embedding model through the OpenAI-compatible
  ``/embeddings`` endpoint, e.g. Ollama ``nomic-embed-text`` (free, local) or
  Gemini ``gemini-embedding-001`` (free tier). Captures *meaning*: "car" is
  close to "automobile".
* ``HashingEmbedder``: no model at all. Words and character trigrams are
  hashed into a fixed-size vector (the "hashing trick"). Captures *surface
  overlap* only, like a fuzzy keyword search, but it's free, offline,
  deterministic and fast, so the whole RAG pipeline runs in tests without a
  network. Knowing *why* it's worse than a real model is part of the lesson.

All vectors are L2-normalised, so cosine similarity is just a dot product.

    HERMES_EMBEDDINGS=hashing                     (default)
    HERMES_EMBEDDINGS=provider HERMES_EMBED_MODEL=nomic-embed-text
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

WORD = re.compile(r"[a-z0-9_]+")


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...  # (n, dim) float32, rows L2-normalised


def normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.where(norms == 0, 1, norms)).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        words = WORD.findall(text.lower())
        grams = [w[i : i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
        return words + [f"#{g}" for g in grams]  # words, plus trigrams for fuzzy/partial matches

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature in self._features(text):
                # Python's hash() is randomised per process; a stable hash keeps vectors reproducible.
                h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
                sign = 1.0 if (h >> 63) & 1 else -1.0  # signed hashing reduces collision bias
                out[row, h % self.dim] += sign
            out[row] = np.sign(out[row]) * np.log1p(np.abs(out[row]))  # dampen repeated words (like TF log-scaling)
        return normalize(out)


class ProviderEmbedder:
    def __init__(self, client, model: str, batch_size: int = 64) -> None:
        self.client, self.model, self.batch_size = client, model, batch_size
        self.name = f"provider-{model}"
        self.dim = 0  # learned from the first response

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):  # batch: one request per 64 texts, not per text
            response = self.client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            rows.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))
        m = np.array(rows, dtype=np.float32)
        self.dim = m.shape[1] if m.size else self.dim
        return normalize(m) if m.size else np.zeros((0, self.dim), dtype=np.float32)


def make_embedder(client=None) -> Embedder:
    kind = os.environ.get("HERMES_EMBEDDINGS", "hashing")
    if kind == "provider":
        if client is None:
            from hermes_lite.config import load_config, make_client

            client = make_client(load_config())
        return ProviderEmbedder(client, os.environ.get("HERMES_EMBED_MODEL", "nomic-embed-text"))
    return HashingEmbedder(int(os.environ.get("HERMES_EMBED_DIM", "512")))
