"""Byte-level BPE tokenizer from scratch (lesson 13).

Models don't see characters or words. They see integer *tokens*, produced by
a tokenizer trained before the model. GPT-2/3/4, Llama 3, Qwen and most modern
LLMs use byte-level Byte Pair Encoding:

1. Start with 256 tokens, one per byte, so ANY text (emoji, Chinese, binary)
   can be encoded and nothing is ever "unknown".
2. Count adjacent token pairs in the training text; merge the most frequent
   pair into a new token. Repeat until the vocabulary is big enough.
3. To encode new text, apply the learned merges in the order they were learned.

Why engineers care (interview staples):
* Prices, context windows and rate limits are counted in tokens, not words.
  English is ~4 chars/token; code, non-English text and numbers cost more.
* Tokenization explains classic failures: counting letters in "strawberry",
  arithmetic on long numbers, odd behaviour around leading spaces.
* Different models have different tokenizers, so token counts don't transfer.

Run:  uv run python -m hermes_lite.internals.bpe
"""

from __future__ import annotations

import re
from collections import Counter

# Split text into chunks before BPE so merges never cross word boundaries
# (a simplified version of the GPT-2 pre-tokenizer regex).
PRETOKENIZE = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?\d{1,3}| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+")


def _count_pairs(chunks: list[list[int]], weights: list[int]) -> Counter:
    counts: Counter = Counter()
    for ids, w in zip(chunks, weights, strict=True):
        for pair in zip(ids, ids[1:], strict=False):
            counts[pair] += w
    return counts


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}  # (a, b) -> new token id, in learned order
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (one token per byte)")
        # Unique chunks with their frequencies: much faster than the raw text.
        chunk_counts = Counter(PRETOKENIZE.findall(text))
        chunks = [list(c.encode("utf-8")) for c in chunk_counts]
        weights = list(chunk_counts.values())

        for new_id in range(256, vocab_size):
            pairs = _count_pairs(chunks, weights)
            if not pairs:
                break
            best = max(pairs, key=lambda p: pairs[p])
            if pairs[best] < 2:
                break  # nothing repeats any more
            chunks = [_merge(ids, best, new_id) for ids in chunks]
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            if verbose:
                print(f"merge {new_id - 255:>4}: {self.vocab[best[0]]!r} + {self.vocab[best[1]]!r} -> {self.vocab[new_id]!r} ({pairs[best]}x)")

    def _encode_chunk(self, ids: list[int]) -> list[int]:
        while len(ids) >= 2:
            # Apply the EARLIEST-learned merge available; that reproduces training order.
            pair = min(zip(ids, ids[1:], strict=False), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in PRETOKENIZE.findall(text):
            out.extend(self._encode_chunk(list(chunk.encode("utf-8"))))
        return out

    def decode(self, ids: list[int]) -> str:
        # errors="replace": a token sequence can end mid-way through a multi-byte character.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def tokens(self, text: str) -> list[str]:
        """The pieces, for display: shows exactly how text gets chopped up."""
        return [self.vocab[i].decode("utf-8", errors="replace") for i in self.encode(text)]


if __name__ == "__main__":
    corpus = (
        "The agent reads the file, then the agent edits the file, then the agent runs the tests. "
        "Tokens are the units models read and the units you pay for. " * 20
    )
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=300, verbose=False)
    for sample in ["the agent runs the tests", "strawberry", "12345678", "naïve 🚀"]:
        ids = tok.encode(sample)
        print(f"{sample!r:28} -> {len(ids):>2} tokens {tok.tokens(sample)}")
        assert tok.decode(ids) == sample
