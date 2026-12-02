"""Lessons 17-19: chunking, embeddings, HNSW, hybrid retrieval, reranking, metrics."""

import json
import math

import numpy as np
import openai
import pytest

from hermes_lite.rag.chunking import chunk_markdown, chunk_python, chunk_text
from hermes_lite.rag.embeddings import HashingEmbedder, ProviderEmbedder
from hermes_lite.rag.hnsw import HNSW, recall_at_k
from hermes_lite.rag.knowledge import KnowledgeBase, rrf
from hermes_lite.rag.metrics import evaluate, ndcg_at_k, reciprocal_rank
from hermes_lite.rag.rerank import llm_reranker, rewrite_query
from hermes_lite.tools.registry import registry

MD = """# Setup
Intro text.

## Install
Run `uv sync` to install.

```bash
# not a heading
```

## Configure
Set GROQ_API_KEY.

# Usage
Run hermes-lite.
"""

PY = '''import os


def alpha():
    return 1


@decorator
def beta():
    return 2


class Gamma:
    pass
'''


def test_markdown_chunks_carry_heading_paths_and_line_numbers():
    chunks = chunk_markdown(MD, "README.md", max_chars=200)
    headings = [c.heading for c in chunks]
    assert headings == ["Setup", "Setup > Install", "Setup > Configure", "Usage"]
    install = chunks[1]
    assert install.start_line == 4 and "# not a heading" in install.text  # code fences aren't headings
    assert install.citation.startswith("README.md:4-")


def test_python_chunks_split_at_definitions_keeping_decorators():
    chunks = chunk_python(PY, "m.py")
    names = [c.heading for c in chunks]
    assert names == ["", "alpha", "beta", "Gamma"]
    assert chunks[2].text.startswith("@decorator")


def test_text_chunks_respect_max_size():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, "t.txt", max_chars=500)
    assert len(chunks) > 3 and all(len(c.text) <= 500 for c in chunks)


def test_hashing_embedder_is_deterministic_and_lexically_similar():
    e = HashingEmbedder(256)
    a, b, c = e.embed(["retry with exponential backoff", "exponential backoff retries", "chocolate cake recipe"])
    assert np.isclose(np.linalg.norm(a), 1)
    assert a @ b > a @ c
    assert np.allclose(e.embed(["same"]), HashingEmbedder(256).embed(["same"]))


def test_provider_embedder_batches_requests(fake_llm):
    client = openai.OpenAI(base_url=fake_llm.base_url, api_key="x")
    emb = ProviderEmbedder(client, "fake-embed", batch_size=2)
    vectors = emb.embed(["a", "b", "c"])
    assert vectors.shape == (3, 64) and emb.dim == 64
    assert fake_llm.embedding_requests == [["a", "b"], ["c"]]


def test_hnsw_recall_is_high_and_tunable():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(400, 16)).astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    index = HNSW(16, M=8, ef_construction=60)
    for v in data:
        index.add(v)
    assert index.search(data[7], k=1)[0][0] == 7  # a stored vector finds itself
    low, high = recall_at_k(index, data, data[:30], 10, 10), recall_at_k(index, data, data[:30], 10, 100)
    assert high >= low and high > 0.95


def test_rrf_rewards_agreement():
    scores = rrf([[1, 2, 3], [3, 1, 4]])
    assert max(scores, key=scores.get) == 1  # ranked high by both
    assert math.isclose(scores[4], 1 / 63)


@pytest.fixture
def kb(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "retries.md").write_text("# Retries\nUse exponential backoff with jitter when you get HTTP 429.\n")
    (docs / "memory.md").write_text("# Memory\nMEMORY.md stores durable facts with a character limit.\n")
    (docs / "code.py").write_text("def parse_config(path):\n    '''Read ERR_CONFIG_404 settings.'''\n")
    base = KnowledgeBase(tmp_path / "kb.db")
    base.docs = docs
    base.add_path(docs)
    return base


def test_knowledge_base_search_modes(kb):
    assert kb.count() == 3
    assert kb.search("ERR_CONFIG_404", k=1, mode="bm25")[0].chunk.source == "code.py"  # exact identifier
    top = kb.search("backoff jitter 429", k=1)[0]
    assert top.chunk.source == "retries.md" and set(top.signals) == {"bm25_rank", "vector_rank"}


def test_incremental_indexing(kb):
    stats = kb.add_path(kb.docs)
    assert stats["unchanged"] == 3 and stats["chunks"] == 0
    (kb.docs / "memory.md").write_text("# Memory\nNow about skills instead.\n")
    (kb.docs / "code.py").unlink()
    stats = kb.add_path(kb.docs)
    assert stats["updated"] == 1 and stats["removed"] == 1
    assert kb.count() == 2 and kb.search("ERR_CONFIG_404", mode="bm25") == []


def test_index_refuses_a_different_embedder(tmp_path, kb):
    with pytest.raises(ValueError, match="Rebuild"):
        KnowledgeBase(tmp_path / "kb.db", HashingEmbedder(64))


def test_llm_reranker_reorders(fake_llm, kb):
    client = openai.OpenAI(base_url=fake_llm.base_url, api_key="x")
    hits = kb.search("facts", k=3, mode="vector")
    best = [i for i, h in enumerate(hits) if h.chunk.source == "code.py"][0]
    fake_llm.add({"content": json.dumps({"grades": [{"id": i, "score": 10 if i == best else 1} for i in range(len(hits))]})})
    reranked = llm_reranker(client, "m")("facts", hits)
    assert reranked[0].chunk.source == "code.py" and reranked[0].signals["rerank"] == 10


def test_query_rewrite(fake_llm):
    fake_llm.add({"content": '{"query": "configure the Gemini fallback provider"}'})
    client = openai.OpenAI(base_url=fake_llm.base_url, api_key="x")
    q = rewrite_query(client, "m", [{"role": "user", "content": "tell me about fallbacks"}], "and gemini?")
    assert q == "configure the Gemini fallback provider"


def test_metrics():
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert ndcg_at_k(["a", "b"], {"a": 1.0}, 2) == 1.0
    assert ndcg_at_k(["b", "a"], {"a": 1.0}, 2) == pytest.approx(1 / math.log2(3))
    m = evaluate([(["a", "x"], {"a"}), (["x", "y"], {"a"})], k=2)
    assert m["hit_rate@2"] == 0.5 and m["mrr"] == 0.5


def test_knowledge_search_tool(ctx, kb):
    ctx.knowledge = kb
    out = json.loads(registry.dispatch("knowledge_search", '{"query": "character limit memory"}', ctx))
    assert out["results"][0]["citation"].startswith("memory.md:")


def test_agent_only_offers_knowledge_tool_when_indexed(make_agent, kb, tmp_path):
    assert "knowledge_search" not in make_agent().allowed_tools
    assert "knowledge_search" in make_agent(knowledge=kb).allowed_tools
    empty = KnowledgeBase(tmp_path / "empty.db")
    assert "knowledge_search" not in make_agent(knowledge=empty).allowed_tools
