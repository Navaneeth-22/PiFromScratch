"""Data engineering for AI systems (Part 11) and private fine-tuning data (Part 12).

    corpus.py        a generated stand-in for messy company data, with ground truth
    ingest.py        parse, normalise, boilerplate, PII, quality, chunk with metadata, incremental sync (lesson 61)
    dedup.py         exact hashing, MinHash and LSH near-duplicate detection (lesson 62)
    quality.py       heuristic quality rules with reasons, data contracts (lesson 62)
    datasets_eng.py  synthetic questions with filters, labelling agreement, group splits, contamination (lesson 64)
    sft.py           chat logs to an SFT set: selection, keyed pseudonyms, loss masks, packing, lineage (lesson 65)
    privacy.py       n-gram memorisation, canary exposure, membership inference, DP-SGD (lesson 66)
    ft_ops.py        release gates by slice, LoRA adapter memory, erasure plans through lineage (lesson 67)

The vector database for lesson 63 is ``hermes_lite.rag.vectordb``.

    uv run python -m hermes_lite.data          # every number lessons 61-64 quote
    uv run python -m hermes_lite.data.ft_demo  # every number lessons 65-67 quote
"""
