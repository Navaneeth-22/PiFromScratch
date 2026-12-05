"""Data engineering for AI systems (Part 10) and private fine-tuning data (Part 11).

    corpus.py        a generated stand-in for messy company data, with ground truth
    ingest.py        parse, normalise, boilerplate, PII, quality, chunk with metadata, incremental sync (lesson 55)
    dedup.py         exact hashing, MinHash and LSH near-duplicate detection (lesson 56)
    quality.py       heuristic quality rules with reasons, data contracts (lesson 56)
    datasets_eng.py  synthetic questions with filters, labelling agreement, group splits, contamination (lesson 58)
    sft.py           chat logs to an SFT set: selection, keyed pseudonyms, loss masks, packing, lineage (lesson 59)
    privacy.py       n-gram memorisation, canary exposure, membership inference, DP-SGD (lesson 60)
    ft_ops.py        release gates by slice, LoRA adapter memory, erasure plans through lineage (lesson 61)

The vector database for lesson 57 is ``hermes_lite.rag.vectordb``.

    uv run python -m hermes_lite.data          # every number lessons 55-58 quote
    uv run python -m hermes_lite.data.ft_demo  # every number lessons 59-61 quote
"""
