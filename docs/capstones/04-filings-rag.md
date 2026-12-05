# Capstone 4: A financial filings analyst, measured on FinanceBench

> **After Part 4** · **Time:** 2-3 weeks part-time · **Builds on lessons** 17-19 (chunking,
> embeddings, vector search, hybrid search, reranking, RAG evaluation), plus 14 (structured
> outputs) and 21 (LLM-as-judge) · **Rules:** [capstones README](README.md)

## Why this project

"I built a chatbot over my PDFs" is on thousands of resumes, and recruiters skim past it. This
capstone stands out in three ways:

1. **Hard documents.** SEC 10-K and 10-Q filings run to hundreds of pages, with dense tables, and
   questions that need the right company, the right fiscal year and some arithmetic.
2. **A public benchmark.** [FinanceBench](https://github.com/patronus-ai/financebench) (Patronus
   AI, 2023) is a set of financial questions with expert answers and evidence pages. The paper
   shows that naive retrieval setups with strong models fail on a large share of the questions.
   You'll report your score on its open set of **150 questions over 84 filings**, so your number
   means something to people who know the field.
3. **Ablations.** You'll show which component earns its keep, with confidence intervals, and what
   still fails and why.

## What you're building

```bash
fin ingest data/pdfs/                       # parse, chunk, index, with metadata
fin ask "What was 3M's FY2018 capital expenditure in USD millions?"
fin eval --config configs/hybrid_rerank.yaml --trials 1
fin serve                                   # a small web UI
```

Answers cite their sources: document, page, and the passage or table they used. When the evidence
isn't there, the system says so instead of guessing. The web UI (Streamlit or Gradio is fine)
shows the answer with citations you can click to see the page.

## Rules for this capstone

- **Allowed:** PDF extraction libraries (`pdfplumber`, PyMuPDF, `unstructured`, `docling`),
  embedding models (API or local via `sentence-transformers`), a cross-encoder reranker model,
  `numpy`, FAISS or `hnswlib` for the vector index, SQLite, Streamlit or Gradio.
- **Write yourself:** chunking, BM25 (or SQLite FTS5 with your own query handling), hybrid fusion,
  metadata filtering, the retrieval pipeline, prompting, citations, the calculator tool and the
  whole evaluation.
- **Not allowed:** LangChain, LlamaIndex, Haystack, RAGAS, or any hosted "RAG as a service".
- Check the dataset's licence and note it in your README. Don't commit the PDFs if the licence
  doesn't allow redistribution; download them with a script instead.

## Milestones

### M1: Ingestion that keeps structure
Extract text *and tables* from the filings, keep page numbers, and attach metadata to every chunk:
company, document type, fiscal year or period, section (when you can detect it).

**Done when**
- [ ] Tables survive extraction in a form a model can read (for example, Markdown tables with their
      row and column headers), checked by hand on 10 tables you picked at random.
- [ ] Every chunk knows its document and page; citations will rely on it.
- [ ] Ingestion is idempotent and incremental: re-running doesn't duplicate chunks, and a new PDF
      is added without re-indexing everything.
- [ ] You've compared at least two chunking strategies (for example, fixed-size vs
      structure-aware) and kept the evidence.

### M2: Hybrid retrieval with metadata filters
BM25 and dense retrieval, fused (for example with reciprocal rank fusion), with filters applied
from the question: "3M FY2018" should only search 3M's FY2018 filing.

**Done when**
- [ ] Company and period are extracted from the question with structured output and used as
      filters, with a fallback when extraction is unsure.
- [ ] Retrieval recall is measured using FinanceBench's evidence page labels: is the evidence page
      in the top k? (See the measurement section.)

### M3: Reranking
Rerank the top candidates with a cross-encoder or an LLM, and measure whether it's worth its latency.

**Done when**
- [ ] The ablation table shows recall and answer accuracy with and without reranking, and the
      latency it adds.

### M4: Answers with citations, arithmetic and abstention
Generate answers that cite their passages. Questions like "what's the operating margin?" need
arithmetic: give the model a calculator tool rather than trusting its mental maths. When the
retrieved evidence doesn't support an answer, abstain.

**Done when**
- [ ] Every claim in an answer points to a passage, and a check confirms that cited numbers
      actually appear in the cited passage.
- [ ] Arithmetic goes through the tool, and you've measured the accuracy difference on questions
      that need calculation.
- [ ] You report how often the system abstains, and how often it abstains when it shouldn't have.

### M5: Evaluation you can trust
Grade answers with an LLM judge using a rubric (numbers within a tolerance, units, the right
period). **Calibrate the judge:** grade at least 40 answers by hand and report agreement (accuracy
against your labels and Cohen's kappa).

**Done when**
- [ ] The whole evaluation runs from one command and writes a results file per configuration.
- [ ] Judge agreement with your labels is reported, along with the disagreements you looked at.
- [ ] The results have bootstrap confidence intervals.

### M6: Error analysis and the UI
Classify at least 30 failures by cause, fix the biggest category, and measure again. Ship the web
UI with clickable citations.

**Done when**
- [ ] RESULTS.md has the failure breakdown, the fix and the before-and-after numbers.
- [ ] The README has a demo GIF of the UI answering a question and showing the cited page.

## The measurement

Run every configuration on all 150 questions. Build the naive baseline too: fixed-size chunks,
dense retrieval only, no filters, no reranking, no calculator.

| Configuration | Evidence page recall@5 | Answer accuracy (95% CI) | Abstained | Cost per question | p50 latency |
|---|---|---|---|---|---|
| Naive baseline (dense only, fixed chunks) | | | | | |
| + structure-aware chunking | | | | | |
| + BM25 hybrid | | | | | |
| + metadata filters | | | | | |
| + reranking | | | | | |
| + calculator tool | | | | | |

Also report accuracy by FinanceBench question type, and read the paper's results section: put your
numbers next to theirs, making clear which model and setup each number comes from. A difference
in models makes the comparison approximate, so say so.

## Stretch goals (one is needed for Portfolio-ready)
- **Agentic retrieval:** let the model issue several searches (for example "find revenue, then
  find cost of revenue") and compare against single-shot retrieval on multi-hop questions.
- **Your own retrieval index:** implement HNSW or IVF yourself and compare recall and latency with
  FAISS.
- **A local stack:** run everything on Ollama with local embeddings, and put the numbers next to
  the API model's.
- **Fine-tune the embedding model** on question/evidence pairs you generate (not from the test
  set), and measure the recall change.

## Where people get stuck
- A question asks about "FY2022" and the filing covers a fiscal year ending in June. What does
  your metadata say?
- The same number appears in the 10-K for three different years (current and prior-year columns).
  How does the model know which column it's reading?
- How do you grade "$1,577 million" against "1.58 billion"?
- Your judge says 70% correct, and your own reading says 55%. Which do you report, and what do
  you change?
- Reranking improves recall@5 but not accuracy. Why might that be?

## Questions the review (and interviews) will ask
1. Walk me through what happens between a question and an answer, with the data at each stage.
2. Why hybrid retrieval? Show me a question that BM25 gets and dense doesn't, and vice versa.
3. How did you choose chunk size? What happens to tables at chunk boundaries?
4. How do you know your judge is right?
5. What's your biggest remaining failure category, and what would fix it?
6. What would change if the corpus grew to 100,000 filings?
7. How do you stop the model from making up a number that isn't in the filing?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, a RAG system for SEC filings: table-aware ingestion, hybrid BM25 + dense
> retrieval with metadata filters, reranking, tool-based arithmetic and cited answers. On
> FinanceBench's 150-question open set it answered **X%** correctly (95% CI **a-b**) vs **Y%** for a
> naive vector-search baseline I also built, with evidence-page recall@5 of **Z%**.

## Getting started
1. Download the open set and the PDFs. Read 20 questions and find their answers by hand in the
   filings. You'll learn what's hard faster than any other way.
2. Build the evaluation and the naive baseline first, end to end. Every later change is then just
   a new row in the table.
3. Spend real time on table extraction. It decides more of the final score than most of the
   retrieval choices.
