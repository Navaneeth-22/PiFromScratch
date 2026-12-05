# Capstone 9: A document intake pipeline with human review and a data flywheel

> **After Part 9** · **Time:** 2-3 weeks part-time · **Builds on lessons** 46 (workflow patterns),
> 48 (prompt management), 49 (guardrails and PII), 51 (multimodal), 52 (LLMOps and the data
> flywheel), 53 (ML fundamentals), plus 14 and 20 · **Rules:** [capstones README](README.md)

## Why this project

Much real-world AI engineering is unglamorous and valuable: turning documents (receipts, invoices,
forms, ID cards) into structured data, with a human checking the uncertain ones. Companies pay for
it because it replaces hours of manual data entry. What separates a demo from a product is
everything around the model call:

- **knowing when to trust it**, so most documents go straight through and only the doubtful ones
  reach a person;
- **learning from the person's corrections**, so it improves every week;
- **noticing when the inputs change**, such as a new vendor with a new layout.

You'll build that whole loop and measure it on a public benchmark. The headline numbers are the
kind a business understands: *X% of documents processed with no human touch, at 99% field
accuracy*.

## What you're building

A service and a review UI:

```
upload (image or PDF) ─► classify ─► extract fields (vision model) ─► validate ─► confidence
                                                                                     │
                     ┌───────────────── high confidence: auto-approve ◄──────────────┤
                     ▼                                                               ▼
                 export (JSON/CSV/DB)     ◄──── approved ────   human review queue (UI): correct fields
                                                                        │
                                       corrections ─► eval set + few-shot examples ─► next prompt version
```

Use the [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) receipts dataset
(1,000 receipts with labelled fields, split into train, dev and test). [SROIE](https://rrc.cvc.uab.es/?ch=13)
is an alternative or an extra. Mix in some PDFs of your own (generated invoices are fine) to
exercise the PDF path.

## Rules for this capstone

- **Allowed:** any vision-capable model (a free-tier API or a local one through Ollama), FastAPI,
  `pydantic`, SQLite or Postgres, Streamlit or a small web front end for the review UI, PDF and
  image libraries, scikit-learn for the classical baseline, an OCR engine (Tesseract or similar)
  as an *input* to your pipeline if you choose.
- **Write yourself:** the workflow, validation rules, confidence scoring and calibration, the
  review queue, prompt versioning, the experiment framework, the flywheel and drift detection.
- **Not allowed:** document AI services that do the extraction end to end (cloud form parsers and
  similar). You can benchmark against one in the write-up.
- **Privacy:** treat documents as containing personal data, even public datasets, because your
  design must work for real ones.

## Milestones

### M1: Extraction with schemas and validation
Extract the fields (merchant, date, line items with quantities and prices, subtotal, tax, total)
into a typed schema, from images and PDFs.

**Done when**
- [ ] Output always validates against the schema (repair on failure, as in lesson 14).
- [ ] Business-rule validation catches inconsistencies: line items should sum to the subtotal, and
      subtotal plus tax should equal the total. Failures lower confidence instead of being silently
      accepted.
- [ ] Field-level precision, recall and F1 on CORD's test split, with confidence intervals and a
      matching rule you define (normalised numbers and dates, fuzzy text matching for names).

### M2: A classical baseline
Lesson 53 matters here. Build a non-LLM baseline for at least one part of the problem, for example
OCR plus regular expressions and heuristics for totals and dates, or a document-type classifier
using TF-IDF and logistic regression.

**Done when**
- [ ] The baseline's accuracy, cost and latency are in the results table next to the LLM's. If the
      cheap baseline is good enough for some fields, say so, and consider using it.

### M3: Confidence and straight-through processing
Each document gets a confidence score built from signals you choose: validation results,
agreement between two extractions (two prompts, or two models), the model's token log
probabilities if available, or OCR cross-checks. Choose the auto-approve threshold from data.

**Done when**
- [ ] A calibration plot: when the pipeline says 90% confident, is it right about 90% of the time?
- [ ] A curve of straight-through rate against field accuracy of auto-approved documents, with
      your chosen operating point (for example, 99% accuracy) and its straight-through rate on the
      test set.
- [ ] The threshold is chosen on dev and reported on test, never tuned on test.

### M4: The human review loop
A review UI showing the document beside the extracted fields, highlighting the low-confidence
ones, where a reviewer corrects and approves. Every correction is stored.

**Done when**
- [ ] Reviewing a document takes a few clicks, and the UI is in the README demo.
- [ ] Workflow states survive restarts, and two reviewers can't approve the same document twice.
- [ ] PII is handled deliberately: logs and traces are redacted, there's a retention policy for
      raw documents, and DESIGN.md explains what's stored, where and for how long.

### M5: Prompt versions, experiments and the flywheel
Prompts are versioned artefacts, not strings in code. Corrections flow back: they become new
evaluation cases and a pool of few-shot examples (for example, retrieved by similar layout or
merchant).

**Done when**
- [ ] Every extraction records the prompt version and model that produced it.
- [ ] An experiment compares two prompt versions on the same documents with a paired test (lesson 20).
- [ ] **The flywheel works:** simulate several weeks by feeding the training split through review
      in batches (using the labels as the "reviewer"). After each batch, the new examples and
      prompt are evaluated on the fixed test set. Plot field F1 and straight-through rate after
      each round.

### M6: Drift detection
Inputs change: a new merchant, a new layout, phone photos instead of scans.

**Done when**
- [ ] You monitor signals that don't need labels (confidence distribution, validation failure
      rate, review correction rate, input statistics) and alert when they shift.
- [ ] A simulated drift (for example, introduce a held-out group of layouts or degraded images) is
      detected, and you show how the flywheel recovers.

## The measurement

| Setup | Field F1 (95% CI) | Straight-through rate at 99% accuracy | Cost per document | p50 latency |
|---|---|---|---|---|
| Classical baseline (where applicable) | | | | |
| Vision model, zero-shot, prompt v1 | | | | |
| + validation rules and repair | | | | |
| + confidence from two extractions | | | | |
| After flywheel round 1 / 2 / 3 / ... | | | | |

Plus F1 per field (totals are usually easier than line items), the calibration plot, the
straight-through curve, and the drift experiment's timeline.

## Stretch goals (one is needed for Portfolio-ready)
- **Ask questions over the extracted data** with a text-to-SQL agent (lesson 50): "how much did we
  spend at coffee shops last month?"
- **Multi-agent review:** a second "auditor" model checks the extractor's work on high-value
  documents. Measure whether it catches errors cheaply enough to be worth it.
- **A small fine-tuned extractor** trained on the corrections, compared with prompting a large model.
- **Voice:** a reviewer can correct fields by speaking ("the total is 42.50").

## Where people get stuck
- What should happen when the model is confident and the totals don't add up? And when it's unsure
  but they do?
- How do you compare "Starbucks Coffee #1234" with "STARBUCKS"? Where's the line between a match
  and a miss?
- Few-shot examples improve accuracy but multiply prompt size with images. How do you keep the cost
  down?
- Your straight-through rate is great on dev and drops on test. What went wrong?
- If reviewers rubber-stamp everything, your flywheel learns their mistakes. How would you notice?

## Questions the review (and interviews) will ask
1. Walk me through one document from upload to export, including when a human sees it.
2. How did you choose the auto-approve threshold, and what does a wrong auto-approval cost?
3. Is your confidence calibrated? How do you know?
4. Show me the flywheel working. What improved, and when did it stop improving?
5. How would you notice the pipeline quietly getting worse in production?
6. Where is personal data stored, and who can see it?
7. Where did the classical baseline beat the LLM, and what did you do about it?

## Resume bullet (fill in your numbers)
> Built **&lt;name&gt;**, a document-intake pipeline (vision LLM extraction, business-rule
> validation, calibrated confidence, human review UI, versioned prompts and a correction-driven
> data flywheel). On the CORD receipts benchmark it reached **X** field F1 and processed **Y%** of
> documents with no human touch at **99%** field accuracy; three flywheel rounds raised the
> straight-through rate from **A%** to **B%**.

## Getting started
1. Load CORD, look at 30 receipts and their labels, and write the field-matching rule. The rule
   decides what "accuracy" means for everything after it.
2. Get a zero-shot extraction and the evaluation working end to end on the dev split.
3. Design the database tables for documents, extractions, corrections and prompt versions before
   building the UI. The flywheel depends on them.
