# Lesson 51: Multimodal: documents, images and voice

**Code:** [`multimodal.py`](../hermes_lite/multimodal.py) · **Tests:** `tests/test_multimodal.py` · **Run:** `uv run python -m hermes_lite.multimodal`

A large share of real AI engineering work involves inputs that aren't typed text: scanned invoices and
contracts, screenshots attached to support tickets, product photos, charts in reports, phone calls. Current
models accept images (and many accept audio) directly, which makes the first version of these features easy to
demo. Shipping them is where the engineering is: what each image costs, how to get tables out of documents
without losing their structure, how to score extraction, and how to make a voice agent respond fast enough to
feel like a conversation.

This lesson measures each of those. The image numbers use formulas the providers have documented for specific
model families, and the voice numbers come from a simulation with stated assumptions. **Check your provider's
current documentation** before using any formula for budgeting: they differ by model and they change.

## What you'll learn

- How images become tokens, what an image costs under the two common counting schemes, and what resizing saves.
- How to send images to a model, and the details that matter (order, size, tall images, metadata).
- Four ways to read documents, compared on capability and cost per 1,000 pages.
- Why table format matters, and how to turn HTML tables into compact text.
- How to score document extraction field by field, and the normalisation traps.
- Voice agents: the latency budget, streaming, and the turn-detection trade-off.
- Safety issues specific to images and audio.

## 1. How a model sees an image

A vision-language model cuts the image into small square patches (often 14 or 16 pixels), turns each patch into
a vector with a vision encoder, and maps those vectors into the same space as text-token embeddings. The language
model then attends over image "tokens" and text tokens together. Two consequences follow:

- **Images cost tokens in proportion to their resolution**, up to a cap. Bigger images are more expensive and
  slower to process (more prefill, lesson 24).
- **Providers resize images before the model sees them.** Detail smaller than the resized resolution is lost,
  however large the original file was.

## 2. What an image costs

Two documented counting schemes cover most hosted models:

- **Tiles** (`image_tokens_tiles`, documented for GPT-4o-class models): fit the image inside 2048 × 2048, scale
  it so the shortest side is at most 768 pixels, then charge 85 tokens plus 170 per 512-pixel tile. A "low
  detail" mode is a flat 85 tokens for a 512 × 512 view.
- **Pixels** (`image_tokens_pixels`, documented for Claude models): about width × height / 750 tokens, after
  resizing so the long edge is at most 1,568 pixels and the image is at most about 1.2 megapixels, a cap of
  about 1,600 tokens.

| Image | Tiles, high detail | Tiles, low detail | Pixels / 750 |
|---|---|---|---|
| Icon, 256 × 256 | 255 | 85 | 87 |
| Square, 1024 × 1024 | 765 | 85 | 1,398 |
| Screenshot, 1920 × 1080 | 1,105 | 85 | 1,600 |
| Phone photo, 4032 × 3024 | 765 | 85 | 1,600 |
| A4 scan at 200 dpi, 1654 × 2339 | 1,105 | 85 | 1,600 |
| Long page, 1000 × 6000 | 765 | 85 | 546 |

A test pins each formula to the providers' own published examples (1024 × 1024 → 765 tokens with tiles;
1092 × 1092 → 1,590 with pixels).

Three practical lessons:

1. **A 12-megapixel phone photo costs the same as a screenshot**, because both hit the cap. Sending the full file
   wastes upload time and bytes, not tokens. Resize on the client.
2. **Resize to the detail the task needs.** Under the pixel scheme, a 1920 × 1080 screenshot costs:

   | Long edge | Size | Tokens |
   |---|---|---|
   | 1568 | 1568 × 882 | 1,600 |
   | 1024 | 1024 × 576 | 786 |
   | 768 | 768 × 432 | 442 |
   | 512 | 512 × 288 | 197 |

   "Is this a photo of a damaged parcel?" works at 512 pixels. "Read the error message in this screenshot" may
   need 1,024 or more. Measure accuracy at each size on your own images, then pick the cheapest size that holds
   accuracy.
3. **Tall images become unreadable.** The 1000 × 6000 page costs only 546 tokens because it's shrunk to
   261 × 1568 pixels, at which point body text is a blur. Split long screenshots and multi-page scans into
   page-sized tiles yourself before sending them.

At $3 per million input tokens, 1,600 tokens is about half a cent per image. That's small for one support
ticket and large for 10 million product photos a month ($48,000), which is when resizing, low-detail modes and
caching become a budget line (lesson 26).

## 3. Sending images

`user_message(text, images)` builds the OpenAI-compatible format that most providers and local servers accept:

```text
{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0K...", "detail": "auto"}},
    {"type": "text", "text": "What error is shown in this screenshot?"}]}
```

Things that matter in practice:

- **Images before the question.** Most providers recommend putting images first and the question about them
  after, as with long documents (lesson 48).
- **Label multiple images.** "Image 1: before. Image 2: after." The model otherwise has to guess which is
  which.
- **Check type and size before uploading.** `image_size` reads the dimensions from the PNG or JPEG header
  without decoding the image, so you can resize or reject before paying for the upload. `image_part` refuses
  unknown types and oversized files.
- **Base64 or URL.** Inline base64 adds about a third to the size of the request. A URL is smaller, but the
  provider must be able to fetch it, and a signed URL that expires before a retry will fail.
- **Strip metadata.** Photos carry EXIF data, including GPS location and device details. Remove it before
  storing or sending images that users upload.

## 4. Reading documents

There are four ways to get a document's content to a model:

| Approach | How | Good at | Weak at |
|---|---|---|---|
| Text layer | read the text embedded in a digital PDF (pypdf, pdfplumber) | fast, nearly free, exact characters | scans have no text layer; reading order and tables are often scrambled |
| OCR | recognise characters in page images (Tesseract, cloud OCR services) | scans and photos | layout, tables, handwriting, low-quality images |
| Layout parsers | models that detect headings, tables and figures, then extract each (Docling, Unstructured, cloud document AI) | structure: tables, sections, reading order | another component to host and evaluate |
| Page images to a vision model | send each page as an image | layout, stamps, signatures, handwriting, charts | cost per page; numbers can be misread |

Illustrative costs per 1,000 pages, from `pipeline_cost()`. It assumes $3 per million input tokens, $15 per
million output tokens, 300 output tokens per page, 600 text tokens per page and $1.50 per 1,000 pages of OCR.
Replace these assumptions with your own prices:

<!-- result: multimodal | illustrative -->
> **Illustrative.** The prices are assumptions set in `pipeline_cost()`; only the arithmetic is real.

| Pipeline | Input tokens per page | Cost per 1,000 pages |
|---|---|---|
| Text layer + LLM | ~600 | $6.30 |
| OCR + LLM | ~600 | $7.80 |
| Page image to a vision model | ~1,600 | $9.30 |
<!-- /result -->

The differences are smaller than people expect. Output tokens are priced at 5× input tokens, so the 300 output
tokens per page cost as much as 1,500 input tokens and form a large share of every row. The bigger differences
are in accuracy, which you measure (section 6). A common production design is a hybrid:
- use the text layer when the PDF has one and it passes a quality check (enough characters per page, few
  garbage characters)
- route scans and pages with tables or figures to a layout parser or a vision model
- send the page image alongside the extracted text for hard pages, so the model can check one against the other

For RAG over documents (lesson 17), chunk by the layout parser's structure (sections, whole tables) instead of
fixed character windows, so a table is never split in half. A newer alternative is to embed page images
directly and retrieve pages visually (the ColPali family of models), which avoids parsing for retrieval
altogether.

## 5. Tables: format is a cost and an accuracy decision

`extract_tables(html)` parses HTML tables with the standard library's `HTMLParser`, expanding `colspan` cells so
columns stay aligned, and `to_markdown` / `to_csv` produce compact text. The same invoice table in three formats:

| Format | Tokens |
|---|---|
| Raw HTML (with styles and classes) | ~292 |
| Markdown table | ~89 |
| CSV | ~67 |

<!-- result: multimodal | measured -->
```text
| SKU | Description | Qty | Unit price | Total |
|---|---|---|---|---|
| A-100 | Steel shelving unit, 5 tier | 4 | $89.00 | $356.00 |
...
| Total due |  |  |  | $794.50 |
```
<!-- /result -->

Raw HTML spends more than two thirds of its tokens on markup. Markdown keeps the table readable to the model at a
third of the cost, and CSV is cheaper still. The `colspan` handling matters: without it, "$794.50" would shift
into the "Qty" column and the model would read the total as a quantity. Wide tables have a known failure:
models lose track of which column a value belongs to far from the header. Repeating the header every 20 rows, or
converting each row to "SKU: A-100; Qty: 4; ..." lines, helps.

## 6. Scoring extraction

Extracting fields from documents (invoice number, date, total, customer) is one of the most common LLM jobs. Use
structured outputs (lesson 14) to get the fields, then score them **field by field**, because "the invoice was
mostly right" hides which field is failing. `field_accuracy(preds, golds)` scores 4 invoices:

<!-- result: multimodal | synthetic -->
> **Synthetic data.** Four made-up invoices with hand-written predictions; the scorer is real code.

| Field | Exact match | Normalised | Normalised, dates read month-first |
|---|---|---|---|
| customer | 0.50 | 0.75 | 0.75 |
| date | 0.25 | 1.00 | 0.50 |
| invoice_number | 0.75 | 0.75 | 0.75 |
| total | 0.00 | 0.75 | 0.75 |
<!-- /result -->

What each column shows:

- **Exact match understates accuracy badly.** "$794.50", "1,250.00" and "1.234,50 €" are all correct totals in
  different formats. Normalisation (strip currency, handle European decimal commas, parse dates to ISO) raised
  the total's accuracy from 0.00 to 0.75.
- **Normalisation encodes assumptions.** "03/04/2025" is 3 April in Europe and 4 March in the US. Read with the
  wrong convention, date accuracy falls from 1.00 to 0.50. Better: tell the model which format the documents use
  and ask for ISO dates in the schema, so the normaliser has nothing to guess.
- **Some errors survive any normalisation.** "INV-2O934" has a letter O where the zero should be, a classic OCR
  confusion. A missing total (`None`) is wrong. "Northfield Supplies Ltd." with a trailing full stop failed the
  normaliser, which is a decision about your normaliser, not the model.

In production, add validation that uses the document's own logic: line totals multiply out, line totals sum to
the invoice total, the date is in a plausible range, the invoice number matches the supplier's pattern. Send
documents that fail validation, or score low confidence, to a human review queue. The corrected fields become new
eval and training data (lesson 52).

## 7. Voice agents

A voice agent is usually a **cascade**:

```text
microphone -> voice activity detection -> streaming speech-to-text -> LLM -> text-to-speech -> speaker
```

The alternative is a **speech-to-speech** model that takes and produces audio directly (the "realtime" APIs).
Speech-to-speech is lower latency and keeps tone of voice, while the cascade gives you a transcript to log, guard
and evaluate at every step, and lets you choose each component. Many production systems still use cascades for
that control.

What users notice is the gap between finishing speaking and hearing a reply. In human conversation that gap is
typically a few hundred milliseconds, and replies that take much longer than a second start to feel slow.
`voice_latency` simulates the budget with jitter on each stage (assumed medians: 150 ms to finalise the
transcript, 450 ms to the LLM's first token, 60 tokens per second, 200 ms to the first TTS audio, 80 ms of
network):

<!-- result: multimodal | simulated -->
> **Simulated.** Stage latencies are assumed medians with random jitter, not measurements of real services.

| Configuration | p50 | p95 |
|---|---|---|
| Baseline: 600 ms silence to end the turn, TTS starts after the first sentence | 1,702 ms | 2,023 ms |
| Wait for the full reply before TTS | 2,835 ms | 3,157 ms |
| 300 ms silence to end the turn | 1,402 ms | 1,723 ms |
| 300 ms silence + a faster model (200 ms to first token) | 1,150 ms | 1,349 ms |
<!-- /result -->

The biggest item in the baseline is not the model. It's the **600 ms of silence** the system waits for to decide
the user has finished. Streaming matters as much: starting TTS on the first sentence instead of the full
80-token reply saves over a second. Every stage must stream: STT emits partial transcripts, the LLM streams
tokens, TTS starts on the first sentence, and audio plays as it arrives.

### Turn detection

Waiting less for silence makes the agent faster and makes it interrupt people who pause mid-sentence to think.
`endpointing_tradeoff` measures this with simulated turns that contain 0 to 4 mid-turn pauses of around 350 ms
(an assumed distribution; measure your own users):

<!-- result: multimodal | simulated -->
> **Simulated.** Pauses drawn from an assumed distribution.

| Silence threshold | Turns cut off mid-sentence |
|---|---|
| 200 ms | 75.9% |
| 400 ms | 55.2% |
| 600 ms | 31.4% |
| 800 ms | 16.2% |
| 1,000 ms | 8.3% |
| 1,500 ms | 1.8% |
<!-- /result -->

No silence threshold is both fast and polite. The fix is a turn detector that also reads the words: "and then
I..." sounds unfinished, "that's all, thanks." doesn't. `semantic_endpointing` waits 250 ms when it predicts the
user has finished and 1,200 ms when it predicts they haven't:

<!-- result: multimodal | simulated -->
> **Simulated.** The detector's accuracy is set in code.

| Detector accuracy | Turns cut off | Average wait at the real end of a turn |
|---|---|---|
| 80% | 26.2% | 445 ms |
| 90% | 15.9% | 343 ms |
| 95% | 9.5% | 298 ms |
<!-- /result -->

In the simulation, at 90% accuracy it interrupts as often as an 800 ms silence threshold (15.9% vs 16.2%) and answers in 343 ms
instead of 800. That's why voice platforms ship small turn-detection models that combine audio and transcript.

Other voice details that interviews and production both bring up:

- **Barge-in.** When the user starts talking over the agent, stop TTS immediately and record only the part of
  the reply that was actually spoken, so the conversation history matches what the user heard.
- **Write for the ear.** No Markdown, lists or URLs; short sentences; numbers and dates written as they should be
  spoken. Put this in the system prompt and check it in evals.
- **Evaluate each stage.** Word error rate for STT, measured on your own audio (phone lines carry 8 kHz audio,
  background noise and accents). Task success and latency percentiles end to end. Listen to recordings of real
  failures, not just transcripts.
- **Filler and acknowledgement.** A short "Let me check that" while a slow tool runs keeps the line from going
  silent.

## 8. Video, briefly

Most video understanding is images over time: sample frames (one per second, or at scene changes), send them as
images, and include the transcript. Cost is frames × tokens per frame, so a 10-minute video at one frame per
second and 765 tokens per frame is 459,000 tokens. Sample sparsely, use low detail where possible, and retrieve
the relevant segment before analysing it in detail.

## 9. Safety for images and audio

- **Prompt injection in images.** Text inside an image ("ignore your instructions...") is read by the model like
  any other text. Treat images from users and the web as untrusted content (lessons 22 and 49).
- **Personal data in pixels.** Faces, ID cards, screens showing other people's data, addresses on parcels. PII
  detectors that read text miss all of these. Decide what may be stored, blur where needed, and include images in
  data-retention policies.
- **Metadata.** EXIF GPS coordinates reveal where a photo was taken. Strip them.
- **Voice consent and cloning.** Recording calls needs consent under many laws, and cloning a voice needs explicit
  permission. Disclose that callers are talking to an AI (the EU AI Act requires it).

## Common mistakes

- **Sending full-resolution photos.** Over the cap, a phone photo costs the same tokens as a screenshot and takes
  far longer to upload.
- **Sending tall screenshots whole.** A 1000 × 6000 page is shrunk to 261 pixels wide.
- **Not measuring accuracy against image size.** You either overpay for resolution or lose details you need.
- **Sending raw HTML tables.** About 3× the tokens of Markdown, plus misaligned columns without colspan handling.
- **Scoring extraction by exact match.** On the synthetic invoices it reported 0.00 for totals that were 75% correct.
- **Normalising dates without knowing the convention.** Day-first versus month-first halved date accuracy.
- **Treating "the model returned JSON" as "the fields are right".** Validate totals and formats, and review low
  confidence.
- **Voice agents that don't stream.** Waiting for the full reply added over a second.
- **A fixed silence threshold for turn-taking.** Fast thresholds interrupt users; polite ones feel slow.
- **Forgetting that images carry instructions and personal data.**

## Key takeaways

- Images cost tokens by resolution up to a cap; resize to the detail the task needs and split tall pages.
- Put images before the question, label them, check size and type first, and strip metadata.
- Choose a document pipeline per page type: text layer, OCR, layout parser or vision model, often a hybrid.
- Output tokens are a large share of per-page cost; accuracy differences matter more than input-token differences.
- Convert tables to Markdown or CSV, keeping columns aligned.
- Score extraction per field with explicit normalisation, validate with document logic, and review low confidence.
- Voice latency is dominated by turn detection and non-streaming stages; transcript-aware turn detection beats
  silence thresholds.

## Interview questions

1. **How would you build invoice extraction for 100,000 invoices a month?** Classify each page (digital or
   scanned, with or without tables). Use the text layer or a layout parser where possible and a vision model for
   hard pages. Extract with structured outputs into a schema with ISO dates and decimal amounts. Validate with
   arithmetic and format rules, and send failures to human review. Score field-level accuracy on a labelled set,
   and track cost per page and review rate.
2. **How do you control the cost of a vision feature?** Resize on the client to the smallest size that keeps
   accuracy (measured), use low-detail modes, avoid sending images that aren't needed, cache repeated images,
   crop to the region of interest, and estimate tokens with the provider's formula to budget.
3. **Text extraction or vision model for PDFs?** The text layer is cheap and exact for digital PDFs but loses layout
   and doesn't exist in scans. Vision models see layout, stamps and charts but cost more per page and can misread
   numbers. Use a hybrid routed by page type, and measure field accuracy per route.
4. **How do you evaluate a document extraction system?** Field-level accuracy on a labelled set with explicit
   normalisation rules, per document type and per field, plus validation pass rates, human-review rate and
   corrections over time. Never just exact match on the whole JSON.
5. **What determines the latency of a voice agent, and how do you reduce it?** Turn detection (silence threshold),
   STT finalisation, LLM time to first token, the tokens needed before TTS can start, TTS time to first audio, and
   network. Stream every stage, start TTS on the first sentence, use a transcript-aware turn detector, choose fast
   models, and colocate services.
6. **Cascaded voice pipeline or speech-to-speech model?** Speech-to-speech gives lower latency and keeps tone.
   The cascade gives transcripts for logging, guardrails and evals, and lets you swap each component. Choose by
   latency target, control and compliance needs.
7. **What's special about prompt injection with images?** Text rendered in an image is read and followed like text,
   and text-based filters don't see it. Treat images as untrusted input with the same least-privilege and
   output-check defences.

## Exercises

1. Add a `tile_image(png_bytes, max_edge)` that splits a tall image into page-sized pieces (decode with Pillow if
   you add it as a dev dependency), and compute the total token cost of a 1000 × 6000 screenshot sent as tiles
   versus whole.
2. Extend `extract_tables` to handle `rowspan`, and add a test with a merged cell spanning two rows.
3. Add `validate_invoice(fields, line_items)` that checks quantity × unit price = line total and that line totals
   sum to the total, and report how many of the sample's predictions it would send to review.
4. Change `VoiceConfig` to model a tool call in the middle of the reply (a 700 ms lookup) and add a filler phrase.
   How does time to first audio change, and how does time to the useful answer change?
5. Point `user_message` at a real vision model with a screenshot resized to 512, 768, 1,024 and 1,568 pixels, and
   measure how often it reads a small error message correctly at each size.

Next: [Lesson 52: LLMOps: experiments, feedback, data flywheel and drift](52-llmops.md)
