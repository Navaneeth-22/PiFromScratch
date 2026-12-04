"""Multimodal inputs: images, documents and voice, and what each costs (lesson 51).

Models that read images and audio change what an AI feature can take as
input: screenshots, scanned invoices, photos, phone calls. They also change the
cost and latency maths. This module provides:

* ``image_tokens_tiles`` / ``image_tokens_pixels``: estimate what an image costs
  under the two documented counting schemes (512-pixel tiles, or pixels / 750),
  so you can see what resizing saves. Check your provider's current docs: the
  formulas differ by model and change.
* ``image_size`` / ``image_part`` / ``user_message``: read PNG and JPEG
  dimensions from the file header and build OpenAI-compatible image messages.
* ``extract_tables`` / ``to_markdown`` / ``to_csv``: turn HTML tables into compact
  text, and compare formats by token count.
* ``pipeline_cost``: per-page cost of text-layer extraction, OCR + LLM, and
  sending page images to a vision model.
* ``field_accuracy``: score structured extraction field by field, with
  normalisation for dates and amounts.
* ``voice_latency`` / ``endpointing_tradeoff``: simulate time-to-first-audio for a
  voice agent and the silence-threshold trade-off in turn detection.

    uv run python -m hermes_lite.multimodal
"""

from __future__ import annotations

import base64
import csv
import io
import math
import random
import re
import struct
import zlib
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from hermes_lite.llm import estimate_tokens

# ---- image token estimates --------------------------------------------------------------------------


def image_tokens_tiles(width: int, height: int, detail: str = "high") -> int:
    """512-px tile counting, as documented for GPT-4o-class models: 85 base + 170 per tile.

    High detail: fit inside 2048 x 2048, then scale so the shortest side is at most 768, then count 512-px tiles.
    Low detail: a flat 85 tokens (the model sees a 512 x 512 version).
    """
    if detail == "low":
        return 85
    s = min(1.0, 2048 / max(width, height))
    w, h = width * s, height * s
    s = min(1.0, 768 / min(w, h))
    w, h = w * s, h * s
    return 85 + 170 * math.ceil(w / 512) * math.ceil(h / 512)


def image_tokens_pixels(width: int, height: int, max_edge: int = 1568, max_pixels: float = 1.2e6) -> int:
    """Pixel counting, as documented for Claude models: about width x height / 750 tokens, after a resize that
    keeps the long edge at most 1568 px and the image at most about 1.2 megapixels."""
    s = min(1.0, max_edge / max(width, height), math.sqrt(max_pixels / (width * height)))
    return round(width * s * height * s / 750)


def resized(width: int, height: int, max_edge: int) -> tuple[int, int]:
    s = min(1.0, max_edge / max(width, height))
    return round(width * s), round(height * s)


# ---- image files and messages ------------------------------------------------------------------------
def image_size(data: bytes) -> tuple[int, int]:
    """(width, height) from a PNG or JPEG header, without decoding the image."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return w, h
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:  # markers with no length field
                i += 2
                continue
            length = struct.unpack(">H", data[i + 2:i + 4])[0]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # start-of-frame: holds the size
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return w, h
            i += 2 + length
    raise ValueError("not a PNG or JPEG file")


def make_png(width: int, height: int, rgb: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    """A valid solid-colour PNG, built with the standard library (for tests and demos)."""
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def image_part(data: bytes | Path, detail: str = "auto", max_bytes: int = 20_000_000) -> dict[str, Any]:
    """An OpenAI-compatible image content part with the image inlined as a base64 data URL."""
    blob = data.read_bytes() if isinstance(data, Path) else data
    if len(blob) > max_bytes:
        raise ValueError(f"image is {len(blob):,} bytes; resize it below {max_bytes:,} first")
    mime = "image/png" if blob[:4] == b"\x89PNG" else "image/jpeg" if blob[:2] == b"\xff\xd8" else None
    if mime is None:
        raise ValueError("unsupported image type")
    url = f"data:{mime};base64,{base64.b64encode(blob).decode()}"
    return {"type": "image_url", "image_url": {"url": url, "detail": detail}}


def user_message(text: str, images: list[bytes | Path] = (), detail: str = "auto") -> dict[str, Any]:  # type: ignore[assignment]
    """Text first or images first? Most providers recommend images before the question that refers to them."""
    parts: list[dict[str, Any]] = [image_part(img, detail) for img in images]
    return {"role": "user", "content": [*parts, {"type": "text", "text": text}]}


# ---- documents: tables and formats ---------------------------------------------------------------------
class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._span = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell, self._span = [], int(dict(attrs).get("colspan") or 1)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self._row += [text] + [""] * (self._span - 1)  # keep columns aligned under merged cells
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def extract_tables(html: str) -> list[list[list[str]]]:
    p = _TableParser()
    p.feed(html)
    return [t for t in p.tables if t]


def to_markdown(table: list[list[str]]) -> str:
    width = max(len(r) for r in table)
    rows = [r + [""] * (width - len(r)) for r in table]
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def to_csv(table: list[list[str]]) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(table)
    return buf.getvalue()


def text_tokens(text: str) -> int:
    return estimate_tokens([{"role": "user", "content": text}])


SAMPLE_INVOICE = """<html><body><div class="hdr"><h1 style="font-family:Arial">Invoice INV-20931</h1>
<p>Date: 03/04/2025 &nbsp; Customer: Northfield Supplies Ltd</p></div>
<table class="items" border="1" cellpadding="4" style="border-collapse:collapse;width:100%">
<thead><tr style="background:#eee"><th>SKU</th><th>Description</th><th>Qty</th><th>Unit price</th><th>Total</th></tr></thead>
<tbody>
<tr><td class="sku">A-100</td><td class="desc">Steel shelving unit, 5 tier</td><td class="num">4</td><td class="num">$89.00</td><td class="num">$356.00</td></tr>
<tr><td class="sku">B-220</td><td class="desc">Storage bins, pack of 12</td><td class="num">10</td><td class="num">$24.50</td><td class="num">$245.00</td></tr>
<tr><td class="sku">C-031</td><td class="desc">Label printer tape</td><td class="num">6</td><td class="num">$12.25</td><td class="num">$73.50</td></tr>
<tr><td class="sku">D-007</td><td class="desc">Delivery and installation</td><td class="num">1</td><td class="num">$120.00</td><td class="num">$120.00</td></tr>
<tr><td colspan="4" style="text-align:right"><b>Total due</b></td><td class="num"><b>$794.50</b></td></tr>
</tbody></table></body></html>"""


# ---- document pipeline cost ---------------------------------------------------------------------------
@dataclass
class PipelineCost:
    name: str
    tokens_per_page: int
    usd_per_1000_pages: float
    note: str


def pipeline_cost(page_px: tuple[int, int] = (1700, 2200), text_tokens_per_page: int = 600, output_tokens: int = 300,
                  usd_in_per_m: float = 3.0, usd_out_per_m: float = 15.0, ocr_usd_per_1000_pages: float = 1.5) -> list[PipelineCost]:
    """Illustrative per-page costs of three ways to read documents with an LLM. Prices are parameters: use yours."""
    def llm(tokens_in: int) -> float:
        return (tokens_in * usd_in_per_m + output_tokens * usd_out_per_m) / 1e6 * 1000

    w, h = page_px
    img = image_tokens_pixels(w, h)
    return [
        PipelineCost("text layer + LLM", text_tokens_per_page, llm(text_tokens_per_page),
                     "digital PDFs only: no text layer in scans"),
        PipelineCost("OCR + LLM", text_tokens_per_page, llm(text_tokens_per_page) + ocr_usd_per_1000_pages,
                     "works on scans; layout and tables can be lost"),
        PipelineCost("page image to a vision model", img, llm(img), "sees layout, stamps, handwriting, charts"),
    ]


# ---- extraction evaluation ----------------------------------------------------------------------------
def _norm_amount(v: str) -> str | None:
    s = re.sub(r"[^\d.,-]", "", v)
    if re.search(r",\d{2}$", s) and "." not in s[-3:]:  # 1.234,50 (European) -> 1234.50
        s = s.replace(".", "").replace(",", ".")
    s = s.replace(",", "")
    try:
        return f"{float(s):.2f}"
    except ValueError:
        return None


def _norm_date(v: str, day_first: bool) -> str | None:
    formats = ["%Y-%m-%d", "%d %B %Y", "%B %d, %Y", "%d %b %Y", "%b %d, %Y"]
    formats += ["%d/%m/%Y", "%m/%d/%Y"] if day_first else ["%m/%d/%Y", "%d/%m/%Y"]
    for f in formats:
        try:
            return datetime.strptime(v.strip(), f).date().isoformat()
        except ValueError:
            continue
    return None


def normalize_field(name: str, value: Any, day_first: bool = True) -> Any:
    if value is None:
        return None
    v = str(value)
    if name.endswith(("total", "amount", "price")):
        return _norm_amount(v)
    if name.endswith("date"):
        return _norm_date(v, day_first)
    return re.sub(r"\s+", " ", v).strip().lower()


def field_accuracy(preds: list[dict], golds: list[dict], normalize: bool = True, day_first: bool = True) -> dict[str, float]:
    """Per-field accuracy over documents. A missing field counts as wrong unless the gold value is also missing."""
    fields = sorted({k for g in golds for k in g})
    out = {}
    for f in fields:
        ok = 0
        for p, g in zip(preds, golds, strict=True):
            a, b = p.get(f), g.get(f)
            if normalize:
                a, b = normalize_field(f, a, day_first), normalize_field(f, b, day_first)
            ok += a == b
        out[f] = ok / len(golds)
    return out


# ---- voice --------------------------------------------------------------------------------------------
@dataclass
class VoiceConfig:
    endpoint_silence_ms: float = 600  # silence that counts as "the user finished"
    stt_final_ms: float = 150  # streaming STT: time to finalise the transcript after speech ends
    llm_ttft_ms: float = 450  # time to first token
    tokens_per_s: float = 60
    first_chunk_tokens: int = 12  # words the TTS needs before it can start (about one short sentence)
    stream_tts: bool = True  # speak each sentence as it arrives, instead of waiting for the full reply
    reply_tokens: int = 80
    tts_first_audio_ms: float = 200
    network_ms: float = 80  # both directions, total


def voice_latency(cfg: VoiceConfig, n: int = 5000, seed: int = 0) -> dict[str, float]:
    """Monte Carlo time from the user's last word to the first audio of the reply (ms), with jitter on each stage."""
    rng = random.Random(seed)

    def jitter(ms: float) -> float:
        return ms * rng.lognormvariate(0, 0.3)

    samples = []
    for _ in range(n):
        tokens = cfg.first_chunk_tokens if cfg.stream_tts else cfg.reply_tokens
        t = (cfg.endpoint_silence_ms + jitter(cfg.stt_final_ms) + jitter(cfg.llm_ttft_ms)
             + tokens / cfg.tokens_per_s * 1000 + jitter(cfg.tts_first_audio_ms) + jitter(cfg.network_ms))
        samples.append(t)
    samples.sort()
    return {"p50": samples[n // 2], "p95": samples[int(n * 0.95)]}


def endpointing_tradeoff(thresholds: list[float], n_turns: int = 5000, seed: int = 0) -> list[tuple[float, float]]:
    """For each silence threshold: the fraction of user turns cut off early, because a mid-turn pause (thinking,
    breathing) lasted longer than the threshold. Pauses: 0-4 per turn, lognormal around 350 ms."""
    rng = random.Random(seed)
    turns = [[rng.lognormvariate(math.log(350), 0.6) for _ in range(rng.randint(0, 4))] for _ in range(n_turns)]
    return [(t, sum(any(p > t for p in pauses) for pauses in turns) / n_turns) for t in thresholds]


def semantic_endpointing(accuracy: float = 0.9, short_ms: float = 250, long_ms: float = 1200, n_turns: int = 5000,
                         seed: int = 0) -> tuple[float, float]:
    """A turn detector that also reads the transcript: 'and then I...' sounds unfinished, 'thanks, bye.' doesn't.

    At each pause it predicts whether the user has finished (right with probability `accuracy`) and waits
    `short_ms` if it thinks so, `long_ms` if not. Returns (fraction of turns cut off, mean wait at the real end).
    """
    rng = random.Random(seed)
    cut, waits = 0, []
    for _ in range(n_turns):
        pauses = [rng.lognormvariate(math.log(350), 0.6) for _ in range(rng.randint(0, 4))]
        if any(p > (long_ms if rng.random() < accuracy else short_ms) for p in pauses):
            cut += 1
        waits.append(short_ms if rng.random() < accuracy else long_ms)
    return cut / n_turns, sum(waits) / n_turns


# ---- demo -----------------------------------------------------------------------------------------------
def _demo() -> None:  # pragma: no cover
    print("== image tokens by counting scheme (check your provider's docs: formulas vary by model)")
    print(f"  {'image':<30}{'tiles, high':>12}{'tiles, low':>11}{'pixels/750':>12}")
    for name, (w, h) in [("icon 256 x 256", (256, 256)), ("square 1024 x 1024", (1024, 1024)),
                         ("screenshot 1920 x 1080", (1920, 1080)), ("phone photo 4032 x 3024", (4032, 3024)),
                         ("A4 scan, 200 dpi 1654 x 2339", (1654, 2339)), ("long page 1000 x 6000", (1000, 6000))]:
        print(f"  {name:<30}{image_tokens_tiles(w, h):>12}{image_tokens_tiles(w, h, 'low'):>11}{image_tokens_pixels(w, h):>12}")
    for edge in (1568, 1024, 768, 512):
        w, h = resized(1920, 1080, edge)
        print(f"  screenshot resized to long edge {edge:>4}: {w} x {h} -> {image_tokens_pixels(w, h)} tokens (pixel scheme)")
    s = min(1.0, 1568 / 6000, math.sqrt(1.2e6 / 6e6))
    print(f"  the 1000 x 6000 page is shrunk to {1000 * s:.0f} x {6000 * s:.0f} px before the model sees it: "
          f"split tall pages into tiles yourself")

    png = make_png(1200, 800)
    print(f"== a {len(png):,}-byte PNG: header says {image_size(png)}; message part starts "
          f"{image_part(png)['image_url']['url'][:30]}...")

    print("== an HTML invoice table, as text formats")
    table = extract_tables(SAMPLE_INVOICE)[0]
    md, csv_text = to_markdown(table), to_csv(table)
    for name, text in [("raw HTML", SAMPLE_INVOICE), ("markdown table", md), ("CSV", csv_text)]:
        print(f"  {name:<15} ~{text_tokens(text):>4} tokens")
    print("  " + md.replace("\n", "\n  "))

    print("== cost per 1,000 pages (illustrative prices: $3 / M input, $15 / M output, OCR $1.50 / 1,000 pages)")
    for c in pipeline_cost():
        print(f"  {c.name:<30} ~{c.tokens_per_page:>5} input tokens/page   ${c.usd_per_1000_pages:6.2f}   {c.note}")

    print("== scoring extraction from 4 invoices, field by field")
    gold = [{"invoice_number": "INV-20931", "date": "2025-04-03", "total": "794.50", "customer": "Northfield Supplies Ltd"},
            {"invoice_number": "INV-20932", "date": "2025-04-07", "total": "1250.00", "customer": "Ashby & Co"},
            {"invoice_number": "INV-20933", "date": "2025-05-12", "total": "1234.50", "customer": "Ridgeview GmbH"},
            {"invoice_number": "INV-20934", "date": "2025-06-01", "total": "99.00", "customer": "Sato Trading"}]
    pred: list[dict[str, Any]] = [{"invoice_number": "INV-20931", "date": "03/04/2025", "total": "$794.50", "customer": "Northfield Supplies Ltd."},
            {"invoice_number": "INV-20932", "date": "7 April 2025", "total": "1,250.00", "customer": "ashby & co"},
            {"invoice_number": "INV-20933", "date": "12/05/2025", "total": "1.234,50 €", "customer": "Ridgeview GmbH"},
            {"invoice_number": "INV-2O934", "date": "2025-06-01", "total": None, "customer": "Sato Trading"}]
    raw = field_accuracy(pred, gold, normalize=False)
    norm = field_accuracy(pred, gold)
    us = field_accuracy(pred, gold, day_first=False)
    for f in raw:
        print(f"  {f:<16} exact {raw[f]:.2f}   normalised {norm[f]:.2f}   (if dates were read month-first: {us[f]:.2f})")

    print("== voice: time from the user's last word to the first audio of the reply")
    for name, cfg in [("baseline: 600 ms endpointing, streaming TTS", VoiceConfig()),
                      ("wait for the full reply before TTS", VoiceConfig(stream_tts=False)),
                      ("300 ms endpointing", VoiceConfig(endpoint_silence_ms=300)),
                      ("300 ms endpointing + faster model (200 ms TTFT)", VoiceConfig(endpoint_silence_ms=300, llm_ttft_ms=200))]:
        r = voice_latency(cfg)
        print(f"  {name:<50} p50 {r['p50']:5.0f} ms   p95 {r['p95']:5.0f} ms")
    print("== turn detection: a shorter silence threshold answers sooner and interrupts more")
    for t, cut in endpointing_tradeoff([200, 400, 600, 800, 1000, 1500]):
        print(f"  {t:>5.0f} ms silence -> {cut:6.1%} of turns cut off mid-sentence")
    for acc in (0.8, 0.9, 0.95):
        cut, wait = semantic_endpointing(acc)
        print(f"  transcript-aware detector, {acc:.0%} accurate: {cut:6.1%} cut off, average wait {wait:.0f} ms")


if __name__ == "__main__":  # pragma: no cover
    _demo()
