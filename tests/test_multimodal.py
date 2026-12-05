"""Lesson 51: multimodal inputs."""

from __future__ import annotations

import base64
import struct

import pytest

from hermes_lite.multimodal import (
    SAMPLE_INVOICE,
    VoiceConfig,
    endpointing_tradeoff,
    extract_tables,
    field_accuracy,
    image_part,
    image_size,
    image_tokens_pixels,
    image_tokens_tiles,
    make_png,
    normalize_field,
    pipeline_cost,
    semantic_endpointing,
    text_tokens,
    to_csv,
    to_markdown,
    user_message,
    voice_latency,
)


def test_tile_formula_matches_documented_examples():
    assert image_tokens_tiles(1024, 1024) == 765  # -> 768 x 768 -> 4 tiles
    assert image_tokens_tiles(2048, 4096) == 1105  # -> 1024 x 2048 -> 768 x 1536 -> 6 tiles
    assert image_tokens_tiles(4000, 3000, "low") == 85
    assert image_tokens_tiles(200, 200) == 255  # small images are never scaled up: 1 tile


def test_pixel_formula_and_resize_caps():
    assert image_tokens_pixels(1092, 1092) == 1590
    assert image_tokens_pixels(200, 200) == 53
    assert image_tokens_pixels(8000, 6000) == 1600  # capped near 1.2 megapixels
    assert image_tokens_pixels(512, 288) < image_tokens_pixels(1024, 576) < image_tokens_pixels(1920, 1080)


def test_image_size_reads_png_and_jpeg_headers():
    assert image_size(make_png(37, 21)) == (37, 21)
    # Minimal JPEG: SOI, an APP0 segment, then a baseline start-of-frame holding height 480, width 640.
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, 480, 640, 1) + b"\x01\x11\x00"
    assert image_size(b"\xff\xd8" + app0 + sof + b"\xff\xd9") == (640, 480)
    with pytest.raises(ValueError):
        image_size(b"GIF89a....")


def test_image_part_and_message_shape(tmp_path):
    png = make_png(4, 4)
    path = tmp_path / "x.png"
    path.write_bytes(png)
    part = image_part(path, detail="low")
    assert part["image_url"]["detail"] == "low"
    url = part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,") and base64.b64decode(url.split(",")[1]) == png
    msg = user_message("What colour is this?", [png])
    assert [p["type"] for p in msg["content"]] == ["image_url", "text"]
    with pytest.raises(ValueError):
        image_part(png, max_bytes=10)
    with pytest.raises(ValueError):
        image_part(b"not an image")


def test_extract_tables_handles_colspan_and_formats_save_tokens():
    table = extract_tables(SAMPLE_INVOICE)[0]
    assert table[0] == ["SKU", "Description", "Qty", "Unit price", "Total"]
    assert table[-1] == ["Total due", "", "", "", "$794.50"] and all(len(r) == 5 for r in table)
    md, csv_text = to_markdown(table), to_csv(table)
    assert md.splitlines()[1] == "|---|---|---|---|---|"
    assert "B-220,\"Storage bins, pack of 12\",10" in csv_text
    assert text_tokens(csv_text) < text_tokens(md) < text_tokens(SAMPLE_INVOICE) / 2


def test_pipeline_costs_order():
    text, ocr, vision = pipeline_cost()
    assert text.usd_per_1000_pages < ocr.usd_per_1000_pages < vision.usd_per_1000_pages
    assert vision.tokens_per_page == image_tokens_pixels(1700, 2200)


def test_field_normalisation():
    assert normalize_field("total", "1.234,50 €") == "1234.50"
    assert normalize_field("total", "$1,250") == "1250.00"
    assert normalize_field("date", "03/04/2025") == "2025-04-03"
    assert normalize_field("date", "03/04/2025", day_first=False) == "2025-03-04"
    assert normalize_field("date", "7 April 2025") == "2025-04-07"
    assert normalize_field("customer", "  Ashby   &  Co ") == "ashby & co"


def test_field_accuracy_exact_vs_normalised():
    gold = [{"date": "2025-04-03", "total": "794.50"}, {"date": "2025-04-07", "total": "10.00"}]
    pred = [{"date": "03/04/2025", "total": "$794.50"}, {"date": "2025-04-07"}]
    assert field_accuracy(pred, gold, normalize=False) == {"date": 0.5, "total": 0.0}
    assert field_accuracy(pred, gold) == {"date": 1.0, "total": 0.5}


def test_voice_latency_streaming_and_endpointing():
    base = voice_latency(VoiceConfig(), n=2000)
    no_stream = voice_latency(VoiceConfig(stream_tts=False), n=2000)
    fast_end = voice_latency(VoiceConfig(endpoint_silence_ms=300), n=2000)
    assert no_stream["p50"] - base["p50"] > 1000  # 68 more tokens at 60 tokens/s
    assert abs((base["p50"] - fast_end["p50"]) - 300) < 30
    assert base["p95"] > base["p50"]


def test_endpointing_tradeoff_is_monotonic_and_semantic_detection_helps():
    cuts = [c for _, c in endpointing_tradeoff([200, 600, 1000, 1500], n_turns=3000)]
    assert cuts == sorted(cuts, reverse=True) and cuts[0] > 0.5 and cuts[-1] < 0.05
    cut, wait = semantic_endpointing(0.9, n_turns=3000)
    fixed_800 = endpointing_tradeoff([800], n_turns=3000)[0][1]
    assert cut <= fixed_800 + 0.02 and wait < 400  # same interruptions, far shorter wait
