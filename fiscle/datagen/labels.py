"""Exact word boxes from the clean PDF (pdfplumber) and BIO tags per word.

Labels are derived BEFORE any noise or skew; `noise.py` then moves the boxes along
with the pixels so labels stay aligned.
"""
from __future__ import annotations

import io

import pdfplumber
from PIL import Image

DPI = 120


def read_pdf(pdf: bytes) -> tuple[list[dict], Image.Image]:
    """Return words (boxes in PDF points) and the page rendered at DPI."""
    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        if len(doc.pages) != 1:
            raise ValueError(f"expected a single-page document, got {len(doc.pages)} pages")
        page = doc.pages[0]
        words = [{"text": w["text"], "x0": w["x0"], "y0": w["top"], "x1": w["x1"], "y1": w["bottom"]}
                 for w in page.extract_words()]
        image = page.to_image(resolution=DPI).original.convert("RGB")
    return words, image


def assign_bio(words: list[dict], spans: list[dict]) -> list[dict]:
    """Tag each word B-/I-FIELD (or O) from the labelled spans.

    Raises ValueError if a span's words do not read back exactly as the span text,
    so a misaligned label can never be silently written to disk.
    """
    for w in words:
        w["label"], w["line"] = "O", None
    for s in spans:
        inside = [w for w in words
                  if s["x0"] - 1 <= (w["x0"] + w["x1"]) / 2 <= s["x1"] + 1
                  and s["y0"] - 1 <= (w["y0"] + w["y1"]) / 2 <= s["y1"] + 1]
        inside.sort(key=lambda w: (round(w["y0"]), w["x0"]))
        if " ".join(w["text"] for w in inside) != " ".join(s["text"].split()):
            raise ValueError(f"span {s['field']!r} text {s['text']!r} != words {[w['text'] for w in inside]}")
        for k, w in enumerate(inside):
            if w["label"] != "O":
                raise ValueError(f"word {w['text']!r} claimed by two spans")
            w["label"] = f"{'B' if k == 0 else 'I'}-{s['field'].upper()}"
            w["line"] = s["line"]
    return words


def to_pixels(words: list[dict]) -> list[dict]:
    """Convert point boxes to pixel boxes [x0, y0, x1, y1] at DPI."""
    k = DPI / 72
    return [{"text": w["text"], "box": [w["x0"] * k, w["y0"] * k, w["x1"] * k, w["y1"] * k],
             "label": w["label"], "line": w["line"]} for w in words]
