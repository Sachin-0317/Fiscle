"""LayoutLMv3 inference: words + page image -> BIO labels -> structured document.

group_entities() is pure Python and returns the same dict shape as the regex extractor, so every
downstream stage (matching, rules, evaluation) treats systems A-D identically.
"""
from __future__ import annotations

import re
from pathlib import Path
from statistics import median

import numpy as np

from fiscle.extraction.layout_dataset import normalise_box
from fiscle.extraction.normalize import norm_unit, parse_date, parse_gst, parse_int, parse_money

_LINE_FIELDS = ("item_name", "quantity", "unit", "rate", "line_total", "gst_rate")
_MONEY_FIELDS = ("subtotal", "cgst", "sgst", "igst", "grand_total")
_GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z]1Z[A-Z0-9]\b")
_LINE_PARSERS = {"quantity": parse_int, "unit": norm_unit, "rate": parse_money,
                 "line_total": parse_money, "gst_rate": parse_gst, "item_name": str.strip}


def _doc_type(text: str) -> str | None:
    t = text.upper()
    return "PO" if "PURCHASE" in t else "GRN" if "GOODS" in t or "RECEIPT" in t else "INVOICE" if "INVOICE" in t else None


def _entities(words: list[dict], labels: list[str]) -> list[dict]:
    """Merge BIO-tagged words into entities with text and the mean centre of their boxes."""
    ents: list[dict] = []
    for w, lab in zip(words, labels):
        if lab == "O":
            continue
        tag, field = lab.split("-", 1)
        field = field.lower()
        x0, y0, x1, y1 = w["box"]
        if tag == "I" and ents and ents[-1]["field"] == field and ents[-1]["open"]:
            e = ents[-1]
            e["words"].append(w["text"]); e["ys"].append((y0 + y1) / 2); e["xs"].append((x0 + x1) / 2)
        else:
            ents.append({"field": field, "words": [w["text"]], "ys": [(y0 + y1) / 2], "xs": [(x0 + x1) / 2], "open": True})
        for e in ents[:-1]:
            e["open"] = False
    return [{"field": e["field"], "text": " ".join(e["words"]), "y": float(np.mean(e["ys"])),
             "x": float(np.mean(e["xs"]))} for e in ents]


def group_entities(words: list[dict], labels: list[str]) -> dict:
    """Words ({"text", "box"}) + one BIO label per word -> parsed document (regex-extractor format)."""
    ents = _entities(words, labels)
    first = lambda f: next((e["text"] for e in sorted(ents, key=lambda e: (e["y"], e["x"])) if e["field"] == f), None)
    out = {"doc_type": _doc_type(first("document_type") or ""), "supplier_name": first("supplier_name"),
           "document_no": first("document_no"), "po_reference": first("po_reference"),
           "date": parse_date(first("date") or ""), "lines": [],
           "gstins": _GSTIN.findall(" ".join(w["text"] for w in words))}
    for f in _MONEY_FIELDS:
        out[f] = parse_money(first(f) or "")
    height = median(w["box"][3] - w["box"][1] for w in words) if words else 10
    rows: list[list[dict]] = []
    for e in sorted((e for e in ents if e["field"] in _LINE_FIELDS), key=lambda e: e["y"]):
        if rows and e["y"] - float(np.mean([r["y"] for r in rows[-1]])) < 0.6 * height:
            rows[-1].append(e)
        else:
            rows.append([e])
    for row in rows:
        cells = {}
        for e in sorted(row, key=lambda e: e["x"]):
            cells.setdefault(e["field"], e["text"])
        line = {f: (_LINE_PARSERS[f](cells[f]) if f in cells else None) for f in _LINE_FIELDS}
        if line["item_name"] or line["quantity"] is not None:
            out["lines"].append(line)
    return out


class LayoutExtractor:
    """Loads a fine-tuned checkpoint folder (model + processor) and extracts fields from a page."""

    def __init__(self, model_dir: Path) -> None:
        from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor
        if not (Path(model_dir) / "config.json").exists():
            raise FileNotFoundError(
                f"No trained checkpoint at {model_dir}. Train one with notebooks\\train_layoutlmv3_colab.ipynb "
                "(or fiscle.extraction.train on a GPU) and copy the 'final' folder here.")
        self.processor = LayoutLMv3Processor.from_pretrained(model_dir, apply_ocr=False)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(model_dir).eval()
        self.id2label = self.model.config.id2label

    def predict_labels(self, image, words: list[dict]) -> list[str]:
        """One BIO label per word (first sub-token's prediction). `image` is a PIL RGB image."""
        import torch
        if not words:
            return []
        w, h = image.size
        enc = self.processor(image, [x["text"] for x in words],
                             boxes=[normalise_box(x["box"], w, h) for x in words],
                             truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            pred = self.model(**enc).logits.argmax(-1)[0].tolist()
        word_ids = enc.word_ids(0)
        labels = ["O"] * len(words)          # words cut off by truncation stay 'O'
        seen = set()
        for tok, wid in enumerate(word_ids):
            if wid is not None and wid not in seen:
                seen.add(wid)
                labels[wid] = self.id2label[pred[tok]]
        return labels

    def extract(self, image, words: list[dict]) -> dict:
        return group_entities(words, self.predict_labels(image, words))
