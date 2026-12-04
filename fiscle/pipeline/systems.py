"""The four systems (and rule-engine ablations) behind one interface.

    system = build_system("C+R", master, "doctr", data_dir)
    result = system.run_set("set_0001", "skewed")   # {"docs": [...], "findings": [...], "notes": [...]}

Every system is OCR -> extractor -> product matcher -> reconciler:

    A    OCR + regex + exact match + naive reconciler
    B    OCR + regex + RapidFuzz   + naive reconciler
    C    OCR + regex + MiniLM embeddings + naive reconciler
    D    OCR + LayoutLMv3 + MiniLM embeddings + full rule engine   (hybrid: DL reads and matches, rules decide)
    X+R  system X (A, B or C) with the full rule engine instead of the naive reconciler, to show how much
         of D's gain comes from the rules and how much from the extractor.

Findings of severity "info" (partial shipment, no GRN...) are notes, not discrepancies, so they are kept
out of `findings` (which is what gets scored) and returned in `notes`. Raw predictions of every run are
written to <raw_dir>/<system>_<ocr>/<variant>/<set_id>.json so any number can be re-derived.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image

from fiscle.config import ROOT, load_settings
from fiscle.extraction.regex_extractor import extract as regex_extract
from fiscle.ocr.engine import deskew, ocr_image
from fiscle.pipeline.baselines import build_matcher
from fiscle.rules.baseline import reconcile as naive_reconcile
from fiscle.rules.engine import reconcile as full_reconcile

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "layoutlmv3" / "final"
SYSTEM_NAMES = ("A", "B", "C", "D", "A+R", "B+R", "C+R")


class SystemUnavailable(RuntimeError):
    """A system cannot run in this environment (for example D without a trained checkpoint)."""


def _match_all(matcher, names: list[str]) -> list[tuple[str | None, float]]:
    many = getattr(matcher, "match_many", None)
    return many(names) if many else [matcher.match(n) for n in names]


def _type_from_number(document_no: str | None) -> str | None:
    """Deterministic fallback: PO-..., GRN/... and INV-... numbers identify the document type."""
    head = (document_no or "").strip().upper()
    return "PO" if head.startswith("PO") else "GRN" if head.startswith("GRN") else "INVOICE" if head.startswith("INV") else None


class Pipeline:
    def __init__(self, name: str, extract: Callable[[Path, list[dict]], dict], matcher, reconcile: Callable,
                 ocr: Callable[[Path], list[dict]], data_dir: Path, ocr_name: str, raw_dir: Path) -> None:
        self.name, self._extract, self._matcher, self._reconcile = name, extract, matcher, reconcile
        self._ocr, self.data_dir, self.ocr_name, self.raw_dir = ocr, data_dir, ocr_name, raw_dir

    def read_document(self, img: Path) -> dict:
        """OCR + extract one page image and match its lines to SKUs."""
        parsed = self._extract(img, self._ocr(img))
        if parsed.get("doc_type") is None:                      # title unreadable: the number's prefix still says what it is
            parsed["doc_type"] = _type_from_number(parsed.get("document_no"))
        matches = _match_all(self._matcher, [l.get("item_name") or "" for l in parsed["lines"]])
        for line, (sku, score) in zip(parsed["lines"], matches):
            line["sku_id"], line["match_score"] = sku, round(score, 4)
        parsed["file"] = img.name
        return parsed

    def check(self, docs: list[dict]) -> tuple[list[dict], list[dict]]:
        """Reconcile read documents of one PO: (discrepancies, informational notes)."""
        findings = self._reconcile([d for d in docs if d["doc_type"]])
        return ([f for f in findings if f.get("severity") != "info"],
                [f for f in findings if f.get("severity") == "info"])

    def run_set(self, set_id: str, variant: str) -> dict:
        """Process every document image of one set and reconcile them as one PO / GRN / invoice group."""
        docs = [self.read_document(img) for img in sorted((self.data_dir / set_id).glob(f"*.{variant}.jpg"))]
        findings, notes = self.check(docs)
        out = {"system": self.name, "set_id": set_id, "variant": variant, "docs": docs,
               "findings": findings, "notes": notes}
        raw = self.raw_dir / f"{self.name}_{self.ocr_name}" / variant / f"{set_id}.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out


def _layout_extractor(checkpoint: Path) -> Callable[[Path, list[dict]], dict]:
    if not (checkpoint / "config.json").exists():
        raise SystemUnavailable(
            f"System D needs a trained LayoutLMv3 checkpoint, but none was found at {checkpoint}. Train one with "
            "notebooks\\train_layoutlmv3_colab.ipynb on a Colab GPU (python scripts\\make_colab_bundle.py builds "
            "the upload), then unzip its 'final' folder to that path or pass --checkpoint.")
    from fiscle.extraction.infer import LayoutExtractor
    model = LayoutExtractor(checkpoint)

    def extract(img: Path, words: list[dict]) -> dict:
        page = Image.fromarray(deskew(np.array(Image.open(img).convert("RGB")))[0])   # same coordinates as the OCR words
        return model.extract(page, words)
    return extract


def build_system(name: str, master: pd.DataFrame, engine: str, data_dir: Path, checkpoint: Path | None = None,
                 raw_dir: Path | None = None, ocr: Callable[[Path], list[dict]] | None = None) -> Pipeline:
    """Build system `name` (see module docstring). `ocr` overrides the cached OCR (used by tests)."""
    if name not in SYSTEM_NAMES:
        raise ValueError(f"unknown system {name!r}; choose from {', '.join(SYSTEM_NAMES)}")
    cfg = load_settings()
    base, full_rules = name[0], name == "D" or name.endswith("+R")
    extract = _layout_extractor(checkpoint or DEFAULT_CHECKPOINT) if base == "D" else (lambda img, words: regex_extract(words))
    matcher = build_matcher("C" if base == "D" else base, master)
    if full_rules:
        reconcile = lambda docs: [f.to_dict() for f in full_reconcile(docs, master, cfg)]
    else:
        gst = dict(zip(master["sku_id"], master["gst_rate"].astype(int)))
        reconcile = lambda docs: naive_reconcile(docs, gst, cfg["tolerances"])
    ocr = ocr or (lambda img: ocr_image(img, engine, root=data_dir))
    return Pipeline(name, extract, matcher, reconcile, ocr, data_dir, engine, raw_dir or ROOT / "results" / "raw")
