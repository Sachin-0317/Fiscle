"""End-to-end baseline systems: OCR -> regex extraction -> product matching -> naive reconciliation.

System A matches products by exact string, system B by RapidFuzz. Raw predictions are written
to results/raw/<system>_<engine>/<variant>/<set_id>.json so every number can be re-derived.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from fiscle.config import ROOT, load_settings
from fiscle.extraction.regex_extractor import extract
from fiscle.matching.baseline import ExactMatcher, FuzzyMatcher
from fiscle.ocr.engine import ocr_image
from fiscle.rules.baseline import reconcile


class BaselineSystem:
    def __init__(self, name: str, matcher, master: pd.DataFrame, engine: str, data_dir: Path) -> None:
        self.name, self.matcher, self.engine, self.data_dir = name, matcher, engine, data_dir
        self._gst = dict(zip(master["sku_id"], master["gst_rate"].astype(int)))
        self._tol = load_settings()["tolerances"]

    def run_set(self, set_id: str, variant: str) -> dict:
        """Process every document image of one set and return {"docs": [...], "findings": [...]}."""
        docs = []
        for img in sorted((self.data_dir / set_id).glob(f"*.{variant}.jpg")):
            parsed = extract(ocr_image(img, self.engine, root=self.data_dir))
            for line in parsed["lines"]:
                line["sku_id"], line["match_score"] = self.matcher.match(line["item_name"])
            parsed["file"] = img.name
            docs.append(parsed)
        findings = reconcile([d for d in docs if d["doc_type"]], self._gst, self._tol)
        out = {"system": self.name, "set_id": set_id, "variant": variant, "docs": docs, "findings": findings}
        raw = ROOT / "results" / "raw" / f"{self.name}_{self.engine}" / variant / f"{set_id}.json"
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        return out


def build_matcher(name: str, master: pd.DataFrame):
    if name == "A":
        return ExactMatcher(master)
    if name == "B":
        return FuzzyMatcher(master, load_settings()["matching"]["fuzzy_threshold"])
    if name == "C":                      # Stage 4: MiniLM embeddings + deterministic pack-size check
        from fiscle.matching.matchers import EmbeddingMatcher
        cfg = load_settings()
        return EmbeddingMatcher(master, cfg["models"]["embedding"], cfg["matching"]["embedding_threshold"])
    raise NotImplementedError(f"System {name} is built in a later stage (D: Stages 3 and 6).")


def build_system(name: str, master: pd.DataFrame, engine: str, data_dir: Path) -> BaselineSystem:
    return BaselineSystem(name, build_matcher(name, master), master, engine, data_dir)
