"""Builds the default service used by the API and the Streamlit app.

System D (LayoutLMv3 + embeddings + rule engine) when a trained checkpoint exists, otherwise C+R
(regex + embeddings + rule engine). Override with the FISCLE_SYSTEM environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path

from fiscle.config import ROOT, load_settings
from fiscle.datagen.sku import load_sku_master
from fiscle.db.repository import Database
from fiscle.ocr.engine import ocr_image
from fiscle.pipeline.service import ReconciliationService
from fiscle.pipeline.systems import DEFAULT_CHECKPOINT, SystemUnavailable, build_system


def default_system_name() -> str:
    return os.environ.get("FISCLE_SYSTEM") or ("D" if (DEFAULT_CHECKPOINT / "config.json").exists() else "C+R")


def build_default_service(db_path: Path | str | None = None, system_name: str | None = None) -> ReconciliationService:
    cfg = load_settings()
    data_dir = ROOT / cfg["paths"]["synthetic_dir"]
    engine = cfg["ocr"]["engine"]

    def ocr(img: Path) -> list[dict]:
        """Sample pages inside data\\synthetic reuse the OCR cache; uploaded pages are keyed by their full path."""
        try:
            img.relative_to(data_dir)
            return ocr_image(img, engine, root=data_dir)
        except ValueError:
            return ocr_image(img, engine)

    name = system_name or default_system_name()
    try:
        system = build_system(name, load_sku_master(ROOT / cfg["paths"]["sku_master"]), engine, data_dir, ocr=ocr)
    except SystemUnavailable:
        if system_name:
            raise
        system = build_system("C+R", load_sku_master(ROOT / cfg["paths"]["sku_master"]), engine, data_dir, ocr=ocr)
    return ReconciliationService(Database(db_path or ROOT / cfg["paths"]["db"]), system, ROOT / "data" / "uploads")
