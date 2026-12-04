"""Reconciliation service: uploaded pages -> OCR/extraction/matching -> rule engine -> database.

Shared by the FastAPI app and the Streamlit app so both behave identically.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from fiscle.db.repository import Database
from fiscle.ocr.loader import page_image
from fiscle.pipeline.systems import Pipeline


def _safe_stem(filename: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem)[:60] or "document"


class ReconciliationService:
    def __init__(self, db: Database, system: Pipeline, upload_dir: Path) -> None:
        self.db, self.system, self.upload_dir = db, system, Path(upload_dir)

    # ------------------------------------------------------------ intake
    def save_upload(self, filename: str, data: bytes) -> int:
        """Store an uploaded PDF/JPG/PNG, render its first page to a JPEG, and register it. Returns the document id."""
        folder = self.upload_dir / uuid.uuid4().hex[:12]
        folder.mkdir(parents=True, exist_ok=True)
        original = folder / ("original" + Path(filename).suffix.lower())
        original.write_bytes(data)
        try:
            page = page_image(original, folder, _safe_stem(filename))
        except Exception as e:
            raise ValueError(f"could not read {filename!r}: {e}") from e
        return self.db.add_document(Path(filename).name, str(page))

    def register_image(self, filename: str, image_path: Path) -> int:
        """Register an existing page image (used to load sample documents) without copying it."""
        return self.db.add_document(filename, str(image_path))

    # ------------------------------------------------------------ reconcile
    def reconcile(self, document_ids: list[int], source: str = "upload", created_at: str | None = None) -> int:
        """Read the given documents as one PO / GRN / invoice group, check them, store everything. Returns run id."""
        if not document_ids:
            raise ValueError("no documents to reconcile")
        docs = [self.db.get_document(i) for i in document_ids]
        missing = [i for i, d in zip(document_ids, docs) if d is None]
        if missing:
            raise ValueError(f"unknown document ids: {missing}")
        run_id = self.db.create_run(self.system.name, self.system.ocr_name, source, created_at)
        try:
            parsed = [self.system.read_document(Path(d["stored_path"])) for d in docs]
            findings, notes = self.system.check(parsed)
            supplier_id = self._supplier(parsed)
            invoice_ids: dict[str, int] = {}
            for did, p in zip(document_ids, parsed):
                self.db.save_extraction(did, run_id, p, supplier_id)
                if p["doc_type"] == "INVOICE" and p.get("document_no"):
                    invoice_ids[p["document_no"]] = did
            self.db.add_findings(run_id, findings + notes, invoice_ids)
            problems = []
            if not any(p["doc_type"] == "INVOICE" for p in parsed):
                problems.append("no invoice could be identified")
            if any(p["doc_type"] is None for p in parsed):
                problems.append("a document type could not be read")
            po = next((p["document_no"] for p in parsed if p["doc_type"] == "PO"), None) or \
                next((p["po_reference"] for p in parsed if p.get("po_reference")), None)
            self.db.finish_run(run_id, supplier_id, po, "needs_review" if problems else "ok", "; ".join(problems) or None)
        except Exception as e:
            self.db.finish_run(run_id, None, None, "failed", str(e))
            raise
        return run_id

    def _supplier(self, parsed: list[dict]) -> int | None:
        """The supplier is read from the invoice (its first GSTIN and its name); any other document is the fallback."""
        for p in sorted(parsed, key=lambda p: p["doc_type"] != "INVOICE"):
            gstins = p.get("gstins") or []
            if gstins or p.get("supplier_name"):
                return self.db.upsert_supplier(gstins[0] if gstins else None, p.get("supplier_name"))
        return None
