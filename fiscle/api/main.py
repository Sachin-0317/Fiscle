"""FastAPI app: upload documents, run a reconciliation, fetch the report, read supplier analytics.

Run:  uvicorn fiscle.api.main:app --reload      (interactive docs at http://127.0.0.1:8000/docs)
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from fiscle.analytics import queries
from fiscle.config import ROOT, load_settings
from fiscle.datagen.sku import load_sku_master
from fiscle.ocr.loader import IMAGE_SUFFIXES
from fiscle.pipeline.service import ReconciliationService

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_SUFFIXES = IMAGE_SUFFIXES | {".pdf"}


class ReconcileRequest(BaseModel):
    document_ids: list[int] = Field(min_length=1, description="ids from POST /documents: one PO, its GRN(s) and invoice(s)")


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))          # NaN -> null


def create_app(service: ReconciliationService | None = None) -> FastAPI:
    """`service` is injected by tests; otherwise the real pipeline is built on first use."""
    # FastAPI's built-in OpenTelemetry crashes against the installed opentelemetry-api (signature mismatch) and
    # Fiscle does not use it, so it is switched off.
    app = FastAPI(title="Fiscle", version="1.0", telemetry={"tracing": False, "metrics": False, "logs": False},
                  description="3-way reconciliation of purchase orders, goods receipt notes and invoices.")
    state: dict = {"service": service}

    def svc() -> ReconciliationService:
        if state["service"] is None:
            from fiscle.pipeline.runtime import build_default_service
            state["service"] = build_default_service()
        return state["service"]

    master = lambda: load_sku_master(ROOT / load_settings()["paths"]["sku_master"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "system": svc().system.name, "ocr": svc().system.ocr_name}

    @app.post("/documents")
    def upload_documents(files: list[UploadFile] = File(...)) -> list[dict]:
        out = []
        for f in files:
            if Path(f.filename or "").suffix.lower() not in ALLOWED_SUFFIXES:
                raise HTTPException(415, f"{f.filename!r}: upload a PDF, JPG or PNG")
            data = f.file.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{f.filename!r} is larger than {MAX_UPLOAD_BYTES // 2**20} MB")
            try:
                out.append({"document_id": svc().save_upload(f.filename, data), "filename": f.filename})
            except ValueError as e:
                raise HTTPException(422, str(e))
        return out

    @app.post("/reconcile")
    def reconcile(req: ReconcileRequest) -> dict:
        try:
            run_id = svc().reconcile(req.document_ids)
        except ValueError as e:
            raise HTTPException(422, str(e))
        report = svc().db.get_report(run_id)
        return {"run_id": run_id, "status": report["run"]["status"], "note": report["run"]["note"],
                "discrepancies": report["run"]["n_findings"], "total_overbilled": report["run"]["total_overbilled"]}

    @app.get("/runs")
    def runs(limit: int = Query(50, ge=1, le=500)) -> list[dict]:
        return svc().db.list_runs(limit)

    @app.get("/runs/{run_id}/report")
    def report(run_id: int) -> dict:
        rep = svc().db.get_report(run_id)
        if rep is None:
            raise HTTPException(404, f"run {run_id} not found")
        return rep

    @app.get("/analytics/overview")
    def overview() -> dict:
        return queries.overview(svc().db)

    @app.get("/analytics/suppliers")
    def suppliers() -> list[dict]:
        return _records(queries.supplier_scorecard(svc().db))

    @app.get("/analytics/monthly")
    def monthly(supplier_id: int | None = None) -> list[dict]:
        return _records(queries.monthly_trend(svc().db, supplier_id))

    @app.get("/analytics/top-skus")
    def top_skus(n: int = Query(10, ge=1, le=100)) -> list[dict]:
        return _records(queries.top_skus(svc().db, master(), n))

    @app.get("/analytics/errors")
    def errors(supplier_id: int | None = None) -> list[dict]:
        return _records(queries.error_breakdown(svc().db, supplier_id))

    return app


app = create_app()
