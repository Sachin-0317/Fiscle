import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fiscle.api.main import create_app
from fiscle.datagen.dataset import generate
from fiscle.datagen.sku import load_sku_master
from fiscle.db.repository import Database
from fiscle.pipeline.service import ReconciliationService
from fiscle.pipeline.systems import build_system


class StubSystem:
    """Stands in for a Pipeline: returns canned documents so the service/API logic is tested on its own."""
    name, ocr_name = "STUB", "none"

    def __init__(self, docs, findings=(), notes=(), fail=False):
        self.docs, self._findings, self._notes, self.fail, self._i = docs, list(findings), list(notes), fail, 0

    def read_document(self, img):
        if self.fail:
            raise RuntimeError("ocr exploded")
        doc = dict(self.docs[self._i % len(self.docs)])
        self._i += 1
        return doc

    def check(self, docs):
        return self._findings, self._notes


def jpeg_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (300, 400), "white").save(buf, "JPEG")
    return buf.getvalue()


PO = {"doc_type": "PO", "document_no": "PO-1", "po_reference": None, "date": "2026-01-01", "lines": [], "gstins": ["33AAAAA0000A1Z1"], "supplier_name": "Acme"}
INV = {"doc_type": "INVOICE", "document_no": "INV-1", "po_reference": "PO-1", "date": "2026-01-05", "subtotal": 100.0,
       "lines": [{"item_name": "Cola", "sku_id": "S1", "quantity": 5, "unit": "piece", "rate": 20.0, "line_total": 100.0}],
       "gstins": ["33AAAAA0000A1Z1"], "supplier_name": "Acme"}
FINDING = {"type": "QTY_EXCESS", "severity": "high", "sku_id": "S1", "line": 1, "doc_no": "INV-1", "expected": "4",
           "actual": "5", "rupee_impact": 20.0, "explanation": "1 units of Cola billed but not received", "unit": "piece"}
NOTE = {"type": "PARTIAL_SHIPMENT", "severity": "info", "sku_id": "S1", "line": 1, "doc_no": "PO-1", "expected": "5",
        "actual": "4", "rupee_impact": 0.0, "explanation": "partial", "unit": "piece"}


def make_service(tmp_path, system):
    return ReconciliationService(Database(tmp_path / "t.db"), system, tmp_path / "uploads")


# ---------------------------------------------------------------- service
def test_save_upload_renders_images_and_pdfs(tmp_path):
    svc = make_service(tmp_path, StubSystem([PO]))
    doc_id = svc.save_upload("my invoice (1).jpg", jpeg_bytes())
    row = svc.db.get_document(doc_id)
    assert row["filename"] == "my invoice (1).jpg" and row["stored_path"].endswith(".jpg")
    assert Image.open(row["stored_path"]).size == (300, 400)
    with pytest.raises(ValueError, match="could not read"):
        svc.save_upload("notes.txt", b"hello")
    with pytest.raises(ValueError, match="could not read"):
        svc.save_upload("broken.pdf", b"not a pdf")


def test_reconcile_stores_documents_findings_and_supplier(tmp_path):
    svc = make_service(tmp_path, StubSystem([PO, INV], [FINDING], [NOTE]))
    ids = [svc.save_upload("po.jpg", jpeg_bytes()), svc.save_upload("inv.jpg", jpeg_bytes())]
    run_id = svc.reconcile(ids)
    rep = svc.db.get_report(run_id)
    assert rep["run"]["status"] == "ok" and rep["run"]["supplier_name"] == "Acme" and rep["run"]["po_reference"] == "PO-1"
    assert rep["run"]["n_findings"] == 1 and rep["run"]["total_overbilled"] == 20.0 and rep["run"]["system"] == "STUB"
    assert [d["doc_type"] for d in rep["documents"]] == ["PO", "INVOICE"] and rep["documents"][1]["lines"][0]["sku_id"] == "S1"
    assert [f["type"] for f in rep["findings"]] == ["QTY_EXCESS", "PARTIAL_SHIPMENT"]
    assert rep["findings"][0]["document_id"] == rep["documents"][1]["id"]


def test_run_without_an_invoice_needs_review(tmp_path):
    svc = make_service(tmp_path, StubSystem([PO]))
    run_id = svc.reconcile([svc.save_upload("po.jpg", jpeg_bytes())])
    run = svc.db.get_report(run_id)["run"]
    assert run["status"] == "needs_review" and "no invoice" in run["note"]


def test_failures_are_recorded_and_reraised(tmp_path):
    svc = make_service(tmp_path, StubSystem([PO], fail=True))
    with pytest.raises(RuntimeError, match="ocr exploded"):
        svc.reconcile([svc.save_upload("po.jpg", jpeg_bytes())])
    run = svc.db.list_runs()[0]
    assert run["status"] == "failed" and run["note"] == "ocr exploded"
    with pytest.raises(ValueError, match="no documents"):
        svc.reconcile([])
    with pytest.raises(ValueError, match="unknown document ids"):
        svc.reconcile([12345])


# ---------------------------------------------------------------- API
@pytest.fixture()
def client(tmp_path):
    return TestClient(create_app(make_service(tmp_path, StubSystem([PO, INV], [FINDING], [NOTE]))))


def upload(client, *names):
    return client.post("/documents", files=[("files", (n, jpeg_bytes(), "image/jpeg")) for n in names])


def test_api_health_upload_reconcile_report_flow(client):
    assert client.get("/health").json() == {"status": "ok", "system": "STUB", "ocr": "none"}
    up = upload(client, "po.jpg", "inv.jpg")
    assert up.status_code == 200 and [u["filename"] for u in up.json()] == ["po.jpg", "inv.jpg"]
    ids = [u["document_id"] for u in up.json()]
    r = client.post("/reconcile", json={"document_ids": ids})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["discrepancies"] == 1 and body["total_overbilled"] == 20.0
    rep = client.get(f"/runs/{body['run_id']}/report").json()
    assert rep["findings"][0]["explanation"].startswith("1 units of Cola") and len(rep["documents"]) == 2
    assert [r["id"] for r in client.get("/runs").json()] == [body["run_id"]]


def test_api_rejects_bad_requests(client, monkeypatch):
    assert client.post("/documents", files=[("files", ("a.txt", b"x", "text/plain"))]).status_code == 415
    assert client.post("/documents", files=[("files", ("a.pdf", b"nope", "application/pdf"))]).status_code == 422
    monkeypatch.setattr("fiscle.api.main.MAX_UPLOAD_BYTES", 10)
    assert upload(client, "big.jpg").status_code == 413
    assert client.post("/reconcile", json={"document_ids": []}).status_code == 422
    assert client.post("/reconcile", json={"document_ids": [999]}).status_code == 422
    assert client.get("/runs/999/report").status_code == 404


def test_api_analytics_endpoints_return_clean_json(client):
    ids = [u["document_id"] for u in upload(client, "po.jpg", "inv.jpg").json()]
    client.post("/reconcile", json={"document_ids": ids})
    assert client.get("/analytics/overview").json()["runs"] == 1
    sup = client.get("/analytics/suppliers").json()
    assert sup[0]["supplier"] == "Acme" and sup[0]["discrepancy_rate"] == 1.0 and "reliability_score" in sup[0]
    assert client.get("/analytics/monthly").json()[0]["month"] == "2026-01"
    assert client.get("/analytics/errors").json()[0]["type"] == "QTY_EXCESS"
    assert client.get("/analytics/top-skus?n=5").json()[0]["sku_id"] == "S1"
    assert client.get("/analytics/top-skus?n=0").status_code == 422


# ---------------------------------------------------------------- real pipeline -> database
def test_real_pipeline_through_service_stores_the_injected_discrepancies(tmp_path):
    """Generated PO/GRN/invoice pages -> C+R pipeline (perfect OCR) -> service -> database == injected truth."""
    data = tmp_path / "synthetic"
    generate(3, data, data / "sku_master.csv", seed=9)                 # sets 1-3 use templates 1-3
    master = load_sku_master(data / "sku_master.csv")

    def perfect_ocr(img):
        meta = json.loads(img.with_name(img.name.replace(".jpg", ".words.json")).read_text(encoding="utf-8"))
        return [{"text": w["text"], "box": w["box"]} for w in meta["words"]]

    svc = make_service(tmp_path, build_system("C+R", master, "doctr", data, raw_dir=tmp_path / "raw", ocr=perfect_ocr))
    stored = truth = 0
    for set_dir in sorted(data.glob("set_*")):
        s = json.loads((set_dir / "set.json").read_text(encoding="utf-8"))
        ids = [svc.register_image(p.name, p) for p in sorted(set_dir.glob("*.clean.jpg"))]
        rep = svc.db.get_report(svc.reconcile(ids))
        found = sorted((f["type"], f["sku_id"]) for f in rep["findings"] if f["severity"] != "info")
        expected = sorted((d["type"], d["sku_id"]) for d in s["discrepancies"])
        assert found == expected, set_dir.name
        assert rep["run"]["status"] == "ok" and rep["run"]["supplier_name"] == s["supplier"]
        stored += len(found)
        truth += len(expected)
    assert stored == truth

    # a real generated PDF goes through the upload path (PDF -> page image) as well
    pdf = next(data.glob("set_0001/*.pdf"))
    page = svc.db.get_document(svc.save_upload(pdf.name, pdf.read_bytes()))["stored_path"]
    assert Image.open(page).size == (992, 1404)                         # A4 at 120 dpi: the size of the training pages
