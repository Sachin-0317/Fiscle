import pandas as pd
import pytest

from fiscle.analytics import queries
from fiscle.db.repository import Database

MASTER = pd.DataFrame({"sku_id": ["S1", "S2"], "canonical_name": ["Cola 500ml", "Biscuit 100g"]})
P = {"weight_rate": 0.6, "weight_value": 0.4, "value_cap_pct": 5.0, "min_runs": 2}
CFG = {"analytics": P}


def add_run(db, supplier, gstin, invoice_date, subtotal, findings, source="upload", status="ok", system="D"):
    """Store one finished reconciliation: an invoice document plus the given findings."""
    sid = db.upsert_supplier(gstin, supplier)
    run = db.create_run(system, "doctr", source, created_at="2026-12-01T10:00:00+00:00")
    doc = db.add_document("inv.jpg", "x.jpg")
    db.save_extraction(doc, run, {"doc_type": "INVOICE", "document_no": f"INV-{run}", "date": invoice_date,
                                  "subtotal": subtotal, "lines": [{"item_name": "a", "sku_id": "S1", "quantity": 1},
                                                                  {"item_name": "b", "sku_id": "S2", "quantity": 1}]}, sid)
    db.add_findings(run, [{**x, "doc_no": f"INV-{run}"} for x in findings], {f"INV-{run}": doc})   # as the real pipeline does
    db.finish_run(run, sid, f"PO-{run}", status, None)
    return run


def f(kind, impact, sku="S1", severity="high"):
    return {"type": kind, "severity": severity, "sku_id": sku, "line": 1, "doc_no": None, "expected": 1, "actual": 2,
            "rupee_impact": impact, "explanation": f"{kind} explained"}


@pytest.fixture()
def db():
    d = Database(":memory:")
    # supplier A: 2 runs, both with discrepancies; supplier B: 2 runs, one with
    add_run(d, "Acme", "33AAAAA0000A1Z1", "2026-01-10", 1000.0, [f("QTY_EXCESS", 100.0), f("PRICE_MISMATCH", 50.0, "S2", "medium")])
    add_run(d, "Acme", "33AAAAA0000A1Z1", "2026-02-10", 1000.0, [f("QTY_EXCESS", 50.0)])
    add_run(d, "Beta", "27BBBBB0000B1Z2", "2026-01-20", 2000.0, [f("PRICE_MISMATCH", -30.0, "S2", "medium"),
                                                              f("PARTIAL_SHIPMENT", 0.0, "S1", "info")])
    add_run(d, "Beta", "27BBBBB0000B1Z2", "2026-02-20", 2000.0, [])
    return d


def test_schema_and_upsert_supplier_by_gstin():
    d = Database(":memory:")
    a = d.upsert_supplier("33AAAAA0000A1Z1", "Acme Traders")
    assert d.upsert_supplier("33AAAAA0000A1Z1", "Totally Different Name") == a     # same GSTIN: same supplier
    assert d.upsert_supplier("27BBBBB0000B1Z2", "Beta Foods") != a
    assert d.upsert_supplier(None, "No GSTIN Co") == d.upsert_supplier(None, "No GSTIN Co")
    assert d.upsert_supplier(None, None) is None
    with d.connect() as c:
        assert c.execute("SELECT name FROM suppliers WHERE id = ?", (a,)).fetchone()[0] == "Acme Traders"   # never renamed


def test_misread_years_are_not_stored_and_fall_back_to_the_upload_month():
    from fiscle.db.repository import plausible_date
    assert plausible_date("2026-05-01") == "2026-05-01" and plausible_date("2999-01-01") is None
    assert plausible_date("1926-01-10") is None and plausible_date(None) is None and plausible_date("") is None
    d = Database(":memory:")
    add_run(d, "Acme", "33AAAAA0000A1Z1", "2926-01-10", 1000.0, [f("QTY_EXCESS", 5.0)])      # created_at is 2026-12-01
    assert list(queries.monthly_trend(d)["month"]) == ["2026-12"]


def test_ocr_noise_in_gstin_or_name_does_not_create_a_new_supplier():
    d = Database(":memory:")
    a = d.upsert_supplier("33QAHFT6804A1ZF", "Murty, Kala and Tata")
    assert d.upsert_supplier("33QAHFT6804A1ZE", "Murty, Kala and Tata") == a          # one GSTIN character misread
    assert d.upsert_supplier("33OAHFT6B04A1ZF", "Murty, Kala and Tata") == a          # two misread, same name
    assert d.upsert_supplier("33ZZZZZ9999Z1Z9", "Murty. Kala and Tata") == a          # GSTIN unreadable, name nearly equal
    assert d.upsert_supplier(None, "Murty Kala and Tata") == a                          # no GSTIN at all
    assert d.upsert_supplier("29LMNOP1234Q1Z5", "Beta Foods Pvt Ltd") != a             # a genuinely different supplier
    with d.connect() as c:
        assert c.execute("SELECT COUNT(*) FROM suppliers").fetchone()[0] == 2


def test_run_summary_counts_only_real_discrepancies_and_positive_impacts(db):
    runs = {r["id"]: r for r in db.list_runs()}
    assert runs[1]["n_findings"] == 2 and runs[1]["total_overbilled"] == 150.0
    assert runs[3]["n_findings"] == 1 and runs[3]["total_overbilled"] == 0.0     # underbilling and INFO are not overbilled
    assert runs[4]["n_findings"] == 0 and runs[4]["n_documents"] == 1


def test_report_has_documents_lines_and_findings_worst_first(db):
    rep = db.get_report(1)
    assert rep["run"]["supplier_name"] == "Acme" and rep["run"]["po_reference"] == "PO-1"
    assert [x["severity"] for x in rep["findings"]] == ["high", "medium"]
    assert rep["documents"][0]["doc_type"] == "INVOICE" and len(rep["documents"][0]["lines"]) == 2
    assert rep["findings"][0]["document_id"] == rep["documents"][0]["id"]          # linked through the invoice number
    assert db.get_report(999) is None


def test_scorecard_rates_and_reliability_formula(db):
    sc = queries.supplier_scorecard(db, cfg=CFG).set_index("supplier")
    acme, beta = sc.loc["Acme"], sc.loc["Beta"]
    assert acme["runs"] == 2 and acme["discrepancy_rate"] == 1.0 and acme["overbilled"] == 200.0
    assert acme["overbilled_pct"] == pytest.approx(10.0)                           # 200 / 2000
    assert acme["reliability_score"] == pytest.approx(100 * (1 - (0.6 * 1.0 + 0.4 * 1.0)))     # 0.0
    assert beta["discrepancy_rate"] == 0.5 and beta["overbilled"] == 0.0
    assert beta["reliability_score"] == pytest.approx(100 * (1 - 0.6 * 0.5))                    # 70.0
    assert acme["discrepancies_per_100_lines"] == pytest.approx(3 / 4 * 100)                    # 3 findings, 4 invoice lines
    assert list(queries.supplier_scorecard(db, cfg=CFG)["supplier"]) == ["Acme", "Beta"]        # least reliable first
    assert not sc["low_data"].any()
    assert queries.supplier_scorecard(db, cfg={"analytics": {**P, "min_runs": 3}})["low_data"].all()


def test_reliability_score_bounds():
    assert queries.reliability_score(0.0, 0.0, P) == 100.0
    assert queries.reliability_score(1.0, 50.0, P) == 0.0                           # the value penalty is capped
    assert 0 <= queries.reliability_score(0.3, 2.0, P) <= 100


def test_monthly_trend_uses_invoice_date(db):
    t = queries.monthly_trend(db).set_index("month")
    assert list(t.index) == ["2026-01", "2026-02"]
    assert t.loc["2026-01", "runs"] == 2 and t.loc["2026-01", "runs_with_discrepancy"] == 2
    assert t.loc["2026-01", "overbilled"] == 150.0 and t.loc["2026-02", "discrepancy_rate"] == 0.5
    acme = queries.monthly_trend(db, supplier_id=1).set_index("month")
    assert acme.loc["2026-02", "overbilled"] == 50.0


def test_top_skus_and_error_breakdown(db):
    top = queries.top_skus(db, MASTER)
    # S1: two QTY_EXCESS (+150); S2: two PRICE_MISMATCH (+50, -30 counts as a mismatch but not as overbilling);
    # the INFO partial-shipment note on S1 is not a mismatch. Ties on count are broken by overbilled amount.
    assert list(top["sku_id"]) == ["S1", "S2"] and list(top["mismatches"]) == [2, 2]
    assert list(top["overbilled"]) == [150.0, 50.0] and top.set_index("sku_id").loc["S1", "item"] == "Cola 500ml"
    err = queries.error_breakdown(db).set_index("type")
    assert err.loc["QTY_EXCESS", "count"] == 2 and err.loc["PRICE_MISMATCH", "count"] == 2
    assert "PARTIAL_SHIPMENT" not in err.index and err["share"].sum() == pytest.approx(1.0)
    assert queries.error_breakdown(db, supplier_id=2).set_index("type")["count"].to_dict() == {"PRICE_MISMATCH": 1}


def test_overview_and_source_filter(db):
    add_run(db, "Demo Co", "29CCCCC0000C1Z3", "2026-03-01", 500.0, [f("QTY_EXCESS", 10.0)], source="demo")
    add_run(db, "Failed Co", "29DDDDD0000D1Z4", "2026-03-01", 500.0, [f("QTY_EXCESS", 999.0)], status="failed")
    everything = queries.overview(db)
    assert everything["runs"] == 5 and everything["suppliers"] == 3 and everything["overbilled"] == 210.0   # failed run excluded
    real_only = queries.overview(db, ("upload",))
    assert real_only["runs"] == 4 and real_only["overbilled"] == 200.0
    assert "Demo Co" not in set(queries.supplier_scorecard(db, ("upload",))["supplier"])


def test_empty_database_gives_empty_results_not_errors():
    d = Database(":memory:")
    assert queries.supplier_scorecard(d).empty and queries.monthly_trend(d).empty
    assert queries.top_skus(d, MASTER).empty and queries.error_breakdown(d).empty
    assert queries.overview(d)["runs"] == 0


def test_database_persists_on_disk(tmp_path):
    path = tmp_path / "sub" / "fiscle.db"
    add_run(Database(path), "Acme", "33AAAAA0000A1Z1", "2026-01-10", 1000.0, [f("QTY_EXCESS", 1.0)])
    assert len(Database(path).list_runs()) == 1
