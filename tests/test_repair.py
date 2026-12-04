import pandas as pd

from fiscle.config import load_settings
from fiscle.rules.engine import reconcile
from fiscle.rules.repair import repair_documents, strip_leading_digit

TOL = 1.0
MASTER = pd.DataFrame([{"sku_id": "S1", "canonical_name": "Cola 500ml", "pack_size": 24, "hsn": "2202", "gst_rate": 18}])


def line(q=10, r=100.0, t=1000.0, gst=18, sku="S1"):
    return {"sku_id": sku, "item_name": "x", "quantity": q, "unit": "piece", "rate": r, "line_total": t, "gst_rate": gst}


def invoice(lines, subtotal=None, cgst=None, sgst=None, igst=None, grand=None, kind="INVOICE"):
    return {"doc_type": kind, "document_no": "INV-1", "lines": lines, "subtotal": subtotal, "cgst": cgst, "sgst": sgst,
            "igst": igst, "grand_total": grand, "gstins": []}


def test_strip_leading_digit():
    assert strip_leading_digit(23021.12) == 3021.12 and strip_leading_digit(8160.54) == 160.54
    assert strip_leading_digit(5.0) is None and strip_leading_digit(100.0) is None      # never repairs to zero


def test_rate_with_a_stray_leading_digit_is_repaired_when_it_makes_the_line_consistent():
    d = invoice([line(q=10, r=2100.0, t=1000.0)])                 # ₹100 read as ₹2100
    notes = repair_documents([d], TOL)
    assert d["lines"][0]["rate"] == 100.0 and d["repairs"] == [{"field": "rate", "line": 1, "from": 2100.0, "to": 100.0}]
    assert [n.type for n in notes] == ["AMOUNT_REPAIRED"] and "stray leading digit" in notes[0].explanation
    assert "quantity x rate then equals the line total" in notes[0].explanation and notes[0].rupee_impact == 0.0


def test_line_total_subtotal_tax_and_grand_total_repairs():
    d = invoice([line(t=21000.0, r=100.0, q=10), line(q=5, r=20.0, t=100.0, gst=12)],        # line 1 total: 1000 -> 21000
                subtotal=21100.0, cgst=90.0, sgst=90.0, grand=1280.0)
    repair_documents([d], TOL)
    assert d["lines"][0]["line_total"] == 1000.0 and d["subtotal"] == 1100.0           # line total, then subtotal
    assert [r["field"] for r in d["repairs"]] == ["line_total", "subtotal"]
    # an independent subtotal misread: the sum of the (consistent) line totals is 1100
    d = invoice([line(), line(q=5, r=20.0, t=100.0, gst=12)], subtotal=21100.0, cgst=96.0, sgst=96.0, grand=1292.0)
    repair_documents([d], TOL)
    assert d["subtotal"] == 1100.0
    # tax read with a leading digit: expected tax = 1000*18% + 100*12% = 192
    d = invoice([line(), line(q=5, r=20.0, t=100.0, gst=12)], subtotal=1100.0, cgst=96.0, sgst=296.0, grand=1292.0)
    repair_documents([d], TOL)
    assert d["sgst"] == 96.0
    d = invoice([line()], subtotal=1000.0, cgst=90.0, sgst=90.0, grand=21180.0)               # grand total 1180 -> 21180
    repair_documents([d], TOL)
    assert d["grand_total"] == 1180.0
    assert [r["field"] for r in d["repairs"]] == ["grand_total"]


def test_real_discrepancies_and_consistent_documents_are_left_alone():
    consistent = invoice([line()], subtotal=1000.0, cgst=90.0, sgst=90.0, grand=1180.0)
    assert repair_documents([consistent], TOL) == [] and "repairs" not in consistent
    off_by_137 = invoice([line()], subtotal=1000.0, cgst=90.0, sgst=90.0, grand=1317.0)      # a genuine total error
    assert repair_documents([off_by_137], TOL) == [] and off_by_137["grand_total"] == 1317.0
    real_price_error = invoice([line(q=10, r=120.0, t=1200.0)])                              # consistent line: not a misread
    assert repair_documents([real_price_error], TOL) == [] and real_price_error["lines"][0]["rate"] == 120.0
    missing = invoice([line(r=None)], subtotal=None)
    assert repair_documents([missing], TOL) == []                                             # nothing to check against


def test_only_priced_documents_are_repaired():
    grn = invoice([line(r=2100.0)], kind="GRN")
    assert repair_documents([grn], TOL) == [] and grn["lines"][0]["rate"] == 2100.0


def test_implausibly_large_errors_become_check_notes_but_realistic_ones_are_kept():
    cfg = load_settings()
    po = {"doc_type": "PO", "document_no": "PO-1", "lines": [line(q=100, r=10.0, t=1000.0)], "gstins": []}
    grn = {"doc_type": "GRN", "document_no": "G-1", "lines": [line(q=100, r=None, t=None, gst=None)], "gstins": []}
    # grand total 21 lakh on a 1,180 invoice: two digits wrong, so no single-digit repair can fix it
    huge = invoice([line(q=100, r=10.0, t=1000.0)], subtotal=1000.0, cgst=90.0, sgst=90.0, grand=2111093.84)
    f = reconcile([po, grn, huge], MASTER, cfg)
    assert [x.type for x in f] == ["IMPLAUSIBLE_AMOUNT"] and f[0].severity == "info" and "misread" in f[0].explanation
    # a 137 rupee total error on 1,180 (11.6%) is realistic and stays a discrepancy
    small = invoice([line(q=100, r=10.0, t=1000.0)], subtotal=1000.0, cgst=90.0, sgst=90.0, grand=1317.0)
    assert [x.type for x in reconcile([po, grn, small], MASTER, cfg) if x.severity != "info"] == ["TOTAL_MISMATCH"]
    # a price three times the agreed rate (consistent line) is implausible; +10% is a real mismatch
    tripled = invoice([line(q=100, r=40.0, t=4000.0)], subtotal=4000.0, cgst=360.0, sgst=360.0, grand=4720.0)
    assert "IMPLAUSIBLE_AMOUNT" in [x.type for x in reconcile([po, grn, tripled], MASTER, cfg)]
    plus10 = invoice([line(q=100, r=11.0, t=1100.0)], subtotal=1100.0, cgst=99.0, sgst=99.0, grand=1298.0)
    assert [x.type for x in reconcile([po, grn, plus10], MASTER, cfg) if x.severity != "info"] == ["PRICE_MISMATCH"]
    strict = {**cfg, "plausibility": {"max_arithmetic_error_pct": 1e9, "max_price_deviation_pct": 1e9}}
    assert "TOTAL_MISMATCH" in [x.type for x in reconcile([po, grn, huge], MASTER, strict)]


def test_misread_amount_no_longer_becomes_a_huge_overbilling_in_the_engine():
    cfg = load_settings()
    po = {"doc_type": "PO", "document_no": "PO-1", "lines": [line(q=100, r=10.0, t=1000.0)], "gstins": []}
    grn = {"doc_type": "GRN", "document_no": "G-1", "lines": [line(q=100, r=None, t=None, gst=None)], "gstins": []}
    inv = invoice([line(q=100, r=210.0, t=1000.0)], subtotal=1000.0, cgst=90.0, sgst=90.0, grand=1180.0)   # ₹10 read as ₹210
    findings = reconcile([po, grn, inv], MASTER, cfg)
    real = [f for f in findings if f.severity != "info"]
    assert real == [], [(f.type, f.rupee_impact) for f in real]
    assert [f.type for f in findings] == ["AMOUNT_REPAIRED"] and findings[0].severity == "info"
    assert inv["lines"][0]["rate"] == 10.0
