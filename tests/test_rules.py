import json

import pandas as pd
import pytest

from fiscle.config import load_settings
from fiscle.datagen.dataset import generate
from fiscle.datagen.sku import load_sku_master
from fiscle.evaluation.oracle import doc_to_parsed
from fiscle.rules.common import inr
from fiscle.rules.engine import reconcile
from fiscle.rules.severity import severity_of

MASTER = pd.DataFrame([
    {"sku_id": "S1", "canonical_name": "Cola 500ml", "pack_size": 24, "hsn": "2202", "gst_rate": 18},
    {"sku_id": "S2", "canonical_name": "Biscuit 100g", "pack_size": 48, "hsn": "1905", "gst_rate": 12},
])
CFG = load_settings()
SUP, BUY = "33ABCDE1234F1Z5", "33ZYXWV9876Q1Z2"           # same state (33): intra-state
OTHER = "27ABCDE1234F1Z5"                                  # Maharashtra: inter-state with BUY


def ln(sku, qty, unit="piece", rate=10.0, gst=18, total="auto"):
    t = round(qty * rate, 2) if total == "auto" else total
    return {"sku_id": sku, "item_name": sku, "quantity": qty, "unit": unit, "rate": rate, "line_total": t, "gst_rate": gst}


def doc(kind, lines, no=None, **extra):
    return {"doc_type": kind, "document_no": no or f"{kind}-1", "lines": lines, "gstins": [SUP, BUY], **extra}


def invoice(lines, no="INV-1", intra=True, **override):
    """An invoice whose totals are computed correctly, then selectively corrupted via `override`."""
    sub = round(sum(l["line_total"] for l in lines), 2)
    tax = round(sum(l["line_total"] * l["gst_rate"] / 100 for l in lines), 2)
    t = {"subtotal": sub, "cgst": round(tax / 2, 2) if intra else None, "sgst": round(tax / 2, 2) if intra else None,
         "igst": None if intra else tax, "grand_total": round(sub + tax, 2)}
    t.update(override)
    return doc("INVOICE", lines, no, **t)


def run(*docs):
    return reconcile(list(docs), MASTER, CFG)


def kinds(findings, include_info=False):
    return sorted(f.type for f in findings if include_info or f.severity != "info")


def one(findings, kind):
    hits = [f for f in findings if f.type == kind]
    assert len(hits) == 1, f"expected one {kind}, got {[f.type for f in findings]}"
    return hits[0]


# ---------------------------------------------------------------- quantity
def test_spec_example_po_500_grn_470_invoice_480():
    f = run(doc("PO", [ln("S1", 500)]), doc("GRN", [ln("S1", 470, rate=None, total=None)]),
            invoice([ln("S1", 480)]))
    hit = one(f, "QTY_EXCESS")
    assert (hit.expected, hit.actual) == ("470", "480") and hit.rupee_impact == 100.0
    assert hit.severity == "high" and hit.sku_id == "S1" and hit.line == 1 and hit.doc_no == "INV-1"
    assert "10 units of Cola 500ml billed but not received" in hit.explanation and "₹100.00" in hit.explanation


def test_billed_but_item_missing_from_grn():
    f = run(doc("PO", [ln("S1", 100), ln("S2", 50)]), doc("GRN", [ln("S1", 100, rate=None, total=None)]),
            invoice([ln("S1", 100), ln("S2", 50, rate=5.0)]))
    hit = one(f, "BILLED_NOT_RECEIVED")
    assert hit.sku_id == "S2" and hit.rupee_impact == 250.0 and hit.severity == "high"
    assert "not on any goods receipt note" in hit.explanation


def test_partial_shipment_billed_correctly_is_not_an_error():
    f = run(doc("PO", [ln("S1", 500)]), doc("GRN", [ln("S1", 470, rate=None, total=None)]), invoice([ln("S1", 470)]))
    assert kinds(f) == []
    note = one(f, "PARTIAL_SHIPMENT")
    assert note.severity == "info" and note.expected == "500" and note.actual == "470"


def test_over_delivery_is_informational():
    f = run(doc("PO", [ln("S1", 100)]), doc("GRN", [ln("S1", 120, rate=None, total=None)]), invoice([ln("S1", 120)]))
    assert kinds(f) == [] and one(f, "OVER_DELIVERY").severity == "info"


def test_multiple_invoices_are_summed_before_comparing_with_grn():
    po, grn = doc("PO", [ln("S1", 500)]), doc("GRN", [ln("S1", 470, rate=None, total=None)])
    assert kinds(run(po, grn, invoice([ln("S1", 300)], "INV-1"), invoice([ln("S1", 170)], "INV-2"))) == []
    f = run(po, grn, invoice([ln("S1", 300)], "INV-1"), invoice([ln("S1", 200)], "INV-2"))
    hit = one(f, "QTY_EXCESS")
    assert hit.actual == "500" and hit.rupee_impact == 300.0 and hit.doc_no == "INV-2"


def test_case_and_piece_quantities_compare_after_conversion():
    po = doc("PO", [ln("S1", 20, "case", 240.0)])
    grn = doc("GRN", [ln("S1", 20, "case", None, total=None)])
    assert kinds(run(po, grn, invoice([ln("S1", 480, "piece", 10.0)]))) == []
    f = run(po, grn, invoice([ln("S1", 490, "piece", 10.0)]))
    hit = one(f, "QTY_EXCESS")
    assert (hit.expected, hit.actual, hit.rupee_impact) == ("480", "490", 100.0)


def test_no_grn_is_flagged_as_unverifiable():
    f = run(doc("PO", [ln("S1", 100)]), invoice([ln("S1", 100)]))
    assert kinds(f) == [] and one(f, "NO_GRN").severity == "info"


def test_quantity_tolerance_is_configurable():
    cfg = {**CFG, "tolerances": {**CFG["tolerances"], "quantity_units": 12}}
    docs = [doc("PO", [ln("S1", 500)]), doc("GRN", [ln("S1", 470, rate=None, total=None)]), invoice([ln("S1", 480)])]
    assert kinds(reconcile(docs, MASTER, cfg)) == []


# ---------------------------------------------------------------- price
def test_price_above_agreed_rate():
    f = run(doc("PO", [ln("S1", 100)]), doc("GRN", [ln("S1", 100, rate=None, total=None)]),
            invoice([ln("S1", 100, rate=12.0)]))
    hit = one(f, "PRICE_MISMATCH")
    assert (hit.expected, hit.actual, hit.rupee_impact) == (10.0, 12.0, 200.0)
    assert "20.0% above" in hit.explanation and "overbilled" in hit.explanation


def test_price_below_agreed_rate_is_negative_impact():
    f = run(doc("PO", [ln("S1", 100)]), doc("GRN", [ln("S1", 100, rate=None, total=None)]),
            invoice([ln("S1", 100, rate=9.0)]))
    hit = one(f, "PRICE_MISMATCH")
    assert hit.rupee_impact == -100.0 and "underbilled" in hit.explanation


def test_price_rounding_within_tolerance_and_case_vs_piece_rate():
    po = doc("PO", [ln("S1", 20, "case", 250.0)])                     # 250 / 24 = 10.4167 per piece
    grn = doc("GRN", [ln("S1", 20, "case", None, total=None)])
    assert kinds(run(po, grn, invoice([ln("S1", 480, "piece", 10.42)]))) == []   # invoice rounded to 2 dp
    f = run(po, grn, invoice([ln("S1", 480, "piece", 11.0)]))
    assert one(f, "PRICE_MISMATCH").rupee_impact == pytest.approx((11.0 - 250 / 24) * 480, abs=0.01)


# ---------------------------------------------------------------- totals
def test_line_total_arithmetic():
    f = run(invoice([ln("S1", 10, rate=10.0, total=105.0)]))
    hit = one(f, "LINE_TOTAL_MISMATCH")
    assert (hit.expected, hit.actual, hit.rupee_impact, hit.line) == (100.0, 105.0, 5.0, 1)
    assert kinds(run(invoice([ln("S1", 10, rate=10.0, total=100.4)]))) == []      # within rounding tolerance


def test_subtotal_must_equal_sum_of_lines():
    f = run(invoice([ln("S1", 10), ln("S2", 5, rate=4.0, gst=12)], subtotal=130.0))
    hit = one(f, "SUBTOTAL_MISMATCH")
    assert (hit.expected, hit.actual) == (120.0, 130.0)


def test_grand_total_and_rounding_tolerance():
    base = invoice([ln("S1", 100)])
    assert kinds(run(base)) == []
    nearest_rupee = invoice([ln("S1", 33, rate=10.55)])                            # 348.15 + 62.667 -> rounded printed total
    nearest_rupee["grand_total"] = float(round(nearest_rupee["grand_total"]))
    assert kinds(run(nearest_rupee)) == []                                         # legitimate rounding
    f = run(invoice([ln("S1", 100)], grand_total=1185.0))
    hit = one(f, "TOTAL_MISMATCH")
    assert (hit.expected, hit.actual, hit.rupee_impact) == (1180.0, 1185.0, 5.0)
    assert "difference of ₹5.00" in hit.explanation


def test_rounding_tolerance_is_configurable():
    strict = {**CFG, "tolerances": {**CFG["tolerances"], "rounding_rupees": 0.01}}
    off_by_40_paise = invoice([ln("S1", 100)], grand_total=1180.4)
    assert kinds(reconcile([off_by_40_paise], MASTER, strict)) == ["TOTAL_MISMATCH"]
    assert kinds(reconcile([off_by_40_paise], MASTER, CFG)) == []


# ---------------------------------------------------------------- GST
def test_gst_rate_must_match_hsn_rate_in_master():
    f = run(invoice([ln("S1", 100, gst=28)]))
    hit = one(f, "GST_RATE_WRONG")
    assert (hit.expected, hit.actual, hit.rupee_impact) == (18, 28, 100.0)
    assert "HSN 2202" in hit.explanation and "overcharged" in hit.explanation
    assert "GST_RATE_WRONG" not in kinds(run(invoice([ln("S1", 100, gst=18)])))


def test_igst_charged_inside_the_same_state():
    f = run(invoice([ln("S1", 100)], intra=False))
    hit = one(f, "GST_TYPE_WRONG")
    assert (hit.expected, hit.actual, hit.rupee_impact, hit.severity) == ("CGST+SGST", "IGST", 0.0, "medium")


def test_cgst_sgst_charged_across_states():
    d = invoice([ln("S1", 100)], intra=True)
    d["gstins"] = [OTHER, BUY]
    hit = one(run(d), "GST_TYPE_WRONG")
    assert (hit.expected, hit.actual) == ("IGST", "CGST+SGST")
    ok = invoice([ln("S1", 100)], intra=False)
    ok["gstins"] = [OTHER, BUY]
    assert kinds(run(ok)) == []


def test_tax_arithmetic():
    f = run(invoice([ln("S1", 100)], cgst=100.0, sgst=100.0, grand_total=1200.0))     # tax should be 180, not 200
    hit = one(f, "TAX_ARITHMETIC_MISMATCH")
    assert (hit.expected, hit.actual, hit.rupee_impact) == (180.0, 200.0, 20.0)
    f = run(invoice([ln("S1", 100)], cgst=100.0, sgst=80.0, grand_total=1180.0))
    assert "CGST" in one(f, "TAX_ARITHMETIC_MISMATCH").explanation


def test_buyer_state_comes_from_settings_when_the_buyer_gstin_is_not_printed():
    """Regression: template 3 prints only the supplier's GSTIN, which used to disable the intra/inter-state check."""
    wrong = invoice([ln("S1", 100)], intra=False)               # IGST charged
    wrong["gstins"] = [SUP]                                     # supplier state 33 == configured buyer state 33
    assert one(run(wrong), "GST_TYPE_WRONG").expected == "CGST+SGST"
    no_setting = {**CFG, "gst": {k: v for k, v in CFG["gst"].items() if k != "buyer_state_code"}}
    assert "GST_TYPE_WRONG" not in kinds(reconcile([wrong], MASTER, no_setting))     # nothing to compare: no guess
    inter = invoice([ln("S1", 100)], intra=True)                # CGST+SGST charged by a supplier in another state
    inter["gstins"] = [OTHER]
    assert one(run(inter), "GST_TYPE_WRONG").expected == "IGST"


def test_missing_gstins_skip_the_type_check_instead_of_guessing():
    d = invoice([ln("S1", 100)], intra=False)
    d["gstins"] = []
    assert "GST_TYPE_WRONG" not in kinds(run(d))


# ---------------------------------------------------------------- unverifiable lines, severity, output
def test_unmatched_and_unit_less_lines_are_not_checked_but_reported():
    unmatched = {**ln("S1", 10), "sku_id": None, "item_name": "mystery item"}
    f = run(doc("GRN", [ln("S1", 5, rate=None, total=None)]), invoice([unmatched]))
    hit = one(f, "UNVERIFIED_LINE")
    assert hit.severity == "info" and "mystery item" in hit.explanation and kinds(f) == []
    no_unit = ln("S1", 100, unit=None)
    assert "QTY_EXCESS" not in kinds(run(doc("GRN", [ln("S1", 5, rate=None, total=None)]), invoice([no_unit])))


def test_severity_rules():
    c = CFG["severity"]
    assert severity_of("QTY_EXCESS", 5.0, c) == "high"                  # billed-not-received is always high
    assert severity_of("PRICE_MISMATCH", 5000.0, c) == "high"            # large impact escalates
    assert severity_of("PRICE_MISMATCH", 500.0, c) == "medium"
    assert severity_of("PRICE_MISMATCH", -50.0, c) == "low"              # small impact downgrades (sign ignored)
    assert severity_of("GST_TYPE_WRONG", 0.0, c) == "medium"             # no money moved, still a compliance error
    assert severity_of("PARTIAL_SHIPMENT", 99999.0, c) == "info"


def test_findings_are_complete_and_sorted_most_severe_first():
    f = run(doc("PO", [ln("S1", 100)]), doc("GRN", [ln("S1", 90, rate=None, total=None)]),
            invoice([ln("S1", 100, rate=10.2, gst=28)]))
    assert [x.severity for x in f] == sorted((x.severity for x in f), key=["high", "medium", "low", "info"].index)
    for x in f:
        d = x.to_dict()
        assert d["type"] and d["explanation"] and d["severity"] and "expected" in d and "actual" in d
        assert isinstance(d["rupee_impact"], float)
    assert f[0].type == "QTY_EXCESS"


def test_internally_inconsistent_line_does_not_report_price_or_quantity_findings():
    """A misread digit that is not a leading-digit artifact (rate 12 instead of 10, total unchanged) must not
    become an 'overbilling' either. (A stray leading digit is repaired earlier; see test_repair.py.)"""
    po = doc("PO", [ln("S1", 100, rate=10.0)])
    grn = doc("GRN", [ln("S1", 100, rate=None, total=None)])
    misread = ln("S1", 100, rate=12.0, total=1000.0)              # rate misread: 100 x 12 != 1000, total agrees with PO
    f = run(po, grn, invoice([misread]))
    assert "PRICE_MISMATCH" not in kinds(f) and "LINE_TOTAL_MISMATCH" in kinds(f)
    note = one(f, "UNVERIFIED_LINE")
    assert note.severity == "info" and "price mismatch" in note.explanation and note.line == 1
    # the same rate with a consistent total is a real price discrepancy and is still reported
    real = run(po, grn, invoice([ln("S1", 100, rate=12.0)]))
    assert one(real, "PRICE_MISMATCH").rupee_impact == 200.0 and "UNVERIFIED_LINE" not in kinds(real, True)


def test_inr_formatting():
    assert inr(1234567.5) == "₹12,34,567.50" and inr(100) == "₹100.00" and inr(-5) == "-₹5.00"


# ---------------------------------------------------------------- engine vs generated ground truth
def test_engine_finds_exactly_the_injected_discrepancies_on_generated_sets(tmp_path):
    out = tmp_path / "synthetic"
    generate(8, out, out / "sku_master.csv", seed=33)
    master = load_sku_master(out / "sku_master.csv")
    injected = 0
    for set_dir in sorted(out.glob("set_*")):
        s = json.loads((set_dir / "set.json").read_text(encoding="utf-8"))
        found = sorted((f.type, f.sku_id) for f in reconcile([doc_to_parsed(d) for d in s["docs"]], master, CFG)
                       if f.severity != "info")
        truth = sorted((d["type"], d["sku_id"]) for d in s["discrepancies"])
        assert found == truth, set_dir.name
        injected += len(truth)
    assert injected > 0
