import json
from collections import Counter

import cv2
import numpy as np
import pytest
from PIL import Image

from fiscle.datagen.dataset import generate
from fiscle.datagen.sku import load_sku_master
from fiscle.evaluation.metrics import counts, discrepancy_counts, gt_tuples, match_counts, pred_tuples, prf
from fiscle.extraction.normalize import norm_unit, parse_date, parse_gst, parse_int, parse_money
from fiscle.extraction.regex_extractor import extract
from fiscle.matching.baseline import ExactMatcher, FuzzyMatcher
from fiscle.ocr.engine import deskew, estimate_skew
from fiscle.rules.baseline import reconcile

TOL = {"rounding_rupees": 1.0, "price_pct": 0.5}


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    generate(5, out, out / "sku_master.csv", seed=11)   # sets 1-5 -> templates 1-5
    return out


def _perfect_ocr(data, set_id, stem):
    """Ground-truth words as if OCR were perfect (isolates extractor logic from OCR errors)."""
    meta = json.loads((data / set_id / f"{stem}.clean.words.json").read_text(encoding="utf-8"))
    return [{"text": w["text"], "box": w["box"]} for w in meta["words"]]


def test_normalizers():
    assert parse_money("₹ 12,34,567.50") == 1234567.5 and parse_money("no number") is None
    assert parse_int("1,200") == 1200 and parse_int("12ab") is None
    assert parse_gst("18%") == 18 and parse_gst("x") is None
    assert norm_unit("PCS") == "piece" and norm_unit("Cs") == "case" and norm_unit("kg") is None
    assert parse_date("05-May-2026") == "2026-05-05" and parse_date("05/05/2026") == "2026-05-05"
    assert parse_date("05.05.26") == "2026-05-05" and parse_date("32/13/2026") is None


def test_extractor_exact_on_perfect_ocr_for_seen_templates(data):
    for set_id, template in (("set_0001", 1), ("set_0002", 2), ("set_0003", 3)):
        s = json.loads((data / set_id / "set.json").read_text(encoding="utf-8"))
        assert s["template"] == template
        for doc in s["docs"]:
            got = extract(_perfect_ocr(data, set_id, doc["stem"]))
            assert got["doc_type"] == doc["doc_type"] and got["document_no"] == doc["doc_no"]
            assert got["date"] == doc["date"] and got["supplier_name"] == doc["supplier"]["name"]
            assert [l["quantity"] for l in got["lines"]] == [int(l["qty"]) for l in doc["lines"]]
            assert [l["item_name"] for l in got["lines"]] == [l["item_name"] for l in doc["lines"]]
            if doc["show_prices"]:
                assert [l["line_total"] for l in got["lines"]] == [l["line_total"] for l in doc["lines"]]
                assert got["grand_total"] == doc["totals"]["grand_total"]
            assert gt_tuples([doc]) == pred_tuples([got])     # perfect OCR + seen template -> perfect extraction


def test_extractor_runs_on_unseen_templates(data):
    for set_id in ("set_0004", "set_0005"):
        s = json.loads((data / set_id / "set.json").read_text(encoding="utf-8"))
        for doc in s["docs"]:
            got = extract(_perfect_ocr(data, set_id, doc["stem"]))
            assert got["doc_type"] == doc["doc_type"]       # layout-independent regex still works


def test_extractor_survives_header_without_item_column():
    """Regression: a header OCR'd without an item column used to raise ValueError."""
    box = lambda x, y: [x, y, x + 40, y + 10]
    words = [{"text": t, "box": box(10 + 60 * i, 100)} for i, t in enumerate(["#", "Qty", "Unit", "Rate", "Amount"])]
    words += [{"text": t, "box": box(10 + 60 * i, 130)} for i, t in enumerate(["1", "5", "case", "10.00", "50.00"])]
    assert extract(words)["lines"] == []


def test_matchers(data):
    master = load_sku_master(data / "sku_master.csv")
    exact, fuzzy = ExactMatcher(master), FuzzyMatcher(master, 80)
    canon = master.iloc[0]
    assert exact.match(canon["canonical_name"])[0] == canon["sku_id"]
    assert exact.match(canon["canonical_name"].upper())[0] is None       # exact means exact
    assert fuzzy.match(canon["canonical_name"].upper())[0] == canon["sku_id"]
    assert fuzzy.match("Totally unrelated gadget")[0] is None


def _inv(lines, **kw):
    return {"doc_type": "INVOICE", "lines": lines, "gstins": [], **kw}


def test_reconcile_qty_excess_and_billed_not_received():
    line = lambda sku, q, rate=10.0, unit="piece", gst=18: {"sku_id": sku, "quantity": q, "rate": rate,
                                                              "unit": unit, "gst_rate": gst, "line_total": q * rate}
    grn = {"doc_type": "GRN", "lines": [line("S1", 470)]}
    po = {"doc_type": "PO", "lines": [line("S1", 500), line("S2", 5)]}
    inv = _inv([line("S1", 480), line("S2", 5)])
    f = {(x["type"], x["sku_id"]): x for x in reconcile([po, grn, inv], {"S1": 18, "S2": 18}, TOL)}
    assert f[("QTY_EXCESS", "S1")]["rupee_impact"] == 100.0 and f[("QTY_EXCESS", "S1")]["expected"] == 470
    assert ("BILLED_NOT_RECEIVED", "S2") in f


def test_reconcile_skips_unit_mismatch_and_flags_price_gst_total_type():
    mk = lambda **k: {"sku_id": "S1", "quantity": 10, "rate": 100.0, "unit": "case", "gst_rate": 18,
                      "line_total": 1000.0, **k}
    po = {"doc_type": "PO", "lines": [mk()]}
    grn = {"doc_type": "GRN", "lines": [mk()]}
    in_pieces = _inv([mk(unit="piece", quantity=120, rate=8.33)])
    assert reconcile([po, grn, in_pieces], {"S1": 18}, TOL) == []     # naive baseline cannot compare units
    bad = _inv([mk(rate=120.0, gst_rate=28)], gstins=["33ABCDE1234F1Z5", "33ABCDE9999F1Z1"],
               subtotal=1200.0, cgst=0.0, sgst=0.0, igst=216.0, grand_total=1500.0)
    kinds = {f["type"] for f in reconcile([po, grn, bad], {"S1": 18}, TOL)}
    assert kinds == {"PRICE_MISMATCH", "GST_RATE_WRONG", "GST_TYPE_WRONG", "TOTAL_MISMATCH"}


def test_reconcile_rounding_is_not_a_discrepancy():
    inv = _inv([], subtotal=1000.0, cgst=90.0, sgst=90.0, igst=0.0, grand_total=1180.0 + 0.4)
    assert reconcile([inv], {}, TOL) == []


def test_metrics_math_and_alignment():
    assert prf({"tp": 2, "fp": 2, "fn": 0}) == (0.5, 1.0, pytest.approx(2 / 3))
    assert counts(Counter("aab"), Counter("abb")) == {"tp": 2, "fp": 1, "fn": 1}
    gt = [{"type": "QTY_EXCESS", "sku_id": "S1"}, {"type": "GST_TYPE_WRONG", "sku_id": None}]
    assert discrepancy_counts(gt, [{"type": "QTY_EXCESS", "sku_id": "S1"}, {"type": "TOTAL_MISMATCH", "sku_id": None}]) \
        == {"tp": 1, "fp": 1, "fn": 1}
    docs = [{"doc_type": "INVOICE", "lines": [{"item_name": "Alpha 1L", "qty": 5, "sku_id": "S1"},
                                              {"item_name": "Beta 2L", "qty": 7, "sku_id": "S2"}]}]
    pred = [{"doc_type": "INVOICE", "lines": [{"item_name": "Beta 2L", "quantity": 7, "sku_id": "S2"},
                                              {"item_name": "Alpha 1L", "quantity": 5, "sku_id": "S9"}]}]
    assert match_counts(docs, pred) == {"correct": 1, "total": 2}     # order-independent alignment


def test_deskew_recovers_rotation(data):
    img = np.array(Image.open(data / "set_0001" / "2_INVOICE.clean.jpg").convert("RGB"))
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.0)
    rotated = cv2.warpAffine(img, m, (w, h), borderValue=(255, 255, 255))
    assert abs(estimate_skew(cv2.cvtColor(rotated, cv2.COLOR_RGB2GRAY)) - (-3.0)) < 0.6
    assert abs(estimate_skew(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))) < 0.6
    assert deskew(rotated)[0].shape == rotated.shape
