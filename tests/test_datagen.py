import json

import numpy as np
import pytest
from PIL import Image

from fiscle.config import ROOT
from fiscle.datagen.dataset import generate
from fiscle.datagen.render import money
from fiscle.datagen.sku import load_sku_master


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    manifest = generate(10, out, out / "sku_master.csv", seed=7)
    sets = {m["set_id"]: json.loads((out / m["set_id"] / "set.json").read_text(encoding="utf-8")) for m in manifest}
    return out, manifest, sets


def _fields(words_json):
    """Group labelled words into {(field, line): text}."""
    groups, cur = {}, None
    for w in words_json["words"]:
        if w["label"] == "O":
            cur = None
        elif w["label"].startswith("B-"):
            cur = (w["label"][2:].lower(), w["line"])
            groups[cur] = [w["text"]]
        elif cur:
            groups[cur].append(w["text"])
    return {k: " ".join(v) for k, v in groups.items()}


def test_money_indian_grouping():
    assert money(1234567.5) == "12,34,567.50"
    assert money(999.0) == "999.00"
    assert money(1000) == "1,000.00"


def test_sku_master_valid(data):
    out, _, _ = data
    sku = load_sku_master(out / "sku_master.csv")
    assert sku["sku_id"].is_unique and (sku["pack_size"] > 0).all()
    assert set(sku["gst_rate"]) <= {0, 5, 12, 18, 28}


def test_labels_read_back_ground_truth(data):
    """Every labelled field, read from the clean words, equals the generated value."""
    out, _, sets = data
    checked = 0
    for set_id, s in sets.items():
        for doc in s["docs"]:
            f = _fields(json.loads((out / set_id / f"{doc['stem']}.clean.words.json").read_text(encoding="utf-8")))
            assert f[("document_no", None)] == doc["doc_no"]
            assert f[("supplier_name", None)] == doc["supplier"]["name"]
            if doc["po_reference"]:
                assert f[("po_reference", None)] == doc["po_reference"]
            for i, line in enumerate(doc["lines"]):
                assert f[("item_name", i)] == line["item_name"]
                assert f[("quantity", i)] == str(int(line["qty"]))
                if doc["show_prices"]:
                    assert f[("rate", i)] == money(line["rate"])
                    assert f[("line_total", i)] == money(line["line_total"])
                    assert f[("gst_rate", i)] == f"{line['gst_rate']}%"
                checked += 1
            if doc["show_prices"]:
                assert f[("grand_total", None)] == money(doc["totals"]["grand_total"])
                assert f[("subtotal", None)] == money(doc["totals"]["subtotal"])
    assert checked > 30


def test_boxes_follow_pixels_in_every_variant(data):
    """Each labelled box contains ink (dark pixels) in clean, skewed and noisy images."""
    out, _, sets = data
    for set_id in list(sets)[:3]:
        doc = sets[set_id]["docs"][-1]
        for variant in ("clean", "skewed", "noisy"):
            meta = json.loads((out / set_id / f"{doc['stem']}.{variant}.words.json").read_text(encoding="utf-8"))
            img = np.array(Image.open(out / set_id / meta["image"]).convert("L"))
            tagged = [w for w in meta["words"] if w["label"] != "O"]
            assert tagged
            empty = 0
            for w in tagged:
                x0, y0, x1, y1 = (int(round(v)) for v in w["box"])
                assert -3 <= x0 < x1 <= meta["width"] + 3 and -3 <= y0 < y1 <= meta["height"] + 3
                crop = img[max(y0, 0):y1, max(x0, 0):x1]
                empty += crop.size == 0 or crop.min() > 140
            assert empty / len(tagged) < 0.02, f"{variant}: {empty}/{len(tagged)} boxes have no ink"


def test_skewed_variant_actually_skewed(data):
    out, _, sets = data
    set_id = next(iter(sets))
    stem = sets[set_id]["docs"][0]["stem"]
    meta = json.loads((out / set_id / f"{stem}.skewed.words.json").read_text(encoding="utf-8"))
    assert 1.5 <= abs(meta["skew_angle"]) <= 5.0


def test_template_holdout(data):
    _, manifest, _ = data
    assert {m["template"] for m in manifest if m["split"] == "test_unseen"} <= {4, 5}
    assert {m["template"] for m in manifest if m["split"] != "test_unseen"} <= {1, 2, 3}
    assert {m["split"] for m in manifest} == {"train", "test_seen", "test_unseen"}


def test_documents_internally_consistent(data):
    _, _, sets = data
    for s in sets.values():
        for doc in s["docs"]:
            if not doc["show_prices"]:
                continue
            t = doc["totals"]
            assert t["subtotal"] == pytest.approx(sum(l["line_total"] for l in doc["lines"]), abs=0.01)
            assert (t["igst"] > 0) != (t["cgst"] > 0) or t["igst"] == t["cgst"] == 0


def test_discrepancy_truth_matches_documents(data):
    _, _, sets = data
    seen = set()
    for s in sets.values():
        docs = {d["doc_no"]: d for d in s["docs"]}
        grn = next(d for d in s["docs"] if d["doc_type"] == "GRN")
        grn_skus = {l["sku_id"] for l in grn["lines"]}
        for d in s["discrepancies"]:
            seen.add(d["type"])
            inv = docs[d["invoice_no"]]
            if d["sku_id"]:
                line = next(l for l in inv["lines"] if l["sku_id"] == d["sku_id"])
            if d["type"] == "BILLED_NOT_RECEIVED":
                assert d["sku_id"] not in grn_skus and line["qty"] == d["actual"]
            elif d["type"] == "PRICE_MISMATCH":
                assert line["rate"] == d["actual"]
                assert d["rupee_impact"] == pytest.approx((d["actual"] - d["expected"]) * line["qty"], abs=0.02)
            elif d["type"] == "QTY_EXCESS":
                assert line["qty"] == d["actual"] and d["actual"] > d["expected"]
            elif d["type"] == "GST_RATE_WRONG":
                assert line["gst_rate"] == d["actual"] != d["expected"]
            elif d["type"] == "TOTAL_MISMATCH":
                assert inv["totals"]["grand_total"] == d["actual"]
    assert seen, "10 sets should contain at least one injected discrepancy"
