"""Turn ground-truth documents (set.json) into the extractor's parsed format with perfect extraction and
perfect SKU matching. Used to test the rule engine in isolation from OCR and extraction errors."""
from __future__ import annotations


def doc_to_parsed(doc: dict) -> dict:
    priced = doc["show_prices"]
    t = doc["totals"] or {}
    printed = ("igst",) if t.get("igst", 0) > 0 else ("cgst", "sgst")      # only the tax rows that are printed
    lines = [{"sku_id": l["sku_id"], "item_name": l["item_name"], "quantity": int(l["qty"]), "unit": l["unit"],
              "rate": l["rate"] if priced else None, "line_total": l["line_total"] if priced else None,
              "gst_rate": l["gst_rate"] if priced else None} for l in doc["lines"]]
    return {"doc_type": doc["doc_type"], "document_no": doc["doc_no"], "po_reference": doc["po_reference"] or None,
            "lines": lines, "subtotal": t.get("subtotal"), "grand_total": t.get("grand_total"),
            **{k: (t.get(k) if k in printed else None) for k in ("cgst", "sgst", "igst")},
            # only the supplier's GSTIN is read from the page: not every template prints the buyer's
            "gstins": [doc["supplier"]["gstin"]]}
