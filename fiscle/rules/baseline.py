"""Naive reconciler used by baseline systems A and B.

It compares raw numbers and does NOT convert units (case vs piece): when two documents use
different units for a SKU, the check is skipped. The full rule engine (Stage 5) replaces this
with unit conversion, tolerances, severity and partial-shipment logic.
"""
from __future__ import annotations

from collections import defaultdict


def _state(gstin: str) -> str:
    return gstin[:2]


def reconcile(docs: list[dict], master_gst: dict[str, int], tol: dict) -> list[dict]:
    """docs: parsed documents whose lines carry a `sku_id` (or None). Returns findings."""
    by_type = defaultdict(list)
    for d in docs:
        by_type[d["doc_type"]].append(d)
    findings: list[dict] = []

    def add(kind: str, sku: str | None, expected, actual, impact: float) -> None:
        if not any(f["type"] == kind and f["sku_id"] == sku for f in findings):
            findings.append({"type": kind, "sku_id": sku, "expected": expected, "actual": actual,
                             "rupee_impact": round(impact, 2)})

    grn: dict[str, dict] = {}
    for d in by_type["GRN"]:
        for l in d["lines"]:
            if l.get("sku_id"):
                grn.setdefault(l["sku_id"], {"qty": 0, "unit": l.get("unit")})["qty"] += l["quantity"]
    po = {}
    for d in by_type["PO"]:
        for l in d["lines"]:
            if l.get("sku_id"):
                po[l["sku_id"]] = l
    for inv in by_type["INVOICE"]:
        for l in inv["lines"]:
            sku = l.get("sku_id")
            if not sku:
                continue
            g = grn.get(sku)
            rate = l.get("rate") or 0.0
            if by_type["GRN"] and (g is None or g["qty"] == 0):
                add("BILLED_NOT_RECEIVED", sku, 0, l["quantity"], l["quantity"] * rate)
            elif g and g["unit"] == l.get("unit") and l["quantity"] > g["qty"]:
                add("QTY_EXCESS", sku, g["qty"], l["quantity"], (l["quantity"] - g["qty"]) * rate)
            p = po.get(sku)
            if p and p.get("rate") and l.get("rate") and p.get("unit") == l.get("unit"):
                if abs(l["rate"] - p["rate"]) / p["rate"] * 100 > tol["price_pct"]:
                    add("PRICE_MISMATCH", sku, p["rate"], l["rate"], (l["rate"] - p["rate"]) * l["quantity"])
            expected = master_gst.get(sku)
            if expected is not None and l.get("gst_rate") is not None and l["gst_rate"] != expected:
                add("GST_RATE_WRONG", sku, expected, l["gst_rate"], (l.get("line_total") or 0) * (l["gst_rate"] - expected) / 100)
        gstins = inv.get("gstins", [])
        igst, cgst = inv.get("igst") or 0, (inv.get("cgst") or 0) + (inv.get("sgst") or 0)
        if len(gstins) >= 2 and (igst or cgst):
            intra = _state(gstins[0]) == _state(gstins[1])
            if (intra and igst) or (not intra and cgst):
                add("GST_TYPE_WRONG", None, "CGST+SGST" if intra else "IGST", "IGST" if intra else "CGST+SGST", 0.0)
        parts = [inv.get(k) for k in ("subtotal", "cgst", "sgst", "igst")]
        if inv.get("grand_total") is not None and inv.get("subtotal") is not None:
            expected_total = sum(p or 0 for p in parts)
            if abs(inv["grand_total"] - expected_total) > tol["rounding_rupees"]:
                add("TOTAL_MISMATCH", None, round(expected_total, 2), inv["grand_total"],
                    abs(inv["grand_total"] - expected_total))
    return findings
