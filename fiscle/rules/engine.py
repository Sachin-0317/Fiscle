"""Rule engine: reconcile one PO with its GRN(s) and invoice(s).

All documents passed in must belong to the same purchase order (grouping documents by PO reference is the
pipeline's job). Deep learning supplies the extracted fields and SKU matches; everything here is
deterministic arithmetic, GST and tolerance logic.
"""
from __future__ import annotations

import pandas as pd

from fiscle.config import load_settings
from fiscle.rules.common import Finding, Master
from fiscle.rules.gst import check_gst
from fiscle.rules.price import check_prices
from fiscle.rules.quantity import check_quantities
from fiscle.rules.severity import tag
from fiscle.rules.totals import check_totals

_RANK = {"high": 0, "medium": 1, "low": 2, "info": 3}


def reconcile(docs: list[dict], master: pd.DataFrame, cfg: dict | None = None) -> list[Finding]:
    """Return all findings, most severe first. `cfg` defaults to configs/settings.yaml."""
    cfg = cfg or load_settings()
    tol, m = cfg["tolerances"], Master(master)
    by_type = {t: [d for d in docs if d.get("doc_type") == t] for t in ("PO", "GRN", "INVOICE")}
    po, grn, inv = by_type["PO"], by_type["GRN"], by_type["INVOICE"]

    findings: list[Finding] = []
    findings += check_quantities(po, grn, inv, m, tol["quantity_units"])
    findings += check_prices(po, inv, m, tol["price_pct"])
    findings += check_totals(inv, tol["rounding_rupees"])
    findings += check_gst(inv, m, tol["rounding_rupees"], (cfg.get("gst") or {}).get("buyer_state_code"))
    for d in inv:                                # lines we could not verify at all (no SKU match)
        for i, line in enumerate(d["lines"], 1):
            if not m.known(line.get("sku_id")):
                findings.append(Finding("UNVERIFIED_LINE", None, i, d.get("document_no"), "a matched SKU", "no match", 0.0,
                                        f"Line {i} ('{line.get('item_name')}') could not be matched to a known SKU, so it "
                                        "was not checked."))
    tag(findings, cfg["severity"])
    return sorted(findings, key=lambda f: (_RANK[f.severity], -abs(f.rupee_impact)))
