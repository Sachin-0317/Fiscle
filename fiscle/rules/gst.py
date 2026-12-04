"""GST rules for an invoice.

* rate: each line's GST rate must equal the rate for the SKU's HSN code in the SKU master;
* type: supplier and buyer in the same state (first two GSTIN digits) -> CGST + SGST (equal halves),
  different states -> IGST only. The first GSTIN on the document is the supplier's; the buyer's state is the
  configured one (or the second GSTIN when none is configured);
* arithmetic: printed tax must equal the sum of line total x line rate, within the rounding tolerance.
"""
from __future__ import annotations

from fiscle.rules.common import Finding, Master, inr


def check_gst(inv: list[dict], master: Master, tol: float, buyer_state: str | None = None) -> list[Finding]:
    """`buyer_state` is the 2-digit state code of the business running Fiscle (settings `gst.buyer_state_code`).
    If it is not configured, the second GSTIN printed on the invoice is used as the buyer's."""
    out: list[Finding] = []
    for d in inv:
        no = d.get("document_no")
        for i, line in enumerate(d["lines"], 1):
            sku, rate = line.get("sku_id"), line.get("gst_rate")
            if master.known(sku) and rate is not None and rate != master.gst_rate(sku):
                impact = round((line.get("line_total") or 0.0) * (rate - master.gst_rate(sku)) / 100, 2)
                out.append(Finding("GST_RATE_WRONG", sku, i, no, master.gst_rate(sku), rate, impact,
                                   f"{master.name(sku)} (HSN {master.hsn(sku)}) is taxed at {master.gst_rate(sku)}% but "
                                   f"the invoice charges {rate}%: {'over' if impact > 0 else 'under'}charged "
                                   f"{inr(abs(impact))}."))
        cgst, sgst, igst = (d.get(k) or 0.0 for k in ("cgst", "sgst", "igst"))
        gstins = d.get("gstins") or []
        buyer = buyer_state or (gstins[1][:2] if len(gstins) >= 2 else None)
        if gstins and buyer and (cgst or sgst or igst):
            intra = gstins[0][:2] == buyer
            if intra and igst:
                out.append(Finding("GST_TYPE_WRONG", None, None, no, "CGST+SGST", "IGST", 0.0,
                                   "Supplier and buyer are in the same state, so CGST and SGST apply, but the invoice "
                                   "charges IGST."))
            elif not intra and (cgst or sgst):
                out.append(Finding("GST_TYPE_WRONG", None, None, no, "IGST", "CGST+SGST", 0.0,
                                   "Supplier and buyer are in different states, so IGST applies, but the invoice "
                                   "charges CGST and SGST."))
        totals = [l.get("line_total") for l in d["lines"]]
        rates = [l.get("gst_rate") for l in d["lines"]]
        if cgst or sgst or igst:
            if all(t is not None for t in totals) and all(r is not None for r in rates):
                expected = round(sum(t * r / 100 for t, r in zip(totals, rates)), 2)
                printed = round(cgst + sgst + igst, 2)
                if abs(printed - expected) > tol:
                    out.append(Finding("TAX_ARITHMETIC_MISMATCH", None, None, no, expected, printed,
                                       round(printed - expected, 2),
                                       f"Tax from the line totals and their GST rates is {inr(expected)} but the invoice "
                                       f"shows {inr(printed)}."))
            if cgst or sgst:
                if abs(cgst - sgst) > tol:
                    out.append(Finding("TAX_ARITHMETIC_MISMATCH", None, None, no, "CGST = SGST", f"{cgst:g} vs {sgst:g}",
                                       round(abs(cgst - sgst), 2),
                                       f"CGST ({inr(cgst)}) and SGST ({inr(sgst)}) must be equal halves of the tax."))
    return out
