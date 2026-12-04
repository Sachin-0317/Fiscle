"""Arithmetic rules for an invoice: each line total, the subtotal and the grand total.

Differences up to `tolerances.rounding_rupees` are rounding (e.g. a total rounded to the nearest rupee),
anything larger is reported.
"""
from __future__ import annotations

from fiscle.rules.common import Finding, inr


def check_totals(inv: list[dict], tol: float) -> list[Finding]:
    out: list[Finding] = []
    for d in inv:
        no = d.get("document_no")
        known: list[float] = []
        for i, line in enumerate(d["lines"], 1):
            q, r, t = line.get("quantity"), line.get("rate"), line.get("line_total")
            if t is not None:
                known.append(t)
            if None in (q, r, t):
                continue
            expected = round(q * r, 2)
            if abs(t - expected) > tol:
                out.append(Finding("LINE_TOTAL_MISMATCH", line.get("sku_id"), i, no, expected, t, round(t - expected, 2),
                                   f"Line {i}: {q:g} x {inr(r)} = {inr(expected)} but the line total shows {inr(t)}."))
        sub, grand = d.get("subtotal"), d.get("grand_total")
        if sub is not None and known and len(known) == len(d["lines"]) and abs(sub - sum(known)) > tol:
            out.append(Finding("SUBTOTAL_MISMATCH", None, None, no, round(sum(known), 2), sub, round(sub - sum(known), 2),
                               f"The line totals add up to {inr(sum(known))} but the subtotal shows {inr(sub)}."))
        if sub is not None and grand is not None:
            tax = sum(d.get(k) or 0.0 for k in ("cgst", "sgst", "igst"))
            expected = round(sub + tax, 2)
            if abs(grand - expected) > tol:
                out.append(Finding("TOTAL_MISMATCH", None, None, no, expected, grand, round(grand - expected, 2),
                                   f"Subtotal {inr(sub)} plus tax {inr(tax)} is {inr(expected)} but the grand total "
                                   f"shows {inr(grand)}: a difference of {inr(abs(grand - expected))}."))
    return out
