"""Validation-driven repair of one OCR artifact: a stray leading digit on an amount.

Measured on the docTR output: about 5% of money tokens come back with the rupee sign merged into the
number, and when it is read as a digit ("3,021.12" -> "23,021.12") the amount grows tenfold or more and
every rule built on it raises a false, enormous discrepancy.

A number is repaired only if dropping its first digit makes the document's own arithmetic consistent:
quantity x rate = line total, line totals = subtotal, line tax = printed tax, subtotal + tax = grand total.
A genuine billing discrepancy does not become consistent that way, so it is left alone. Every repair is
recorded on the document (`repairs`) and returned as an informational note.
"""
from __future__ import annotations

from fiscle.rules.common import Finding, inr


def strip_leading_digit(value: float) -> float | None:
    """23021.12 -> 3021.12; None if the integer part has a single digit or the result would be zero."""
    whole, frac = f"{value:.2f}".split(".")
    out = float(f"{whole[1:]}.{frac}") if len(whole) > 1 else 0.0
    return out if out > 0 else None


def _fix(d: dict, target: dict, field: str, new: float, line: int | None, notes: list[Finding], why: str) -> None:
    old = target[field]
    target[field] = new
    d.setdefault("repairs", []).append({"field": field, "line": line, "from": old, "to": new})
    where = f"line {line} {field.replace('_', ' ')}" if line else field.replace("_", " ")
    notes.append(Finding("AMOUNT_REPAIRED", None, line, d.get("document_no"), old, new, 0.0,
                         f"The {where} was read as {inr(old)}, which looks like a stray leading digit from the rupee sign. "
                         f"It was corrected to {inr(new)} because {why}."))


def _repair_document(d: dict, tol: float, notes: list[Finding]) -> None:
    ok = lambda a, b: abs(a - b) <= tol
    for i, line in enumerate(d["lines"], 1):
        q, r, t = line.get("quantity"), line.get("rate"), line.get("line_total")
        if None in (q, r, t) or ok(q * r, t):
            continue
        r2, t2 = strip_leading_digit(r), strip_leading_digit(t)
        if r2 is not None and ok(q * r2, t):
            _fix(d, line, "rate", r2, i, notes, "quantity x rate then equals the line total")
        elif t2 is not None and ok(q * r, t2):
            _fix(d, line, "line_total", t2, i, notes, "quantity x rate then equals the line total")

    totals = [l.get("line_total") for l in d["lines"]]
    sub = d.get("subtotal")
    if sub is not None and totals and None not in totals and not ok(sub, sum(totals)):
        s2 = strip_leading_digit(sub)
        if s2 is not None and ok(s2, sum(totals)):
            _fix(d, d, "subtotal", s2, None, notes, "it then equals the sum of the line totals")

    rates = [l.get("gst_rate") for l in d["lines"]]
    tax_fields = [k for k in ("cgst", "sgst", "igst") if d.get(k) is not None]
    if tax_fields and totals and None not in totals and None not in rates:
        expected = sum(t * r / 100 for t, r in zip(totals, rates))
        if not ok(sum(d[k] for k in tax_fields), expected):
            for k in tax_fields:
                k2 = strip_leading_digit(d[k])
                if k2 is not None and ok(sum(d[x] for x in tax_fields if x != k) + k2, expected):
                    _fix(d, d, k, k2, None, notes, "the tax then matches the line totals and their GST rates")
                    break

    grand = d.get("grand_total")
    if grand is not None and d.get("subtotal") is not None:
        expected = d["subtotal"] + sum(d.get(k) or 0.0 for k in ("cgst", "sgst", "igst"))
        g2 = strip_leading_digit(grand)
        if not ok(grand, expected) and g2 is not None and ok(g2, expected):
            _fix(d, d, "grand_total", g2, None, notes, "subtotal plus tax then equals it")


def repair_documents(docs: list[dict], tol: float) -> list[Finding]:
    """Repair priced documents (PO, INVOICE) in place; returns one INFO note per repair."""
    notes: list[Finding] = []
    for d in docs:
        if d.get("doc_type") in ("PO", "INVOICE"):
            _repair_document(d, tol, notes)
    return notes
