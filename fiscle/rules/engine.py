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
from fiscle.rules.repair import repair_documents
from fiscle.rules.severity import tag
from fiscle.rules.totals import check_totals

_RANK = {"high": 0, "medium": 1, "low": 2, "info": 3}


def reconcile(docs: list[dict], master: pd.DataFrame, cfg: dict | None = None) -> list[Finding]:
    """Return all findings, most severe first. `cfg` defaults to configs/settings.yaml."""
    cfg = cfg or load_settings()
    tol, m = cfg["tolerances"], Master(master)
    by_type = {t: [d for d in docs if d.get("doc_type") == t] for t in ("PO", "GRN", "INVOICE")}
    po, grn, inv = by_type["PO"], by_type["GRN"], by_type["INVOICE"]

    findings: list[Finding] = repair_documents(po + inv, tol["rounding_rupees"])   # fixes misread amounts in place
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
    findings = _demote_inconsistent_lines(findings)
    findings = _flag_implausible(findings, {**PLAUSIBILITY_DEFAULTS, **(cfg.get("plausibility") or {})})
    tag(findings, cfg["severity"])
    return sorted(findings, key=lambda f: (_RANK[f.severity], -abs(f.rupee_impact)))


PLAUSIBILITY_DEFAULTS = {"max_arithmetic_error_pct": 50.0, "max_price_deviation_pct": 100.0}
_ARITHMETIC = {"LINE_TOTAL_MISMATCH", "SUBTOTAL_MISMATCH", "TOTAL_MISMATCH", "TAX_ARITHMETIC_MISMATCH"}


def _flag_implausible(findings: list[Finding], limits: dict) -> list[Finding]:
    """An error far larger than any real billing slip is more likely a misread number than a discrepancy.
    Arithmetic errors above `max_arithmetic_error_pct` of the expected amount, and price deviations above
    `max_price_deviation_pct` of the agreed rate, become an INFO note asking for a manual check instead of
    a counted discrepancy. This trades recall on genuinely enormous errors for far fewer false alarms."""
    out: list[Finding] = []
    for f in findings:
        pct, limit = None, None
        if isinstance(f.expected, (int, float)) and isinstance(f.actual, (int, float)) and f.expected:
            if f.type in _ARITHMETIC:
                pct, limit = abs(f.actual - f.expected) / abs(f.expected) * 100, limits["max_arithmetic_error_pct"]
            elif f.type == "PRICE_MISMATCH":
                pct, limit = abs(f.actual - f.expected) / abs(f.expected) * 100, limits["max_price_deviation_pct"]
        if pct is not None and pct > limit:
            out.append(Finding("IMPLAUSIBLE_AMOUNT", f.sku_id, f.line, f.doc_no, f.expected, f.actual, 0.0,
                               f"{f.type.replace('_', ' ').lower().capitalize()} of {pct:.0f}% (expected {f.expected:g}, found "
                               f"{f.actual:g}) is far larger than a billing error normally is, so a misread number is "
                               "more likely. It was not counted as a discrepancy; please check the document."))
        else:
            out.append(f)
    return out


# Findings whose amount depends on the line's own quantity or rate.
_LINE_DEPENDENT = {"PRICE_MISMATCH", "QTY_EXCESS", "BILLED_NOT_RECEIVED"}


def _demote_inconsistent_lines(findings: list[Finding]) -> list[Finding]:
    """If a line's quantity x rate disagrees with its own line total, one of the three was probably misread.
    Price and quantity findings on that line are then unreliable (a real discrepancy is internally consistent),
    so they are replaced by one note asking for a manual check. The line-total finding itself is kept."""
    bad = {(f.doc_no, f.line) for f in findings if f.type == "LINE_TOTAL_MISMATCH" and f.line}
    kept: list[Finding] = []
    held: dict[tuple, list[Finding]] = {}
    for f in findings:
        if f.type in _LINE_DEPENDENT and (f.doc_no, f.line) in bad:
            held.setdefault((f.doc_no, f.line), []).append(f)
        else:
            kept.append(f)
    for (doc_no, line), fs in held.items():
        kinds = ", ".join(sorted({f.type.replace("_", " ").lower() for f in fs}))
        kept.append(Finding("UNVERIFIED_LINE", fs[0].sku_id, line, doc_no, "quantity x rate = line total",
                            "they disagree", 0.0,
                            f"Line {line}: quantity, rate and line total do not agree with each other, so one of them was "
                            f"probably misread. The {kinds} finding(s) for this line were not reported; please check the "
                            "document."))
    return kept
