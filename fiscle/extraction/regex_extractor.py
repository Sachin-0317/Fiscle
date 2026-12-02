"""Baseline extractor: OCR words -> structured document, using regex and table-header keywords only.

Honesty note: the header keyword list below was written from templates 1-3 only, so
templates 4-5 ("Particulars", "Amt", reordered columns) are genuinely unseen. The value
patterns (PO-2026-1234, INV-12345, ...) are those of the synthetic dataset.
"""
from __future__ import annotations

import re
from statistics import median

from fiscle.extraction.normalize import norm_unit, parse_date, parse_gst, parse_int, parse_money

_ROLES = {"#": "no", "sr": "no", "item": "item", "description": "item", "product": "item",
          "qty": "qty", "quantity": "qty", "unit": "unit", "uom": "unit", "rate": "rate", "price": "rate",
          "gst": "gst", "gst%": "gst", "tax": "gst", "amount": "amount", "total": "amount", "value": "amount"}
_DEFAULT_ROLES = {6: ["item", "qty", "unit", "rate", "gst", "amount"], 3: ["item", "qty", "unit"]}
_TITLE = re.compile(r"PURCHASE ORDER|GOODS RECEIPT NOTE|TAX INVOICE", re.I)
_DOC_NO = {"PO": r"PO-\d{4}-\d{4}", "GRN": r"GRN/\d{4}/\d{4}", "INVOICE": r"INV-\d{5}"}
_GSTIN = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z]1Z[A-Z0-9]\b")
_CURRENCY = re.compile(r"^[₹]+$|^(rs|inr)\.?$", re.I)


def group_lines(words: list[dict]) -> list[list[dict]]:
    """Cluster words into text lines by vertical centre; each line sorted left to right."""
    if not words:
        return []
    h = median(w["box"][3] - w["box"][1] for w in words)
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["box"][1] + w["box"][3]) / 2):
        yc = (w["box"][1] + w["box"][3]) / 2
        if lines and abs(yc - sum((x["box"][1] + x["box"][3]) / 2 for x in lines[-1]) / len(lines[-1])) < 0.6 * h:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w["box"][0]) for line in lines]


def _header_roles(line: list[dict]) -> list[str] | None:
    roles = [_ROLES.get(w["text"].casefold().strip(":"), "?") for w in line]
    if sum(r != "?" for r in roles) < 3 or "qty" not in roles:
        return None
    collapsed = [r for i, r in enumerate(roles) if i == 0 or r != roles[i - 1]]
    if "?" in collapsed:                      # unknown header word: fall back to the common column order
        collapsed = _DEFAULT_ROLES.get(len(collapsed))
    return collapsed if collapsed and "item" in collapsed else None   # rows cannot be parsed without an item column


def _parse_row(tokens: list[str], roles: list[str]) -> dict | None:
    lead = roles.index("item")
    trail = len(roles) - lead - 1
    if len(tokens) < lead + trail + 1:
        return None
    cells = dict(zip(roles[lead + 1:], tokens[len(tokens) - trail:])) if trail else {}
    row = {"item_name": " ".join(tokens[lead:len(tokens) - trail]),
           "quantity": parse_int(cells["qty"]) if "qty" in cells else None,
           "unit": norm_unit(cells["unit"]) if "unit" in cells else None,
           "rate": parse_money(cells["rate"]) if "rate" in cells else None,
           "line_total": parse_money(cells["amount"]) if "amount" in cells else None,
           "gst_rate": parse_gst(cells["gst"]) if "gst" in cells else None}
    if row["quantity"] is None or ("amount" in cells and row["line_total"] is None):
        return None
    return row


def extract(words: list[dict]) -> dict:
    """Parse OCR words into {header fields, lines, totals, gstins}."""
    lines = group_lines(words)
    texts = [" ".join(w["text"] for w in line) for line in lines]
    blob = "\n".join(texts)
    upper = blob.upper()
    doc_type = "PO" if "PURCHASE ORDER" in upper else "GRN" if "GOODS RECEIPT" in upper else \
        "INVOICE" if "INVOICE" in upper else None

    supplier = None
    if lines:
        first = []
        for w in lines[0]:
            if _TITLE.search(w["text"]) or w["text"].upper() in ("TAX", "PURCHASE", "GOODS"):
                break
            first.append(w["text"])
        supplier = " ".join(first) or None

    doc_no = po_ref = None
    if doc_type:
        m = re.search(_DOC_NO[doc_type], blob)
        doc_no = m.group() if m else None
        if doc_type != "PO" and (m := re.search(_DOC_NO["PO"], blob)):
            po_ref = m.group()

    out = {"doc_type": doc_type, "supplier_name": supplier, "document_no": doc_no, "po_reference": po_ref,
           "date": parse_date(blob), "gstins": _GSTIN.findall(blob), "lines": []}
    for key, pat in (("subtotal", r"Sub\s*Total"), ("cgst", "CGST"), ("sgst", "SGST"), ("igst", "IGST"),
                     ("grand_total", r"Grand\s*Total")):
        m = re.search(rf"{pat}\D{{0,8}}(\d[\d,]*\.\d{{2}})", blob, re.I)
        out[key] = parse_money(m.group(1)) if m else None

    header = next(((i, r) for i, line in enumerate(lines) if (r := _header_roles(line))), None)
    if header:
        h_idx, roles = header
        left = min(w["box"][0] for w in lines[h_idx]) - 8   # drops side panels (e.g. totals left of the table)
        for line in lines[h_idx + 1:]:
            tokens = [re.sub(r"^[₹]+", "", w["text"]) for w in line if w["box"][0] >= left and not _CURRENCY.match(w["text"])]
            if row := _parse_row([t for t in tokens if t], roles):
                out["lines"].append(row)
    return out
