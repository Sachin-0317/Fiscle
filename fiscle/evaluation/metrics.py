"""Evaluation metrics. All counts are micro-averaged: sum TP/FP/FN over sets, then compute the ratio.

Field-level F1 compares multisets of (doc_type, field, value) tuples per set. Line-item values are
not tied to row numbers, so a row the OCR drops costs recall while a misread value costs both
precision and recall. This is lenient about row order and strict about values.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

from fiscle.extraction.normalize import norm_text

_LINE_FIELDS = ["quantity", "unit", "rate", "line_total", "gst_rate"]


def _r(x):
    return None if x is None else round(float(x), 2)


def _doc_tuples(doc_type, header: dict, lines: list[dict], totals: dict) -> Counter:
    c: Counter = Counter()
    for field in ("supplier_name", "document_no", "po_reference", "date"):
        if header.get(field):
            c[(doc_type, field, norm_text(header[field]) if field == "supplier_name" else header[field])] += 1
    for l in lines:
        if l.get("item_name"):
            c[(doc_type, "item_name", norm_text(l["item_name"]))] += 1
        for f in _LINE_FIELDS:
            if l.get(f) is not None:
                c[(doc_type, f, _r(l[f]) if f in ("rate", "line_total") else l[f])] += 1
    for f in ("subtotal", "cgst", "sgst", "igst", "grand_total"):
        if totals.get(f) is not None:
            c[(doc_type, f, _r(totals[f]))] += 1
    return c


def gt_tuples(docs: list[dict]) -> Counter:
    """Ground-truth tuples for every document of a set (what is printed on the page)."""
    c: Counter = Counter()
    for d in docs:
        t = dict(d["totals"])
        if t:                                   # only the tax rows that are printed
            printed = ("igst",) if t["igst"] > 0 else ("cgst", "sgst")
            t = {k: v for k, v in t.items() if k in ("subtotal", "grand_total", *printed)}
        lines = [{**l, "quantity": int(l["qty"]), "rate": l["rate"] if d["show_prices"] else None,
                  "line_total": l["line_total"] if d["show_prices"] else None,
                  "gst_rate": l["gst_rate"] if d["show_prices"] else None} for l in d["lines"]]
        c += _doc_tuples(d["doc_type"], {"supplier_name": d["supplier"]["name"], "document_no": d["doc_no"],
                                         "po_reference": d["po_reference"], "date": d["date"]}, lines, t)
        c[(d["doc_type"], "document_type", d["doc_type"])] += 1
    return c


def pred_tuples(docs: list[dict]) -> Counter:
    c: Counter = Counter()
    for d in docs:
        if not d["doc_type"]:
            continue
        c += _doc_tuples(d["doc_type"], d, d["lines"], d)
        c[(d["doc_type"], "document_type", d["doc_type"])] += 1
    return c


def counts(gt: Counter, pred: Counter) -> dict[str, int]:
    tp = sum((gt & pred).values())
    return {"tp": tp, "fp": sum(pred.values()) - tp, "fn": sum(gt.values()) - tp}


def prf(c: dict[str, int]) -> tuple[float, float, float]:
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def match_counts(gt_docs: list[dict], pred_docs: list[dict]) -> dict[str, int]:
    """End-to-end product matching: align predicted rows to true rows, then check the SKU id.

    Alignment (evaluation only) is a Hungarian assignment on name similarity, quantity equality
    and document type. A true row with no aligned predicted row counts as wrong.
    """
    gt = [(d["doc_type"], l["item_name"], int(l["qty"]), l["sku_id"]) for d in gt_docs for l in d["lines"]]
    pr = [(d["doc_type"], l.get("item_name") or "", l.get("quantity"), l.get("sku_id"))
          for d in pred_docs if d["doc_type"] for l in d["lines"]]
    correct = 0
    if gt and pr:
        cost = np.array([[(100 - fuzz.ratio(g[1].casefold(), p[1].casefold())) / 100
                          + (0 if g[2] == p[2] else 0.5) + (5 if g[0] != p[0] else 0) for p in pr] for g in gt])
        for i, j in zip(*linear_sum_assignment(cost)):
            correct += cost[i, j] < 5 and pr[j][3] == gt[i][3]
    return {"correct": int(correct), "total": len(gt)}


def discrepancy_counts(gt: list[dict], findings: list[dict]) -> dict[str, int]:
    """Match findings to injected discrepancies on (type, sku_id)."""
    return counts(Counter((d["type"], d["sku_id"]) for d in gt), Counter((f["type"], f["sku_id"]) for f in findings))
