"""Shared types for the rule engine: Finding, SKU master lookup, rupee formatting, line aggregation.

Input documents use the extractor format: {"doc_type", "document_no", "po_reference", "lines": [{"sku_id",
"item_name", "quantity", "unit", "rate", "line_total", "gst_rate"}], "subtotal", "cgst", "sgst", "igst",
"grand_total", "gstins": [supplier, buyer]}. Rupee impacts are pre-tax; positive means the buyer pays more
than they should.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from fiscle.matching.units import rate_per_piece, to_pieces


@dataclass
class Finding:
    type: str
    sku_id: str | None
    line: int | None            # 1-based line number on the document named by doc_no
    doc_no: str | None
    expected: Any
    actual: Any
    rupee_impact: float
    explanation: str
    severity: str = ""          # filled in by severity.tag()
    unit: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class Master:
    """SKU master lookups by sku_id."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._rows = {r["sku_id"]: r for r in df.to_dict("records")}

    def known(self, sku: str | None) -> bool:
        return sku in self._rows

    def pack_size(self, sku: str) -> int:
        return int(self._rows[sku]["pack_size"])

    def gst_rate(self, sku: str) -> int:
        return int(self._rows[sku]["gst_rate"])

    def hsn(self, sku: str) -> str:
        return str(self._rows[sku]["hsn"])

    def name(self, sku: str | None) -> str:
        return str(self._rows[sku]["canonical_name"]) if sku in self._rows else "unknown item"


def inr(x: float) -> str:
    """Rupee amount with Indian digit grouping: 1234567.5 -> '₹12,34,567.50'."""
    sign = "-" if x < 0 else ""
    whole, frac = f"{abs(x):.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    parts: list[str] = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return f"{sign}₹{','.join(parts + [tail])}.{frac}"


def num(x: float) -> str:
    return f"{x:g}"


def line_pieces(line: dict, master: Master) -> float | None:
    """Quantity of a line in pieces; None if the SKU, quantity or unit is unusable."""
    sku, qty, unit = line.get("sku_id"), line.get("quantity"), line.get("unit")
    if not master.known(sku) or qty is None or unit is None:
        return None
    try:
        return to_pieces(qty, unit, master.pack_size(sku))
    except ValueError:
        return None


def line_rate_pp(line: dict, master: Master) -> float | None:
    """Rate per piece of a line; None if it cannot be derived."""
    sku, rate, unit = line.get("sku_id"), line.get("rate"), line.get("unit")
    if not master.known(sku) or not rate or unit is None:
        return None
    try:
        return rate_per_piece(rate, unit, master.pack_size(sku))
    except ValueError:
        return None


def pieces_by_sku(docs: list[dict], master: Master) -> dict[str, dict]:
    """Sum quantity in pieces per SKU across documents; remember the last document/line and rate per piece."""
    out: dict[str, dict] = {}
    for d in docs:
        for i, line in enumerate(d["lines"], 1):
            pcs = line_pieces(line, master)
            if pcs is None:
                continue
            e = out.setdefault(line["sku_id"], {"pieces": 0.0, "doc_no": None, "line": None, "rate_pp": None})
            e["pieces"] += pcs
            e["doc_no"], e["line"] = d.get("document_no"), i
            e["rate_pp"] = line_rate_pp(line, master) or e["rate_pp"]
    return out
