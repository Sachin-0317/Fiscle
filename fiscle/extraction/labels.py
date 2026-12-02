"""BIO label sets for LayoutLMv3 token classification.

"small" is the 8-field starter set; "full" is every field of the locked schema.
"""
from __future__ import annotations

from fiscle.config import all_fields

SMALL_FIELDS = ["supplier_name", "document_no", "date", "item_name", "quantity", "rate", "line_total", "grand_total"]
LABEL_SETS = ("small", "full")


def fields_for(label_set: str) -> list[str]:
    if label_set == "small":
        return list(SMALL_FIELDS)
    if label_set == "full":
        return all_fields()
    raise ValueError(f"label_set must be one of {LABEL_SETS}, got {label_set!r}")


def label_list(label_set: str) -> list[str]:
    """['O', 'B-SUPPLIER_NAME', 'I-SUPPLIER_NAME', ...] in a stable order."""
    return ["O"] + [f"{p}-{f.upper()}" for f in fields_for(label_set) for p in ("B", "I")]


def restrict(label: str, label_set: str) -> str:
    """Map a Stage 1 label to the chosen label set (fields outside it become 'O')."""
    return label if label in label_list(label_set) else "O"
