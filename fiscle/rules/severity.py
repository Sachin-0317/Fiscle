"""Rule-based severity tags (a learned classifier is the first thing cut if time runs short).

Base severity comes from the finding type: money billed for goods not received is HIGH, other billing
errors MEDIUM, informational notes INFO. The rupee impact then adjusts it: an impact at or above
`severity.high_rupees` is always HIGH, and a MEDIUM finding with a small non-zero impact below
`severity.low_rupees` becomes LOW.
"""
from __future__ import annotations

from fiscle.rules.common import Finding

BASE = {"BILLED_NOT_RECEIVED": "high", "QTY_EXCESS": "high",
        "PRICE_MISMATCH": "medium", "GST_RATE_WRONG": "medium", "GST_TYPE_WRONG": "medium",
        "TOTAL_MISMATCH": "medium", "SUBTOTAL_MISMATCH": "medium", "LINE_TOTAL_MISMATCH": "medium",
        "TAX_ARITHMETIC_MISMATCH": "medium",
        "PARTIAL_SHIPMENT": "info", "OVER_DELIVERY": "info", "NO_GRN": "info", "UNVERIFIED_LINE": "info",
        "AMOUNT_REPAIRED": "info", "IMPLAUSIBLE_AMOUNT": "info"}


def severity_of(kind: str, impact: float, cfg: dict) -> str:
    base = BASE.get(kind, "medium")
    if base == "info":
        return "info"
    if abs(impact) >= cfg["high_rupees"]:
        return "high"
    if base == "medium" and 0 < abs(impact) < cfg["low_rupees"]:
        return "low"
    return base


def tag(findings: list[Finding], cfg: dict) -> list[Finding]:
    for f in findings:
        f.severity = severity_of(f.type, f.rupee_impact, cfg)
    return findings
