"""Price rule: invoice rate vs the rate agreed on the PO, compared per piece.

Rates are converted to a per-piece basis first (a case price of 240 for 24 pieces is 10 per piece), and
a difference up to `tolerances.price_pct` percent is treated as rounding, not a discrepancy.
"""
from __future__ import annotations

from fiscle.rules.common import Finding, Master, inr, line_pieces, line_rate_pp


def check_prices(po: list[dict], inv: list[dict], master: Master, price_pct: float) -> list[Finding]:
    agreed: dict[str, float] = {}
    for d in po:
        for line in d["lines"]:
            rate = line_rate_pp(line, master)
            if rate:
                agreed.setdefault(line["sku_id"], rate)
    out: list[Finding] = []
    for d in inv:
        for i, line in enumerate(d["lines"], 1):
            sku, rate = line.get("sku_id"), line_rate_pp(line, master)
            if sku not in agreed or rate is None:
                continue
            diff_pct = (rate - agreed[sku]) / agreed[sku] * 100
            if abs(diff_pct) <= price_pct:
                continue
            pieces = line_pieces(line, master) or 0.0
            impact = round((rate - agreed[sku]) * pieces, 2)
            verb = "overbilled" if impact > 0 else "underbilled"
            out.append(Finding("PRICE_MISMATCH", sku, i, d.get("document_no"), round(agreed[sku], 4), round(rate, 4),
                               impact, f"{master.name(sku)} billed at {inr(rate)} per piece but the PO agreed "
                                       f"{inr(agreed[sku])}: {abs(diff_pct):.1f}% {'above' if impact > 0 else 'below'} the "
                                       f"agreed rate, {verb} by {inr(abs(impact))} before tax.", unit="piece"))
    return out
