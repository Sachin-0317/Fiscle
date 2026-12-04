"""Quantity rules: PO vs GRN vs invoice(s), in pieces so cases and pieces compare correctly.

Partial shipments are not errors: receiving less than ordered only matters if the supplier bills for
more than was received. All invoices of the PO are summed before comparing with the GRN(s).
"""
from __future__ import annotations

from fiscle.rules.common import Finding, Master, inr, num, pieces_by_sku


def check_quantities(po: list[dict], grn: list[dict], inv: list[dict], master: Master, tol_pieces: float) -> list[Finding]:
    out: list[Finding] = []
    ordered, received, billed = (pieces_by_sku(d, master) for d in (po, grn, inv))
    if not grn:
        if inv:
            out.append(Finding("NO_GRN", None, None, None, "a goods receipt note", "none provided", 0.0,
                               "No goods receipt note was provided, so billed quantities cannot be checked "
                               "against what was actually received."))
        return out

    for sku, b in billed.items():
        got = received.get(sku, {"pieces": 0.0})["pieces"]
        rate = b["rate_pp"] or 0.0
        name = master.name(sku)
        if b["pieces"] <= got + tol_pieces:
            continue
        if got == 0:
            out.append(Finding("BILLED_NOT_RECEIVED", sku, b["line"], b["doc_no"], 0, num(b["pieces"]),
                               round(b["pieces"] * rate, 2),
                               f"{num(b['pieces'])} units of {name} billed but not received: the item is not on any goods "
                               f"receipt note. Overbilled {inr(b['pieces'] * rate)} before tax.", unit="piece"))
        else:
            extra = b["pieces"] - got
            out.append(Finding("QTY_EXCESS", sku, b["line"], b["doc_no"], num(got), num(b["pieces"]),
                               round(extra * rate, 2),
                               f"{num(extra)} units of {name} billed but not received: invoiced {num(b['pieces'])}, "
                               f"received {num(got)}. Overbilled {inr(extra * rate)} before tax.", unit="piece"))

    for sku, o in ordered.items():
        got = received.get(sku, {"pieces": 0.0})["pieces"]
        name = master.name(sku)
        if got < o["pieces"] - tol_pieces:
            out.append(Finding("PARTIAL_SHIPMENT", sku, o["line"], o["doc_no"], num(o["pieces"]), num(got), 0.0,
                               f"Partial shipment of {name}: ordered {num(o['pieces'])}, received {num(got)}. "
                               f"Not an error unless the supplier bills for the missing {num(o['pieces'] - got)}.",
                               unit="piece"))
        elif got > o["pieces"] + tol_pieces:
            out.append(Finding("OVER_DELIVERY", sku, o["line"], o["doc_no"], num(o["pieces"]), num(got), 0.0,
                               f"{name}: received {num(got)} but only {num(o['pieces'])} were ordered.", unit="piece"))
    return out
