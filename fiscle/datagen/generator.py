"""Generate one PO / GRN / INVOICE document set with injected discrepancies.

All amounts are pre-computed here so the ground truth is exact. Rupee impacts
are pre-tax (line quantity x rate) unless the type says otherwise.
"""
from __future__ import annotations

import random
import string
from datetime import date, timedelta

import pandas as pd
from faker import Faker

from fiscle.datagen.sku import name_variant

BUYER_STATE = ("Tamil Nadu", "33")
STATES = [("Tamil Nadu", "33"), ("Karnataka", "29"), ("Maharashtra", "27"), ("Kerala", "32"),
          ("Gujarat", "24"), ("Delhi", "07"), ("Telangana", "36"), ("West Bengal", "19")]
SLABS = [0, 5, 12, 18, 28]
DISCREPANCY_TYPES = ["QTY_EXCESS", "BILLED_NOT_RECEIVED", "PRICE_MISMATCH",
                     "GST_RATE_WRONG", "GST_TYPE_WRONG", "TOTAL_MISMATCH"]


def _gstin(rng: random.Random, state_code: str) -> str:
    pan = "".join(rng.choices(string.ascii_uppercase, k=5)) + "".join(rng.choices(string.digits, k=4)) \
        + rng.choice(string.ascii_uppercase)
    return f"{state_code}{pan}1Z{rng.choice(string.ascii_uppercase + string.digits)}"


def make_party(fake: Faker, rng: random.Random, state: tuple[str, str]) -> dict:
    return {"name": fake.company(), "gstin": _gstin(rng, state[1]), "state": state[0],
            "city": fake.city(), "address": fake.street_address()}


def make_suppliers(n: int, seed: int) -> list[dict]:
    """Fixed supplier pool; each has its own propensity to make billing mistakes."""
    rng, fake = random.Random(seed), Faker("en_IN")
    Faker.seed(seed)
    out = []
    for i in range(n):
        state = BUYER_STATE if i % 2 == 0 else rng.choice(STATES[1:])
        sup = make_party(fake, rng, state)
        sup["error_rate"] = round(rng.uniform(0.15, 0.75), 2)
        out.append(sup)
    return out


def _r2(x: float) -> float:
    return round(x + 1e-9, 2)


def _totals(lines: list[dict], intra: bool, gstr_override: str | None = None) -> dict:
    subtotal = _r2(sum(l["line_total"] for l in lines))
    tax = _r2(sum(l["line_total"] * l["gst_rate"] / 100 for l in lines))
    use_intra = intra if gstr_override is None else gstr_override == "intra"
    cgst = sgst = igst = 0.0
    if use_intra:
        cgst = sgst = _r2(tax / 2)
    else:
        igst = tax
    return {"subtotal": subtotal, "cgst": cgst, "sgst": sgst, "igst": igst,
            "grand_total": _r2(subtotal + cgst + sgst + igst)}


def _doc(doc_type: str, doc_no: str, po_ref: str, when: date, sup: dict, buyer: dict, intra: bool,
         lines: list[dict], template: int, date_style: int, with_prices: bool,
         type_override: str | None = None) -> dict:
    totals = _totals(lines, intra, type_override) if with_prices else {}
    return {"doc_type": doc_type, "doc_no": doc_no, "po_reference": po_ref, "date": when.isoformat(),
            "date_style": date_style, "supplier": sup, "buyer": buyer, "intra_state": intra,
            "template": template, "show_prices": with_prices, "lines": lines, "totals": totals}


def make_set(set_id: int, template: int, split: str, skus: pd.DataFrame, suppliers: list[dict],
             buyer: dict, rng: random.Random) -> dict:
    sup = rng.choice(suppliers)
    intra = sup["state"] == buyer["state"]
    year_tag = 2026
    base_date = date(2025, 12, 1) + timedelta(days=rng.randint(0, 360))
    date_style = rng.randint(0, 2)
    n_lines = rng.randint(3, 8)
    chosen = skus.sample(n=n_lines, random_state=rng.randint(0, 10**6))

    # ---- PO: what was ordered, at the agreed rate ----
    plan = []
    for _, sku in chosen.iterrows():
        unit = "case" if rng.random() < 0.4 else "piece"
        qty = rng.randint(2, 30) if unit == "case" else rng.randint(12, 400)
        rate_piece = _r2(sku["base_price"] * rng.uniform(0.92, 1.0))
        rate = _r2(rate_piece * sku["pack_size"]) if unit == "case" else rate_piece
        plan.append({"sku": sku, "unit": unit, "qty": qty, "rate": rate, "pack": int(sku["pack_size"]),
                     "gst": int(sku["gst_rate"])})

    def line(p: dict, qty: float, rate: float, gst: int, unit: str, rng_: random.Random) -> dict:
        return {"sku_id": p["sku"]["sku_id"], "item_name": name_variant(p["sku"], rng_), "qty": qty,
                "unit": unit, "rate": rate, "line_total": _r2(qty * rate), "gst_rate": gst,
                "hsn": str(p["sku"]["hsn"])}

    po_no = f"PO-{year_tag}-{rng.randint(1000, 9999)}"
    po = _doc("PO", po_no, "", base_date, sup, buyer, intra,
              [line(p, p["qty"], p["rate"], p["gst"], p["unit"], rng) for p in plan], template, date_style, True)

    # ---- GRN: what actually arrived (partial shipments, undelivered lines) ----
    received = {}
    for i, p in enumerate(plan):
        r = rng.random()
        received[i] = 0 if r < 0.08 else p["qty"] if r < 0.65 else max(1, int(p["qty"] * rng.uniform(0.5, 0.95)))
    if not any(received.values()):
        received[0] = plan[0]["qty"]

    # ---- discrepancy injection (decided before building GRN/invoice) ----
    injections: dict[int, str] = {}
    doc_level: list[str] = []
    if rng.random() < sup["error_rate"]:
        for _ in range(rng.randint(1, 3)):
            kind = rng.choice(DISCREPANCY_TYPES)
            if kind in ("GST_TYPE_WRONG", "TOTAL_MISMATCH"):
                if kind not in doc_level:
                    doc_level.append(kind)
            else:
                free = [i for i in range(len(plan)) if i not in injections]
                if free:
                    injections[rng.choice(free)] = kind
    for i, kind in list(injections.items()):
        if kind == "BILLED_NOT_RECEIVED":
            if sum(1 for j, q in received.items() if q and j != i) == 0:
                injections[i] = "QTY_EXCESS"   # keep at least one delivered line
            else:
                received[i] = 0
        elif kind == "QTY_EXCESS" and received[i] == 0:
            injections.pop(i)

    grn_lines = [line(p, received[i], 0.0, p["gst"], p["unit"], rng) for i, p in enumerate(plan) if received[i]]
    grn_dt = base_date + timedelta(days=rng.randint(2, 9))
    grn = _doc("GRN", f"GRN/{year_tag}/{rng.randint(1000, 9999)}", po_no, grn_dt, sup, buyer, intra,
               grn_lines, template, date_style, False)

    # ---- INVOICE(s): what was billed ----
    discrepancies, inv_lines = [], []
    for i, p in enumerate(plan):
        kind = injections.get(i)
        if not received[i] and kind != "BILLED_NOT_RECEIVED":
            continue                                     # not delivered, not billed
        qty, rate, gst, unit = received[i], p["rate"], p["gst"], p["unit"]
        if unit == "case" and rng.random() < 0.2:        # supplier bills in pieces
            qty, rate, unit = qty * p["pack"], _r2(rate / p["pack"]), "piece"
        base = {"type": kind, "sku_id": p["sku"]["sku_id"], "po_unit": p["unit"]}
        if kind == "QTY_EXCESS":
            extra = max(1, int(qty * rng.uniform(0.05, 0.2)))
            discrepancies.append({**base, "expected": qty, "actual": qty + extra, "unit": unit,
                                  "rupee_impact": _r2(extra * rate)})
            qty += extra
        elif kind == "BILLED_NOT_RECEIVED":
            qty = p["qty"] * (p["pack"] if unit == "piece" and p["unit"] == "case" else 1)
            discrepancies.append({**base, "expected": 0, "actual": qty, "unit": unit,
                                  "rupee_impact": _r2(qty * rate)})
        elif kind == "PRICE_MISMATCH":
            new = _r2(rate * rng.uniform(1.05, 1.15))
            discrepancies.append({**base, "expected": rate, "actual": new, "unit": unit,
                                  "rupee_impact": _r2((new - rate) * qty)})
            rate = new
        elif kind == "GST_RATE_WRONG":
            wrong = rng.choice([s for s in SLABS if s != gst])
            discrepancies.append({**base, "expected": gst, "actual": wrong, "unit": unit,
                                  "rupee_impact": _r2(qty * rate * (wrong - gst) / 100)})
            gst = wrong
        inv_lines.append(line(p, qty, rate, gst, unit, rng))

    groups = [inv_lines]
    if len(inv_lines) >= 4 and rng.random() < 0.15:      # one PO billed on two invoices
        half = len(inv_lines) // 2
        groups = [inv_lines[:half], inv_lines[half:]]
    invoices = []
    for k, grp in enumerate(groups):
        type_override = None
        if "GST_TYPE_WRONG" in doc_level and k == 0 and any(l["gst_rate"] > 0 for l in grp):
            type_override = "inter" if intra else "intra"
            discrepancies.append({"type": "GST_TYPE_WRONG", "sku_id": None,
                                  "expected": "CGST+SGST" if intra else "IGST",
                                  "actual": "IGST" if intra else "CGST+SGST", "rupee_impact": 0.0})
        inv = _doc("INVOICE", f"INV-{rng.randint(10000, 99999)}", po_no,
                   grn_dt + timedelta(days=rng.randint(0, 5)), sup, buyer, intra, grp, template,
                   date_style, True, type_override)
        t = inv["totals"]
        if "TOTAL_MISMATCH" in doc_level and k == 0:
            off = float(rng.randint(50, 500))
            discrepancies.append({"type": "TOTAL_MISMATCH", "sku_id": None, "expected": t["grand_total"],
                                  "actual": _r2(t["grand_total"] + off), "rupee_impact": off})
            t["grand_total"] = _r2(t["grand_total"] + off)
        elif rng.random() < 0.3:                          # legitimate rounding to the rupee, not an error
            t["grand_total"] = float(round(t["grand_total"]))
            inv["rounded_total"] = True
        invoices.append(inv)

    for d in discrepancies:                               # tag with the invoice that carries it
        d["invoice_no"] = next((inv["doc_no"] for inv in invoices
                                if d["sku_id"] is None or any(l["sku_id"] == d["sku_id"] for l in inv["lines"])),
                               invoices[0]["doc_no"])
    return {"set_id": f"set_{set_id:04d}", "template": template, "split": split, "supplier": sup["name"],
            "docs": [po, grn, *invoices], "discrepancies": discrepancies}
