"""Canonical SKU master: brands, pack sizes, HSN codes and GST slabs.

HSN/GST values are illustrative for a synthetic dataset, not tax advice.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

# (brand, product, category, hsn, gst_rate, sizes[(label, unit_amount, pack_size, base_price)])
_CATALOG = [
    ("Coca-Cola", "Soft Drink", "Beverages", "2202", 28, [("500ml", 500, 24, 20.0), ("1L", 1000, 12, 38.0), ("2L", 2000, 9, 85.0)]),
    ("Pepsi", "Soft Drink", "Beverages", "2202", 28, [("500ml", 500, 24, 20.0), ("1.25L", 1250, 12, 55.0)]),
    ("Sprite", "Lemon Drink", "Beverages", "2202", 28, [("500ml", 500, 24, 20.0), ("2L", 2000, 9, 85.0)]),
    ("Bisleri", "Mineral Water", "Beverages", "2201", 18, [("500ml", 500, 24, 8.0), ("1L", 1000, 12, 15.0), ("2L", 2000, 9, 28.0)]),
    ("Tropicana", "Mixed Fruit Juice", "Beverages", "2009", 12, [("200ml", 200, 24, 18.0), ("1L", 1000, 12, 110.0)]),
    ("Parle-G", "Glucose Biscuits", "Biscuits", "1905", 18, [("100g", 100, 60, 5.0), ("250g", 250, 24, 22.0)]),
    ("Britannia", "Good Day Biscuits", "Biscuits", "1905", 18, [("100g", 100, 48, 10.0), ("200g", 200, 24, 30.0)]),
    ("Britannia", "Marie Gold", "Biscuits", "1905", 18, [("250g", 250, 24, 28.0)]),
    ("Oreo", "Cream Biscuits", "Biscuits", "1905", 18, [("120g", 120, 36, 30.0)]),
    ("Maggi", "Instant Noodles", "Food", "1902", 18, [("70g", 70, 48, 14.0), ("280g", 280, 24, 56.0)]),
    ("Aashirvaad", "Whole Wheat Atta", "Staples", "1101", 5, [("1kg", 1000, 20, 52.0), ("5kg", 5000, 4, 245.0)]),
    ("Fortune", "Sunflower Oil", "Staples", "1512", 5, [("1L", 1000, 12, 135.0), ("5L", 5000, 4, 660.0)]),
    ("Tata", "Salt", "Staples", "2501", 0, [("1kg", 1000, 25, 24.0)]),
    ("Tata Tea", "Premium Tea", "Staples", "0902", 5, [("250g", 250, 24, 120.0), ("500g", 500, 12, 235.0)]),
    ("Nescafe", "Classic Coffee", "Staples", "2101", 18, [("50g", 50, 24, 165.0), ("100g", 100, 12, 310.0)]),
    ("Amul", "Butter", "Dairy", "0405", 12, [("100g", 100, 40, 56.0), ("500g", 500, 20, 275.0)]),
    ("Amul", "Cheese Slices", "Dairy", "0406", 12, [("200g", 200, 24, 130.0)]),
    ("Dettol", "Hand Wash", "Personal Care", "3401", 18, [("200ml", 200, 24, 99.0), ("750ml", 750, 12, 189.0)]),
    ("Lifebuoy", "Soap", "Personal Care", "3401", 18, [("100g", 100, 72, 32.0)]),
    ("Dove", "Shampoo", "Personal Care", "3305", 18, [("340ml", 340, 12, 295.0)]),
    ("Colgate", "Toothpaste", "Personal Care", "3306", 18, [("100g", 100, 48, 58.0), ("200g", 200, 24, 105.0)]),
    ("Surf Excel", "Detergent Powder", "Home Care", "3402", 18, [("1kg", 1000, 12, 130.0), ("500g", 500, 24, 70.0)]),
    ("Vim", "Dishwash Liquid", "Home Care", "3402", 18, [("500ml", 500, 24, 105.0)]),
    ("Harpic", "Toilet Cleaner", "Home Care", "3808", 18, [("500ml", 500, 24, 95.0)]),
    ("Kissan", "Tomato Ketchup", "Food", "2103", 12, [("500g", 500, 24, 105.0)]),
]

COLUMNS = ["sku_id", "canonical_name", "brand", "category", "pack_size", "size_label", "hsn", "gst_rate", "base_price"]


def build_sku_master(path: Path) -> pd.DataFrame:
    """Create data/sku_master.csv (deterministic) and return it."""
    rows = []
    for brand, product, category, hsn, gst, sizes in _CATALOG:
        for label, _amount, pack, price in sizes:
            rows.append({
                "sku_id": f"SKU{len(rows) + 1:04d}",
                "canonical_name": f"{brand} {product} {label}",
                "brand": brand, "category": category, "pack_size": pack,
                "size_label": label, "hsn": hsn, "gst_rate": gst, "base_price": price,
            })
    df = pd.DataFrame(rows, columns=COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return df


def load_sku_master(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"hsn": str}, encoding="utf-8")


def name_variant(row: pd.Series, rng: random.Random) -> str:
    """Return a realistic noisy spelling of a SKU name (same SKU, different text)."""
    brand, label = row["brand"], row["size_label"]
    product = row["canonical_name"][len(brand) + 1: -(len(label) + 1)]
    style = rng.choice(["canon", "nohyphen", "upper", "spaced_unit", "short", "pack"])
    b = brand
    if style == "nohyphen":
        b = brand.replace("-", " ")
    elif style == "upper":
        return f"{brand} {product} {label}".upper()
    elif style == "spaced_unit":
        num = "".join(c for c in label if c.isdigit() or c == ".")
        unit = label[len(num):]
        return f"{brand} {product} {num} {unit.upper()}"
    elif style == "short":
        return f"{b} {product.split()[0]} {label}"
    elif style == "pack":
        return f"{b} {product} {label} {rng.choice(['PET', 'Pkt', 'Btl'])}"
    return f"{b} {product} {label}"
