"""Generate synthetic document sets: python scripts\\generate_data.py --n 300"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.datagen.dataset import generate  # noqa: E402


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="number of PO/GRN/invoice sets")
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--out", type=Path, default=ROOT / cfg["paths"]["synthetic_dir"])
    a = ap.parse_args()
    manifest = generate(a.n, a.out, ROOT / cfg["paths"]["sku_master"], a.seed)
    print(f"Generated {len(manifest)} sets in {a.out}")
    print("Split counts:", dict(Counter(m["split"] for m in manifest)))
    print("Sets with >=1 injected discrepancy:", sum(1 for m in manifest if m["n_discrepancies"]))


if __name__ == "__main__":
    main()
