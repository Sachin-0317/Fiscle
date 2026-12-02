"""Evaluate systems on the held-out test sets: python scripts\\run_eval.py --systems A B [--limit 10]

Writes results\\eval_<systems>_<engine>.csv/.md. Numbers come only from the runs performed here.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.datagen.sku import load_sku_master  # noqa: E402
from fiscle.evaluation.runner import QUALITIES, evaluate, oracle_match_accuracy, test_sets, to_markdown  # noqa: E402
from fiscle.pipeline.baselines import build_matcher, build_system  # noqa: E402


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["A", "B"])
    ap.add_argument("--limit", type=int, default=None, help="max sets per template group (seen / unseen)")
    ap.add_argument("--ocr", default=cfg["ocr"]["engine"], choices=["doctr", "tesseract"])
    ap.add_argument("--qualities", nargs="+", default=list(QUALITIES), choices=list(QUALITIES))
    ap.add_argument("--data", type=Path, default=ROOT / cfg["paths"]["synthetic_dir"])
    a = ap.parse_args()

    master = load_sku_master(ROOT / cfg["paths"]["sku_master"])
    sets = test_sets(a.data, a.limit)
    print(f"OCR engine: {a.ocr} | test sets: {len(sets)} | qualities: {a.qualities}")
    rows, oracle = [], []
    for name in a.systems:
        system = build_system(name, master, a.ocr, a.data)
        rows += evaluate(system, sets, tuple(a.qualities), a.data)
        oracle.append({"system": name, "match_acc_on_true_text": oracle_match_accuracy(build_matcher(name, master), sets, a.data)})
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = f"eval_{''.join(a.systems)}_{a.ocr}"
    df.to_csv(out / f"{stem}.csv", index=False)
    md = to_markdown(df) + "\n\nProduct matching on the true item text (no OCR):\n\n" + to_markdown(pd.DataFrame(oracle))
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved {out / (stem + '.csv')}")


if __name__ == "__main__":
    main()
