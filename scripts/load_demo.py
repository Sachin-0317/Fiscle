"""Fill the database with demo history by reconciling generated sample documents.

python scripts\\load_demo.py --n 80 [--system D|C+R] [--reset]

Each synthetic set (PO + GRN + invoice(s)) is read by the real pipeline and stored as a run with source='demo'.
Pages alternate between clean, skewed and noisy scans. These are generated documents, so the dashboard
numbers they produce are a demonstration, not evaluation results.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.pipeline.runtime import build_default_service  # noqa: E402

VARIANTS = ("clean", "skewed", "noisy")


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80, help="number of sample sets to reconcile")
    ap.add_argument("--system", default=None, help="D, C+R, ... (default: D if a checkpoint exists, else C+R)")
    ap.add_argument("--db", type=Path, default=ROOT / cfg["paths"]["db"])
    ap.add_argument("--reset", action="store_true", help="delete the database first")
    ap.add_argument("--data", type=Path, default=ROOT / cfg["paths"]["synthetic_dir"])
    a = ap.parse_args()
    if a.reset and a.db.exists():
        a.db.unlink()
    service = build_default_service(a.db, a.system)
    manifest = json.loads((a.data / "manifest.json").read_text(encoding="utf-8"))
    sets = [m for m in manifest if m["split"] != "train"][:a.n]     # test sets: their OCR is already cached
    print(f"System {service.system.name}: reconciling {len(sets)} sample sets into {a.db}")
    start = time.time()
    for i, m in enumerate(sets):
        variant = VARIANTS[i % len(VARIANTS)]
        images = sorted((a.data / m["set_id"]).glob(f"*.{variant}.jpg"))
        ids = [service.register_image(f"{m['set_id']}_{p.name}", p) for p in images]
        run_id = service.reconcile(ids, source="demo")
        if (i + 1) % 10 == 0 or i + 1 == len(sets):
            print(f"  {i + 1}/{len(sets)} sets done (last run {run_id}), {time.time() - start:.0f}s")
    print("Done. Start the dashboard with:  streamlit run app\\streamlit_app.py")


if __name__ == "__main__":
    main()
