"""Zip everything the Colab notebook needs: python scripts\\make_colab_bundle.py

Creates fiscle_colab_bundle.zip containing the fiscle package, configs, data\\layoutlm\\*.jsonl and the
referenced page images. Upload it to Google Drive and open notebooks\\train_layoutlmv3_colab.ipynb.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.extraction.layout_dataset import build_jsonl  # noqa: E402


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "fiscle_colab_bundle.zip")
    a = ap.parse_args()
    data = ROOT / cfg["paths"]["synthetic_dir"]
    jsonl_dir = ROOT / "data" / "layoutlm"
    print("Rebuilding jsonl:", build_jsonl(data, jsonl_dir, "full"))   # trainer narrows to 'small' when asked
    images = {json.loads(l)["image"] for f in jsonl_dir.glob("*.jsonl") for l in f.read_text(encoding="utf-8").splitlines()}
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in (ROOT / "fiscle").rglob("*.py"):
            z.write(p, p.relative_to(ROOT))
        for p in (ROOT / "configs").glob("*.yaml"):
            z.write(p, p.relative_to(ROOT))
        for p in jsonl_dir.glob("*.jsonl"):
            z.write(p, Path("data") / "layoutlm" / p.name)
        for img in sorted(images):
            z.write(data / img, Path("data") / "synthetic" / img)
    print(f"Wrote {a.out} ({a.out.stat().st_size / 1e6:.0f} MB, {len(images)} images)")


if __name__ == "__main__":
    main()
