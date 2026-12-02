"""Build LayoutLMv3 jsonl files from data\\synthetic: python scripts\\build_layout_dataset.py --label-set full"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.extraction.layout_dataset import build_jsonl  # noqa: E402


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--label-set", default="full", choices=["small", "full"])
    ap.add_argument("--data", type=Path, default=ROOT / cfg["paths"]["synthetic_dir"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "layoutlm")
    a = ap.parse_args()
    counts = build_jsonl(a.data, a.out, a.label_set)
    print(f"Wrote {a.out} (label set: {a.label_set}):", counts)


if __name__ == "__main__":
    main()
