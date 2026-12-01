"""Overlay word boxes and labels on a page image for a quick visual check.

python scripts\\check_labels.py data\\synthetic\\set_0001 2_INVOICE --variant skewed
Writes <stem>.<variant>.overlay.png next to the image and prints its path.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def overlay(set_dir: Path, stem: str, variant: str) -> Path:
    meta = json.loads((set_dir / f"{stem}.{variant}.words.json").read_text(encoding="utf-8"))
    img = Image.open(set_dir / meta["image"]).convert("RGB")
    draw = ImageDraw.Draw(img)
    for w in meta["words"]:
        tagged = w["label"] != "O"
        draw.rectangle(w["box"], outline=(220, 30, 30) if tagged else (150, 150, 150), width=2 if tagged else 1)
        if tagged:
            draw.text((w["box"][0], w["box"][1] - 9), w["label"][2:], fill=(0, 0, 200))
    out = set_dir / f"{stem}.{variant}.overlay.png"
    img.save(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir", type=Path)
    ap.add_argument("stem", help="e.g. 2_INVOICE")
    ap.add_argument("--variant", default="clean", choices=["clean", "skewed", "noisy"])
    a = ap.parse_args()
    print(overlay(a.set_dir, a.stem, a.variant))
