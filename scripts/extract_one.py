"""Run OCR + a trained LayoutLMv3 checkpoint on one page image and print the structured fields.

python scripts\\extract_one.py --model checkpoints\\layoutlmv3\\final --image data\\synthetic\\set_0001\\2_INVOICE.clean.jpg
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import load_settings  # noqa: E402
from fiscle.extraction.infer import LayoutExtractor  # noqa: E402
from fiscle.ocr.engine import deskew, ocr_image  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--ocr", default=load_settings()["ocr"]["engine"])
    a = ap.parse_args()
    ex = LayoutExtractor(a.model)                       # raises a clear error if no checkpoint exists yet
    words = ocr_image(a.image, a.ocr)
    page = Image.fromarray(deskew(np.array(Image.open(a.image).convert("RGB")))[0])
    print(json.dumps(ex.extract(page, words), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
