"""OCR wrappers (docTR main engine, Tesseract weak baseline) with deskew and an on-disk cache.

Every engine returns a list of words: {"text": str, "box": [x0, y0, x1, y1]} in the
coordinates of the DESKEWED image. Results are cached per image so each image is
OCR'd once per engine, which keeps evaluation runs reproducible and fast.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from fiscle.config import ROOT

CACHE_DIR = ROOT / "results" / "ocr_cache"
_TESSERACT_HELP = (
    "Tesseract is not installed. Install it with:  winget install UB-Mannheim.TesseractOCR  "
    "(or the installer from https://github.com/UB-Mannheim/tesseract/wiki), then reopen PowerShell."
)


def estimate_skew(gray: np.ndarray) -> float:
    """Return the rotation (degrees) that straightens text, by maximising row-profile variance."""
    scale = 600 / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = (small < 160).astype(np.float32)
    h, w = ink.shape

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return float(cv2.warpAffine(ink, m, (w, h)).sum(axis=1).var())

    coarse = max(np.arange(-7.0, 7.01, 0.5), key=score)
    return float(max(np.arange(coarse - 0.5, coarse + 0.51, 0.1), key=score))


def deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Straighten an RGB page image; returns (image, applied rotation in degrees)."""
    angle = estimate_skew(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), borderValue=(255, 255, 255)), angle


_doctr_model = None


def _doctr_words(image: np.ndarray) -> list[dict]:
    global _doctr_model
    if _doctr_model is None:
        from doctr.models import ocr_predictor
        _doctr_model = ocr_predictor(det_arch="db_mobilenet_v3_large", reco_arch="crnn_mobilenet_v3_small",
                                     pretrained=True, assume_straight_pages=True)
    h, w = image.shape[:2]
    page = _doctr_model([image]).pages[0]
    words = []
    for block in page.blocks:
        for line in block.lines:
            for wd in line.words:
                (x0, y0), (x1, y1) = wd.geometry
                words.append({"text": wd.value, "box": [x0 * w, y0 * h, x1 * w, y1 * h]})
    return words


def _tesseract_words(image: np.ndarray) -> list[dict]:
    import pytesseract
    exe = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if not Path(exe).exists():
        raise RuntimeError(_TESSERACT_HELP)
    pytesseract.pytesseract.tesseract_cmd = exe
    d = pytesseract.image_to_data(Image.fromarray(image), lang="eng", output_type=pytesseract.Output.DICT)
    return [{"text": t, "box": [x, y, x + w, y + h]}
            for t, x, y, w, h, c in zip(d["text"], d["left"], d["top"], d["width"], d["height"], d["conf"])
            if t.strip() and float(c) >= 0]


_ENGINES = {"doctr": _doctr_words, "tesseract": _tesseract_words}


def ocr_image(path: Path, engine: str = "doctr", root: Path | None = None) -> list[dict]:
    """OCR one image file (cached). `root` is the folder cache keys are made relative to."""
    if engine not in _ENGINES:
        raise ValueError(f"unknown OCR engine {engine!r}; choose from {sorted(_ENGINES)}")
    # file names repeat across sets, so without a root key the cache on the full path
    rel = path.relative_to(root) if root else Path("adhoc") / (hashlib.md5(str(path.resolve()).encode()).hexdigest() + ".x")
    cache = CACHE_DIR / engine / rel.with_suffix(".json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    image, _ = deskew(np.array(Image.open(path).convert("RGB")))
    words = _ENGINES[engine](image)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    return words
