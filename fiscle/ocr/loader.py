"""Turn an uploaded PDF or image into the page image the OCR and layout model expect (JPEG at 120 dpi)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

DPI = 120                      # the resolution the synthetic training pages were rendered at
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def page_image(src: Path, out_dir: Path, stem: str) -> Path:
    """Save the first page of `src` as <out_dir>/<stem>.jpg and return that path.

    Only the first page is read: a multi-page PDF is treated as a one-page document.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{stem}.jpg"
    suffix = src.suffix.lower()
    if suffix == ".pdf":
        import pdfplumber                       # the same renderer that produced the training pages (pixel-identical)
        with pdfplumber.open(src) as pdf:
            if not pdf.pages:
                raise ValueError("the PDF has no pages")
            pdf.pages[0].to_image(resolution=DPI).original.convert("RGB").save(out, quality=92)
    elif suffix in IMAGE_SUFFIXES:
        Image.open(src).convert("RGB").save(out, quality=92)
    else:
        raise ValueError(f"unsupported file type {suffix!r}; upload a PDF, JPG or PNG")
    return out
