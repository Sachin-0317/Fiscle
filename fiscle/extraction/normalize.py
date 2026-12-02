"""Turn raw OCR/extracted text into the normalised values used by every system and by the ground truth."""
from __future__ import annotations

import re
from datetime import date

_MONEY = re.compile(r"\d[\d,]*\.\d{2}")
_MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}
_UNITS = {"case": "case", "cases": "case", "cs": "case", "ctn": "case",
          "piece": "piece", "pieces": "piece", "pc": "piece", "pcs": "piece"}


def norm_text(s: str) -> str:
    """Case-folded, single-spaced text for comparing names."""
    return " ".join(s.casefold().split())


def parse_money(text: str) -> float | None:
    """'₹ 1,497.84' -> 1497.84; None if no two-decimal amount is present."""
    m = _MONEY.search(text)
    return float(m.group().replace(",", "")) if m else None


def parse_int(text: str) -> int | None:
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits and re.fullmatch(r"[\d,]+", text.strip()) else None


def parse_gst(text: str) -> int | None:
    m = re.fullmatch(r"\s*(\d{1,2})\s*%?\s*", text)
    return int(m.group(1)) if m else None


def norm_unit(text: str) -> str | None:
    return _UNITS.get(text.strip().casefold().rstrip("."))


def parse_date(text: str) -> str | None:
    """dd/mm/yyyy, dd-Mon-yyyy and dd.mm.yy -> ISO yyyy-mm-dd."""
    try:
        if m := re.search(r"(\d{2})/(\d{2})/(\d{4})", text):
            return date(int(m[3]), int(m[2]), int(m[1])).isoformat()
        if m := re.search(r"(\d{2})-([A-Za-z]{3})-(\d{4})", text):
            return date(int(m[3]), _MONTHS[m[2].lower()], int(m[1])).isoformat()
        if m := re.search(r"(\d{2})\.(\d{2})\.(\d{2})\b", text):
            return date(2000 + int(m[3]), int(m[2]), int(m[1])).isoformat()
    except (ValueError, KeyError):
        return None
    return None
