"""Normalise product names and parse pack sizes ("500 ML", "1L", "250 g") into canonical forms.

Sizes are converted to a base unit (ml or g) so "1L" and "1000 ml" compare equal. The size is a
deterministic fact used to reject wrong SKUs; the semantic similarity is left to the matchers.
"""
from __future__ import annotations

import re

_SIZE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(ml|millilit(?:re|er)s?|lit(?:re|er)s?|ltrs?|lt|l|kgs?|kilograms?|"
                   r"kilos?|gms?|grams?|g)(?![a-z])")
_BASE = {"ml": ("ml", 1), "millilitre": ("ml", 1), "milliliter": ("ml", 1), "millilitres": ("ml", 1),
         "milliliters": ("ml", 1), "l": ("ml", 1000), "lt": ("ml", 1000), "ltr": ("ml", 1000),
         "ltrs": ("ml", 1000), "litre": ("ml", 1000), "liter": ("ml", 1000), "litres": ("ml", 1000),
         "liters": ("ml", 1000), "g": ("g", 1), "gm": ("g", 1), "gms": ("g", 1), "gram": ("g", 1),
         "grams": ("g", 1), "kg": ("g", 1000), "kgs": ("g", 1000), "kilo": ("g", 1000), "kilos": ("g", 1000),
         "kilogram": ("g", 1000), "kilograms": ("g", 1000)}
_NOISE_WORDS = {"pet", "pkt", "btl", "pack", "pouch", "bottle", "packet"}


def parse_size(text: str) -> tuple[float, str] | None:
    """First pack size in `text` as (amount in base unit, 'ml' | 'g'); None if there is none."""
    m = _SIZE.search(text.casefold())
    if not m:
        return None
    unit, factor = _BASE[m.group(2)]
    return float(m.group(1)) * factor, unit


def _size_token(match: re.Match) -> str:
    unit, factor = _BASE[match.group(2)]
    value = float(match.group(1)) * factor
    return f"{value:g}{unit}"


def normalize_name(text: str) -> str:
    """Lower-case, strip punctuation, canonicalise sizes ('1 L' -> '1000ml') and drop packaging words."""
    t = text.casefold()
    t = _SIZE.sub(_size_token, t)
    t = re.sub(r"[-_/.,()]+", " ", t)
    return " ".join(w for w in t.split() if w not in _NOISE_WORDS)
