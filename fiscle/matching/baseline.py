"""Baseline product matchers against the SKU master: exact string (system A) and RapidFuzz (system B)."""
from __future__ import annotations

import pandas as pd
from rapidfuzz import fuzz, process, utils


class ExactMatcher:
    """System A: a name matches only if it equals a canonical SKU name character for character."""

    def __init__(self, master: pd.DataFrame) -> None:
        self._by_name = dict(zip(master["canonical_name"], master["sku_id"]))

    def match(self, name: str) -> tuple[str | None, float]:
        sku = self._by_name.get(name.strip())
        return sku, 100.0 if sku else 0.0


class FuzzyMatcher:
    """System B: best RapidFuzz WRatio score against canonical names, accepted above a threshold."""

    def __init__(self, master: pd.DataFrame, threshold: float) -> None:
        self._names = list(master["canonical_name"])
        self._ids = list(master["sku_id"])
        self._threshold = threshold

    def match(self, name: str) -> tuple[str | None, float]:
        hit = process.extractOne(name, self._names, scorer=fuzz.WRatio, processor=utils.default_process)
        if hit is None or hit[1] < self._threshold:
            return None, float(hit[1]) if hit else 0.0
        return self._ids[hit[2]], float(hit[1])
