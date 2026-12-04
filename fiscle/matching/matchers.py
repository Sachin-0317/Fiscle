"""Stage 4 matchers: normalised fuzzy matching and MiniLM embedding matching (system C).

Both compare normalised names and, when the text contains a pack size, only consider SKUs with
the same size (a deterministic check). With `use_size` off they are purely lexical / semantic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from fiscle.matching.normalize import normalize_name, parse_size


class _Base:
    def __init__(self, master: pd.DataFrame, use_size: bool) -> None:
        self._ids = list(master["sku_id"])
        self._norm = [normalize_name(n) for n in master["canonical_name"]]
        self._sizes = [parse_size(n) for n in master["canonical_name"]]
        self._use_size = use_size

    def _candidates(self, name: str) -> np.ndarray:
        """Indices of SKUs allowed for this text (same pack size when the text states one)."""
        size = parse_size(name) if self._use_size else None
        if size is None:
            return np.arange(len(self._ids))
        return np.array([i for i, s in enumerate(self._sizes) if s == size], dtype=int)

    def match_many(self, names: list[str]) -> list[tuple[str | None, float]]:
        return [self.match(n) for n in names]


class NormalizedFuzzyMatcher(_Base):
    """RapidFuzz WRatio on normalised names (score 0-100)."""

    def __init__(self, master: pd.DataFrame, threshold: float, use_size: bool = True) -> None:
        super().__init__(master, use_size)
        self._threshold = threshold

    def match(self, name: str) -> tuple[str | None, float]:
        cand = self._candidates(name)
        if len(cand) == 0:
            return None, 0.0
        hit = process.extractOne(normalize_name(name), [self._norm[i] for i in cand], scorer=fuzz.WRatio)
        if hit is None or hit[1] < self._threshold:
            return None, float(hit[1]) if hit else 0.0
        return self._ids[cand[hit[2]]], float(hit[1])


class EmbeddingMatcher(_Base):
    """Cosine similarity of all-MiniLM-L6-v2 sentence embeddings of normalised names (score 0-1)."""

    def __init__(self, master: pd.DataFrame, model_name: str, threshold: float, use_size: bool = True) -> None:
        super().__init__(master, use_size)
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)
        self._threshold = threshold
        self._emb = self._encode(self._norm)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False))

    def match(self, name: str) -> tuple[str | None, float]:
        return self.match_many([name])[0]

    def match_many(self, names: list[str]) -> list[tuple[str | None, float]]:
        if not names:
            return []
        sims = self._encode([normalize_name(n) for n in names]) @ self._emb.T
        out: list[tuple[str | None, float]] = []
        for name, row in zip(names, sims):
            cand = self._candidates(name)
            if len(cand) == 0:
                out.append((None, 0.0))
                continue
            best = cand[int(np.argmax(row[cand]))]
            score = float(row[best])
            out.append((self._ids[best] if score >= self._threshold else None, score))
        return out
