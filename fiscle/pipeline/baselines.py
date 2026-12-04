"""Product matchers for the systems: A exact string, B RapidFuzz, C (and D) MiniLM embeddings."""
from __future__ import annotations

import pandas as pd

from fiscle.config import load_settings
from fiscle.matching.baseline import ExactMatcher, FuzzyMatcher


def build_matcher(name: str, master: pd.DataFrame):
    if name == "A":
        return ExactMatcher(master)
    if name == "B":
        return FuzzyMatcher(master, load_settings()["matching"]["fuzzy_threshold"])
    if name == "C":                      # Stage 4: MiniLM embeddings + deterministic pack-size check
        from fiscle.matching.matchers import EmbeddingMatcher
        cfg = load_settings()
        return EmbeddingMatcher(master, cfg["models"]["embedding"], cfg["matching"]["embedding_threshold"])
    raise ValueError(f"no matcher for system {name!r}")
