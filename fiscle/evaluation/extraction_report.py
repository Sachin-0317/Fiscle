"""Separate OCR errors from extraction errors.

OCR error:        how many true words the OCR engine failed to read exactly (word recall / precision).
Extraction error: entity-level F1 of the layout model when it is given the TRUE words (no OCR).
End to end:       field F1 (metrics.gt_tuples vs pred_tuples) when it is given OCR words. The gap
                  between the last two is the cost of OCR errors.
"""
from __future__ import annotations

from collections import Counter

from fiscle.extraction.train import token_metrics


def ocr_word_scores(true_words: list[str], ocr_words: list[str]) -> dict[str, float]:
    """Exact-match word recall/precision (multiset), ignoring order and position."""
    t, o = Counter(true_words), Counter(ocr_words)
    hit = sum((t & o).values())
    return {"word_recall": hit / max(1, sum(t.values())), "word_precision": hit / max(1, sum(o.values()))}


def extraction_scores(gold: list[list[str]], pred: list[list[str]], labels: list[str]) -> dict[str, float]:
    """Entity-level P/R/F1 from per-word BIO label lists (true words in, labels out)."""
    import numpy as np
    index = {l: i for i, l in enumerate(labels)}
    width = max(len(g) for g in gold)
    pad = lambda rows: np.array([[index[l] for l in r] + [-100] * (width - len(r)) for r in rows])
    return token_metrics(pad(pred), pad(gold), labels)
