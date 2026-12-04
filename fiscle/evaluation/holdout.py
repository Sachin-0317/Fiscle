"""Keep a checkpoint's test set honest: drop test sets whose documents a model may already have seen.

Two generated datasets built with the same seed can contain identical documents (same supplier, numbers and
items) even when they are rendered in different templates. A model trained on one dataset would then be
scored on content it memorised if it is tested on the other. `drop_overlap` removes every test set whose
content matches a set in the given splits (default: train and test_seen, since test_seen is typically the
validation set used to pick the best checkpoint) of the other dataset(s).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SEEN_SPLITS = ("train", "test_seen")


def content_signature(set_json: dict) -> str:
    """Hash of what a set's documents say, independent of how they were rendered (template, noise)."""
    parts = [(d["doc_type"], d["doc_no"], d["supplier"]["name"], [(l["sku_id"], l["qty"], l["rate"]) for l in d["lines"]])
             for d in set_json["docs"]]
    return hashlib.sha1(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _signatures(data_dir: Path, splits: tuple[str, ...]) -> set[str]:
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return {content_signature(json.loads((data_dir / m["set_id"] / "set.json").read_text(encoding="utf-8")))
            for m in manifest if m["split"] in splits}


def drop_overlap(sets: list[dict], data_dir: Path, other_dirs: list[Path],
                 splits: tuple[str, ...] = SEEN_SPLITS) -> tuple[list[dict], int]:
    """Return (sets without content overlap, number dropped)."""
    seen: set[str] = set()
    for other in other_dirs:
        seen |= _signatures(other, splits)
    kept = [m for m in sets
            if content_signature(json.loads((data_dir / m["set_id"] / "set.json").read_text(encoding="utf-8"))) not in seen]
    return kept, len(sets) - len(kept)
