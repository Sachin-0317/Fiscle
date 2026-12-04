"""Matcher ablation on the TRUE item text of the test sets (no OCR): python scripts\\eval_matching.py

Shows what each matching idea contributes: exact string, plain fuzzy, normalised fuzzy, with and
without the pack-size check, and MiniLM embeddings. Also prints example mistakes.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.datagen.sku import load_sku_master  # noqa: E402
from fiscle.evaluation.runner import to_markdown  # noqa: E402
from fiscle.matching.baseline import ExactMatcher, FuzzyMatcher  # noqa: E402
from fiscle.matching.matchers import EmbeddingMatcher, NormalizedFuzzyMatcher  # noqa: E402


def main() -> None:
    cfg = load_settings()
    data = ROOT / cfg["paths"]["synthetic_dir"]
    master = load_sku_master(ROOT / cfg["paths"]["sku_master"])
    m = cfg["matching"]
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    names, truth = [], []
    for row in manifest:
        if row["split"] == "train":
            continue
        s = json.loads((data / row["set_id"] / "set.json").read_text(encoding="utf-8"))
        for d in s["docs"]:
            for l in d["lines"]:
                names.append(l["item_name"])
                truth.append(l["sku_id"])
    matchers = {
        "A: exact string": ExactMatcher(master),
        "B: RapidFuzz (raw text)": FuzzyMatcher(master, m["fuzzy_threshold"]),
        "fuzzy + normalisation": NormalizedFuzzyMatcher(master, m["fuzzy_plus_threshold"], use_size=False),
        "fuzzy + normalisation + size check": NormalizedFuzzyMatcher(master, m["fuzzy_plus_threshold"]),
        "embeddings (MiniLM)": EmbeddingMatcher(master, cfg["models"]["embedding"], m["embedding_threshold"], use_size=False),
        "C: embeddings + size check": EmbeddingMatcher(master, cfg["models"]["embedding"], m["embedding_threshold"]),
    }
    rows, errors = [], {}
    for label, matcher in matchers.items():
        res = matcher.match_many(names) if hasattr(matcher, "match_many") else [matcher.match(n) for n in names]
        wrong = [(n, r[0], t) for n, r, t in zip(names, res, truth) if r[0] != t]
        unmatched = sum(1 for _, p, _ in wrong if p is None)
        rows.append({"matcher": label, "lines": len(names), "accuracy": 1 - len(wrong) / len(names),
                     "no_match": unmatched / len(names), "wrong_sku": (len(wrong) - unmatched) / len(names)})
        errors[label] = wrong
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "eval_matching.csv", index=False)
    print(f"Test-set lines: {len(names)} ({len(set(names))} distinct names), true text, no OCR\n")
    print(to_markdown(df))
    best = df.loc[df["accuracy"].idxmax(), "matcher"]
    print(f"\nExample mistakes of '{best}' (name -> predicted vs true):")
    for n, p, t in list(dict.fromkeys(errors[best]))[:8]:
        print(f"  {n!r} -> {p} (true {t})")


if __name__ == "__main__":
    main()
