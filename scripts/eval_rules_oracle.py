"""Check the rule engine against the injected discrepancies using PERFECT extraction and matching.

python scripts\\eval_rules_oracle.py [--data data\\synthetic] [--splits train test_seen test_unseen]

Any gap here is an engine or generator problem, not an OCR problem. Informational findings (partial
shipments etc.) are not discrepancies and are excluded from precision and recall.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.datagen.sku import load_sku_master  # noqa: E402
from fiscle.evaluation.oracle import doc_to_parsed  # noqa: E402
from fiscle.evaluation.runner import to_markdown  # noqa: E402
from fiscle.rules.engine import reconcile  # noqa: E402


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / cfg["paths"]["synthetic_dir"])
    ap.add_argument("--splits", nargs="+", default=["train", "test_seen", "test_unseen"])
    a = ap.parse_args()
    master = load_sku_master(ROOT / cfg["paths"]["sku_master"])
    tp, fp, fn = Counter(), Counter(), Counter()
    examples: list[str] = []
    n_sets = 0
    for m in json.loads((a.data / "manifest.json").read_text(encoding="utf-8")):
        if m["split"] not in a.splits:
            continue
        n_sets += 1
        s = json.loads((a.data / m["set_id"] / "set.json").read_text(encoding="utf-8"))
        found = Counter((f.type, f.sku_id) for f in reconcile([doc_to_parsed(d) for d in s["docs"]], master, cfg)
                        if f.severity != "info")
        truth = Counter((d["type"], d["sku_id"]) for d in s["discrepancies"])
        for key in (found & truth):
            tp[key[0]] += 1
        for key in (found - truth):
            fp[key[0]] += 1
            examples.append(f"{m['set_id']} FALSE ALARM {key}")
        for key in (truth - found):
            fn[key[0]] += 1
            examples.append(f"{m['set_id']} MISSED {key}")
    rows = []
    for t in sorted(set(tp) | set(fp) | set(fn)):
        p = tp[t] / (tp[t] + fp[t]) if tp[t] + fp[t] else float("nan")
        r = tp[t] / (tp[t] + fn[t]) if tp[t] + fn[t] else float("nan")
        rows.append({"type": t, "injected": tp[t] + fn[t], "found_correct": tp[t], "false_alarms": fp[t],
                     "missed": fn[t], "precision": p, "recall": r})
    tot_tp, tot_fp, tot_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    rows.append({"type": "ALL", "injected": tot_tp + tot_fn, "found_correct": tot_tp, "false_alarms": tot_fp,
                 "missed": tot_fn, "precision": tot_tp / max(1, tot_tp + tot_fp), "recall": tot_tp / max(1, tot_tp + tot_fn)})
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "eval_rules_oracle.csv", index=False)
    print(f"Rule engine on true documents: {n_sets} sets ({', '.join(a.splits)})\n")
    print(to_markdown(df))
    if examples:
        print(f"\nFirst {min(10, len(examples))} of {len(examples)} disagreements:")
        print("\n".join("  " + e for e in examples[:10]))


if __name__ == "__main__":
    main()
