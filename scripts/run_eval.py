"""Evaluate systems on the held-out test sets: python scripts\\run_eval.py --systems A B C D [--limit 10]

Systems: A, B, C, D and the rule-engine ablations A+R, B+R, C+R (see fiscle\\pipeline\\systems.py).
System D needs a trained LayoutLMv3 checkpoint; without one it is skipped with a message (never faked).
Writes results\\eval_<systems>_<ocr>.csv/.md and a run manifest .json. Numbers come only from the runs performed here.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.datagen.sku import load_sku_master  # noqa: E402
from fiscle.evaluation.holdout import drop_overlap  # noqa: E402
from fiscle.evaluation.runner import QUALITIES, evaluate, oracle_match_accuracy, test_sets, to_markdown  # noqa: E402
from fiscle.pipeline.baselines import build_matcher  # noqa: E402
from fiscle.pipeline.systems import DEFAULT_CHECKPOINT, SYSTEM_NAMES, SystemUnavailable, build_system  # noqa: E402


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unavailable"


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["A", "B", "C"], choices=list(SYSTEM_NAMES))
    ap.add_argument("--limit", type=int, default=None, help="max sets per template group (seen / unseen)")
    ap.add_argument("--ocr", default=cfg["ocr"]["engine"], choices=["doctr", "tesseract"])
    ap.add_argument("--qualities", nargs="+", default=list(QUALITIES), choices=list(QUALITIES))
    ap.add_argument("--data", type=Path, default=ROOT / cfg["paths"]["synthetic_dir"])
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="LayoutLMv3 folder for system D")
    ap.add_argument("--exclude-training-overlap", nargs="+", type=Path, default=[], metavar="DIR",
                    help="other dataset folder(s) the D checkpoint may have been trained or validated on; test sets "
                         "whose documents also appear there (train / test_seen) are dropped so D is not scored on "
                         "content it has seen")
    a = ap.parse_args()

    master = load_sku_master(ROOT / cfg["paths"]["sku_master"])
    sets = test_sets(a.data, a.limit)
    dropped = 0
    if a.exclude_training_overlap:
        sets, dropped = drop_overlap(sets, a.data, a.exclude_training_overlap)
        print(f"Dropped {dropped} test sets whose content appears in {[str(p) for p in a.exclude_training_overlap]}")
    print(f"OCR engine: {a.ocr} | test sets: {len(sets)} | qualities: {a.qualities}")
    rows, oracle, ran, skipped = [], [], [], {}
    for name in a.systems:
        try:
            system = build_system(name, master, a.ocr, a.data, checkpoint=a.checkpoint)
        except SystemUnavailable as e:
            skipped[name] = str(e)
            print(f"\nSKIPPED system {name}: {e}")
            continue
        rows += evaluate(system, sets, tuple(a.qualities), a.data)
        base = name[0] if name[0] != "D" else "C"
        oracle.append({"system": name, "match_acc_on_true_text": oracle_match_accuracy(build_matcher(base, master), sets, a.data)})
        ran.append(name)
    if not rows:
        sys.exit("No system could run; nothing to report.")

    df = pd.DataFrame(rows).rename(columns={"n_docs_sets": "n_set_runs"})
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = f"eval_{''.join(ran).replace('+', '')}_{a.ocr}" + ("_holdout" if a.exclude_training_overlap else "")
    df.to_csv(out / f"{stem}.csv", index=False)
    md = to_markdown(df) + "\n\nProduct matching on the true item text (no OCR):\n\n" + to_markdown(pd.DataFrame(oracle))
    if skipped:
        md += "\n\nNot run:\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in skipped.items())
    (out / f"{stem}.md").write_text(md, encoding="utf-8")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": _git("rev-parse", "HEAD"),
                "git_dirty_files": [l[3:] for l in _git("status", "--short").splitlines()],
                "systems_run": ran, "systems_skipped": skipped, "ocr_engine": a.ocr, "qualities": a.qualities,
                "limit_per_group": a.limit, "test_sets": len(sets), "data_dir": str(a.data),
                "excluded_training_overlap": {"datasets": [str(p) for p in a.exclude_training_overlap], "sets_dropped": dropped},
                "dataset_manifest_sha256": hashlib.sha256((a.data / "manifest.json").read_bytes()).hexdigest(),
                "checkpoint": str(a.checkpoint) if "D" in ran else None, "settings": cfg}
    (out / f"{stem}.manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("\n" + md)
    print(f"\nSaved {out / (stem + '.csv')} (+ .md, .manifest.json); raw predictions in results\\raw")


if __name__ == "__main__":
    main()
