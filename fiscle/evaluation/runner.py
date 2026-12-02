"""Run systems on the held-out sets and build the results table (real runs only)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from fiscle.evaluation.metrics import counts, discrepancy_counts, gt_tuples, match_counts, pred_tuples, prf

QUALITIES = ("clean", "skewed", "noisy")
TEMPLATE_GROUPS = {"test_seen": "seen (T1-3)", "test_unseen": "unseen (T4-5)"}


def test_sets(data_dir: Path, limit: int | None) -> list[dict]:
    """Manifest rows for test_seen and test_unseen, at most `limit` of each group."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    for split in TEMPLATE_GROUPS:
        rows += [m for m in manifest if m["split"] == split][:limit]
    return rows


def oracle_match_accuracy(matcher, sets: list[dict], data_dir: Path) -> float:
    """Matcher accuracy on the TRUE item text (no OCR): isolates matching from reading errors."""
    ok = total = 0
    for m in sets:
        s = json.loads((data_dir / m["set_id"] / "set.json").read_text(encoding="utf-8"))
        for d in s["docs"]:
            for l in d["lines"]:
                ok += matcher.match(l["item_name"])[0] == l["sku_id"]
                total += 1
    return ok / total


def _add(acc: dict, key: str, c: dict) -> None:
    for k, v in c.items():
        acc[key][k] += v


def evaluate(system, sets: list[dict], qualities: tuple[str, ...], data_dir: Path) -> list[dict]:
    """Return one row per (quality, template group) plus an 'all' row for this system."""
    acc: dict = defaultdict(lambda: defaultdict(int))
    for m in sets:
        s = json.loads((data_dir / m["set_id"] / "set.json").read_text(encoding="utf-8"))
        for q in qualities:
            pred = system.run_set(m["set_id"], q)
            parts = {
                "f": counts(gt_tuples(s["docs"]), pred_tuples(pred["docs"])),
                "m": match_counts(s["docs"], pred["docs"]),
                "d": discrepancy_counts(s["discrepancies"], pred["findings"]),
            }
            for key in ((q, TEMPLATE_GROUPS[m["split"]]), ("all", "all")):
                for name, c in parts.items():
                    _add(acc, key + (name,), c)
                acc[key + ("n",)]["sets"] += 1
    rows = []
    for (q, grp) in sorted({k[:2] for k in acc}, key=lambda k: (k[0] == "all", k)):
        _, _, f1 = prf(acc[(q, grp, "f")])
        dp, dr, _ = prf(acc[(q, grp, "d")])
        mm = acc[(q, grp, "m")]
        rows.append({"system": system.name, "quality": q, "templates": grp,
                     "n_docs_sets": acc[(q, grp, "n")]["sets"], "field_f1": f1,
                     "match_acc": mm["correct"] / mm["total"], "disc_precision": dp, "disc_recall": dr})
    return rows


def to_markdown(df: pd.DataFrame) -> str:
    """GitHub-flavoured table without extra dependencies."""
    cols = list(df.columns)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)
