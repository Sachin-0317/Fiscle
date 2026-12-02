"""Evaluate a trained LayoutLMv3 checkpoint, reporting OCR and extraction errors separately.

python scripts\\eval_extraction.py --model checkpoints\\layoutlmv3\\final --limit 20

Columns: token_f1 = entity F1 given the TRUE words (extraction error only); ocr_word_recall = share of true
words the OCR read exactly; e2e_field_f1 = field F1 given OCR words (OCR + extraction).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.evaluation.extraction_report import extraction_scores, ocr_word_scores  # noqa: E402
from fiscle.evaluation.metrics import counts, gt_tuples, pred_tuples, prf  # noqa: E402
from fiscle.evaluation.runner import to_markdown  # noqa: E402
from fiscle.extraction.infer import LayoutExtractor  # noqa: E402
from fiscle.extraction.layout_dataset import read_jsonl  # noqa: E402
from fiscle.ocr.engine import deskew, ocr_image  # noqa: E402


def main() -> None:
    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "layoutlm")
    ap.add_argument("--images", type=Path, default=ROOT / cfg["paths"]["synthetic_dir"])
    ap.add_argument("--splits", nargs="+", default=["test_seen", "test_unseen"])
    ap.add_argument("--limit", type=int, default=None, help="max documents per split and variant")
    ap.add_argument("--ocr", default=cfg["ocr"]["engine"])
    a = ap.parse_args()

    ex = LayoutExtractor(a.model)
    labels = [ex.id2label[i] for i in range(len(ex.id2label))]
    rows = []
    for split in a.splits:
        recs = read_jsonl(a.data / f"{split}.jsonl")
        for variant in ("clean", "skewed", "noisy"):
            sel = [r for r in recs if r["variant"] == variant][:a.limit]
            gold, pred, ocr_scores, e2e = [], [], [], defaultdict(int)
            for r in sel:
                image = Image.open(a.images / r["image"]).convert("RGB")
                true_words = [{"text": t, "box": [v * s / 1000 for v, s in zip(b, (r["width"], r["height"]) * 2)]}
                              for t, b in zip(r["words"], r["boxes"])]
                gold.append(r["labels"])
                pred.append(ex.predict_labels(image, true_words))
                img_path = a.images / r["image"]
                ocr_words = ocr_image(img_path, a.ocr, root=a.images)
                ocr_scores.append(ocr_word_scores(r["words"], [w["text"] for w in ocr_words]))
                deskewed = Image.fromarray(deskew(np.array(image))[0])
                parsed = ex.extract(deskewed, ocr_words)
                set_json = json.loads((a.images / r["set_id"] / "set.json").read_text(encoding="utf-8"))
                doc = next(d for d in set_json["docs"] if d["stem"] == r["stem"])
                for k, v in counts(gt_tuples([doc]), pred_tuples([parsed])).items():
                    e2e[k] += v
            if not sel:
                continue
            rows.append({"split": split, "quality": variant, "docs": len(sel),
                         "token_f1": extraction_scores(gold, pred, labels)["f1"],
                         "ocr_word_recall": float(np.mean([s["word_recall"] for s in ocr_scores])),
                         "e2e_field_f1": prf(e2e)[2]})
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "eval_extraction.csv", index=False)
    print(to_markdown(df))


if __name__ == "__main__":
    main()
