"""Fine-tune LayoutLMv3 for token classification (run on a GPU, e.g. the Colab notebook).

python -m fiscle.extraction.train --data data\\layoutlm --images data\\synthetic --label-set small --templates 1
python -m fiscle.extraction.train --data data\\layoutlm --images data\\synthetic --label-set full

Trains on the train split, validates on test_seen (seen templates). The unseen templates are
never touched here; evaluate them afterwards with scripts\\eval_extraction.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fiscle.config import load_settings
from fiscle.extraction.labels import label_list
from fiscle.extraction.layout_dataset import LayoutDataset, read_jsonl


def token_metrics(pred_ids: np.ndarray, gold_ids: np.ndarray, labels: list[str]) -> dict[str, float]:
    """Entity-level precision/recall/F1 (seqeval) over word-level labels; -100 positions are ignored."""
    from seqeval.metrics import f1_score, precision_score, recall_score
    gold, pred = [], []
    for p_row, g_row in zip(pred_ids, gold_ids):
        keep = g_row != -100
        gold.append([labels[i] for i in g_row[keep]])
        pred.append([labels[i] for i in p_row[keep]])
    return {"precision": precision_score(gold, pred), "recall": recall_score(gold, pred), "f1": f1_score(gold, pred)}


def main() -> None:
    from transformers import LayoutLMv3ForTokenClassification, LayoutLMv3Processor, Trainer, TrainingArguments

    cfg = load_settings()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with train.jsonl / test_seen.jsonl")
    ap.add_argument("--images", type=Path, required=True, help="folder the record image paths are relative to")
    ap.add_argument("--label-set", default="full", choices=["small", "full"])
    ap.add_argument("--templates", type=int, nargs="+", default=None, help="restrict training to these templates")
    ap.add_argument("--model", default=cfg["models"]["layout"])
    ap.add_argument("--out", type=Path, default=Path("checkpoints") / "layoutlmv3")
    ap.add_argument("--epochs", type=float, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke-test: stop after N steps")
    ap.add_argument("--max-examples", type=int, default=None, help="smoke-test: limit examples per split")
    a = ap.parse_args()

    labels = label_list(a.label_set)
    processor = LayoutLMv3Processor.from_pretrained(a.model, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        a.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)})

    train_rows = read_jsonl(a.data / "train.jsonl", a.templates)[:a.max_examples]
    val_rows = read_jsonl(a.data / "test_seen.jsonl", a.templates)[:a.max_examples]
    train = LayoutDataset(train_rows, a.images, processor, a.label_set)
    val = LayoutDataset(val_rows, a.images, processor, a.label_set)
    print(f"label set {a.label_set} ({len(labels)} labels) | train {len(train)} | validation (seen templates) {len(val)}")

    def compute_metrics(p):
        return token_metrics(p.predictions.argmax(-1), p.label_ids, labels)

    import torch
    args = TrainingArguments(
        output_dir=str(a.out), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
        learning_rate=a.lr, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="f1", logging_steps=20,
        fp16=torch.cuda.is_available(), report_to="none", seed=cfg["seed"], remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, compute_metrics=compute_metrics)
    trainer.train()
    trainer.save_model(str(a.out / "final"))
    processor.save_pretrained(str(a.out / "final"))
    print("validation metrics:", trainer.evaluate())
    print(f"saved model to {a.out / 'final'}")


if __name__ == "__main__":
    main()
