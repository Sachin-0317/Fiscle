import json
import sys

import numpy as np
import pytest
from PIL import Image

from fiscle.datagen.dataset import generate
from fiscle.evaluation.extraction_report import extraction_scores, ocr_word_scores
from fiscle.evaluation.metrics import gt_tuples, pred_tuples
from fiscle.extraction.infer import LayoutExtractor, group_entities
from fiscle.extraction.labels import label_list, restrict
from fiscle.extraction.layout_dataset import LayoutDataset, build_jsonl, normalise_box, read_jsonl


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    generate(8, out, out / "sku_master.csv", seed=21)       # sets 1-5: templates 1-5 (seen/unseen), sets 6-8: train
    return out


def test_label_sets():
    assert len(label_list("small")) == 1 + 8 * 2 and len(label_list("full")) == 1 + 16 * 2
    assert restrict("B-QUANTITY", "small") == "B-QUANTITY" and restrict("B-CGST", "small") == "O"
    with pytest.raises(ValueError):
        label_list("tiny")


def test_normalise_box_is_clipped_to_0_1000():
    assert normalise_box([0, 0, 100, 50], 1000, 500) == [0, 0, 100, 100]
    assert normalise_box([-5, -5, 1200, 700], 1000, 500) == [0, 0, 1000, 1000]


def test_build_jsonl_aligned_and_split(data, tmp_path):
    counts = build_jsonl(data, tmp_path, "full")
    assert counts["train"] > 0 and counts["test_unseen"] > 0 and counts["test_seen"] > 0
    for split in ("train", "test_unseen"):
        for r in read_jsonl(tmp_path / f"{split}.jsonl"):
            assert len(r["words"]) == len(r["boxes"]) == len(r["labels"])
            assert all(0 <= v <= 1000 for b in r["boxes"] for v in b)
            assert set(r["labels"]) <= set(label_list("full"))
    assert {r["template"] for r in read_jsonl(tmp_path / "test_unseen.jsonl")} <= {4, 5}
    assert {r["template"] for r in read_jsonl(tmp_path / "train.jsonl")} <= {1, 2, 3}
    small = build_jsonl(data, tmp_path / "small", "small")
    assert small == counts
    assert set(l for r in read_jsonl(tmp_path / "small" / "train.jsonl") for l in r["labels"]) <= set(label_list("small"))


def test_group_entities_round_trip_with_true_labels(data):
    """True BIO labels -> structured doc must reproduce the ground truth exactly, for all 5 templates."""
    checked = 0
    for set_dir in sorted(data.glob("set_*")):
        s = json.loads((set_dir / "set.json").read_text(encoding="utf-8"))
        for doc in s["docs"]:
            meta = json.loads((set_dir / f"{doc['stem']}.clean.words.json").read_text(encoding="utf-8"))
            parsed = group_entities(meta["words"], [w["label"] for w in meta["words"]])
            assert parsed["doc_type"] == doc["doc_type"]
            assert gt_tuples([doc]) == pred_tuples([parsed]), (s["template"], doc["stem"])
            checked += 1
    assert checked >= 15


def test_report_metrics():
    assert ocr_word_scores(["a", "b", "c", "d"], ["a", "b", "x"]) == {"word_recall": 0.5, "word_precision": 2 / 3}
    labels = ["O", "B-DATE", "I-DATE"]
    gold = [["O", "B-DATE", "I-DATE"], ["B-DATE"]]
    assert extraction_scores(gold, gold, labels)["f1"] == 1.0
    assert extraction_scores(gold, [["O", "O", "O"], ["B-DATE"]], labels)["f1"] == pytest.approx(2 / 3)   # P=1/1, R=1/2


def test_missing_checkpoint_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No trained checkpoint"):
        LayoutExtractor(tmp_path)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A randomly initialised miniature LayoutLMv3 (plumbing test only: its predictions are meaningless)."""
    pytest.importorskip("transformers")
    from transformers import LayoutLMv3Config, LayoutLMv3ForTokenClassification, LayoutLMv3Processor
    try:
        processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
    except Exception as e:                                   # no network and no cached tokenizer
        pytest.skip(f"LayoutLMv3 tokenizer unavailable: {e}")
    labels = label_list("full")
    # spatial embeddings need hidden_size == 4 * coordinate_size + 2 * shape_size
    cfg = LayoutLMv3Config(hidden_size=32, coordinate_size=4, shape_size=8,
                           num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                           num_labels=len(labels), id2label=dict(enumerate(labels)),
                           label2id={l: i for i, l in enumerate(labels)}, vocab_size=len(processor.tokenizer))
    path = tmp_path_factory.mktemp("tiny")
    LayoutLMv3ForTokenClassification(cfg).save_pretrained(path)
    processor.save_pretrained(path)
    return path


def test_dataset_item_shapes_and_first_subtoken_labels(data, tmp_path, tiny_model):
    from transformers import LayoutLMv3Processor
    build_jsonl(data, tmp_path, "full")
    proc = LayoutLMv3Processor.from_pretrained(tiny_model, apply_ocr=False)
    ds = LayoutDataset(read_jsonl(tmp_path / "train.jsonl")[:2], data, proc, "full")
    item = ds[0]
    assert item["input_ids"].shape == (512,) and item["bbox"].shape == (512, 4)
    assert item["pixel_values"].shape == (3, 224, 224)
    labelled = int((item["labels"] != -100).sum())
    assert 0 < labelled <= len(ds.records[0]["words"])        # one label per word at most (first sub-token)


def test_train_save_load_infer_end_to_end(data, tmp_path, tiny_model, monkeypatch):
    """Runs the real training script for 2 steps on the tiny model, then loads and runs inference."""
    from fiscle.extraction import train
    build_jsonl(data, tmp_path / "jsonl", "full")
    out = tmp_path / "ckpt"
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(tmp_path / "jsonl"), "--images", str(data),
                                      "--label-set", "full", "--model", str(tiny_model), "--out", str(out),
                                      "--max-steps", "2", "--max-examples", "4", "--batch-size", "2"])
    train.main()
    ex = LayoutExtractor(out / "final")
    rec = read_jsonl(tmp_path / "jsonl" / "test_seen.jsonl", variants=("clean",))[0]
    words = [{"text": t, "box": [v * s / 1000 for v, s in zip(b, (rec["width"], rec["height"]) * 2)]}
             for t, b in zip(rec["words"], rec["boxes"])]
    image = Image.open(data / rec["image"]).convert("RGB")
    labels = ex.predict_labels(image, words)
    assert len(labels) == len(words) and set(labels) <= set(label_list("full"))
    assert set(ex.extract(image, words)) >= {"doc_type", "lines", "grand_total", "gstins"}
