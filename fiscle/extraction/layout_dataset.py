"""Token-classification dataset for LayoutLMv3, built from the Stage 1 labels.

build_jsonl() writes one JSON record per document image:
  {set_id, stem, variant, template, split, image, width, height, words, boxes (0-1000), labels}
LayoutDataset turns those records into model inputs. Training uses the true words (Stage 1
labels); at inference the words come from OCR, so OCR errors are measured separately.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fiscle.extraction.labels import label_list, restrict

VARIANTS = ("clean", "skewed", "noisy")


def normalise_box(box: list[float], width: int, height: int) -> list[int]:
    """Pixel box -> LayoutLMv3 coordinates (0-1000), clipped to the page."""
    x0, y0, x1, y1 = box
    clip = lambda v: max(0, min(1000, int(round(v))))
    return [clip(1000 * x0 / width), clip(1000 * y0 / height), clip(1000 * x1 / width), clip(1000 * y1 / height)]


def build_jsonl(data_dir: Path, out_dir: Path, label_set: str, variants: tuple[str, ...] = VARIANTS) -> dict[str, int]:
    """Write train/test_seen/test_unseen .jsonl files; return {split: record count}."""
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {s: (out_dir / f"{s}.jsonl").open("w", encoding="utf-8") for s in ("train", "test_seen", "test_unseen")}
    counts = dict.fromkeys(handles, 0)
    try:
        for m in manifest:
            set_dir = data_dir / m["set_id"]
            for words_file in sorted(set_dir.glob("*.words.json")):
                stem, variant = words_file.name.removesuffix(".words.json").rsplit(".", 1)
                if variant not in variants:
                    continue
                meta = json.loads(words_file.read_text(encoding="utf-8"))
                rec = {"set_id": m["set_id"], "stem": stem, "variant": variant, "template": m["template"],
                       "split": m["split"], "image": f"{m['set_id']}/{meta['image']}",
                       "width": meta["width"], "height": meta["height"],
                       "words": [w["text"] for w in meta["words"]],
                       "boxes": [normalise_box(w["box"], meta["width"], meta["height"]) for w in meta["words"]],
                       "labels": [restrict(w["label"], label_set) for w in meta["words"]]}
                handles[m["split"]].write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[m["split"]] += 1
    finally:
        for h in handles.values():
            h.close()
    return counts


def read_jsonl(path: Path, templates: list[int] | None = None, variants: tuple[str, ...] | None = None) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if (templates is None or r["template"] in templates)
            and (variants is None or r["variant"] in variants)]


class LayoutDataset:
    """Torch-style dataset: encodes (image, words, boxes, labels) with a LayoutLMv3 processor.

    Only the first sub-token of each word carries a label; the rest get -100 (ignored in the loss).
    """

    def __init__(self, records: list[dict], images_dir: Path, processor: Any, label_set: str, max_length: int = 512) -> None:
        self.records, self.images_dir, self.processor, self.max_length = records, images_dir, processor, max_length
        self.label_set = label_set
        self.label2id = {l: i for i, l in enumerate(label_list(label_set))}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> dict[str, Any]:
        from PIL import Image
        r = self.records[i]
        image = Image.open(self.images_dir / r["image"]).convert("RGB")
        enc = self.processor(image, r["words"], boxes=r["boxes"],
                             word_labels=[self.label2id[restrict(l, self.label_set)] for l in r["labels"]],
                             truncation=True, padding="max_length", max_length=self.max_length, return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()}
