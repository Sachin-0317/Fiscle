"""Generate N document sets on disk: PDFs, 3 image variants, labels and ground truth."""
from __future__ import annotations

import json
import random
from pathlib import Path

from fiscle.config import load_settings
from fiscle.datagen.generator import make_set, make_suppliers, make_party
from fiscle.datagen.labels import assign_bio, read_pdf, to_pixels
from fiscle.datagen.noise import make_variants
from fiscle.datagen.render import Renderer
from fiscle.datagen.sku import build_sku_master

from faker import Faker


def _split(template: int, set_id: int, train: list[int]) -> str:
    if template not in train:
        return "test_unseen"
    # templates cycle every 5 sets, so pick every 5th *cycle* (not every 5th set) as seen-template test data
    return "test_seen" if ((set_id - 1) // 5) % 5 == 0 else "train"


def _dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def generate(n_sets: int, out_dir: Path, sku_path: Path, seed: int = 42) -> list[dict]:
    """Write n_sets document sets under out_dir and return their manifest rows."""
    cfg = load_settings()
    train = cfg["templates"]["train"]
    all_templates = train + cfg["templates"]["test_unseen"]
    skus = build_sku_master(sku_path)
    rng = random.Random(seed)
    Faker.seed(seed)
    suppliers = make_suppliers(12, seed)
    buyer = make_party(Faker("en_IN"), rng, ("Tamil Nadu", "33"))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    with Renderer() as renderer:
        for i in range(1, n_sets + 1):
            template = all_templates[(i - 1) % len(all_templates)]
            s = make_set(i, template, _split(template, i, train), skus, suppliers, buyer, rng)
            set_dir = out_dir / s["set_id"]
            set_dir.mkdir(exist_ok=True)
            for n, doc in enumerate(s["docs"]):
                stem = f"{n}_{doc['doc_type']}"
                doc["stem"] = stem
                pdf, spans = renderer.render(doc)
                (set_dir / f"{stem}.pdf").write_bytes(pdf)
                words, image = read_pdf(pdf)
                words = to_pixels(assign_bio(words, spans))
                for name, v in make_variants(image, words, rng).items():
                    img_name = f"{stem}.{name}.jpg"
                    v["image"].save(set_dir / img_name, quality=92)
                    _dump(set_dir / f"{stem}.{name}.words.json",
                          {"image": img_name, "width": v["image"].width, "height": v["image"].height,
                           "skew_angle": v["angle"], "words": v["words"]})
            _dump(set_dir / "set.json", s)
            manifest.append({"set_id": s["set_id"], "template": template, "split": s["split"],
                             "n_discrepancies": len(s["discrepancies"])})
    _dump(out_dir / "manifest.json", manifest)
    return manifest
