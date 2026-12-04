import json

from fiscle.evaluation.holdout import content_signature, drop_overlap


def make_set(supplier="Acme", doc_no="PO-1", qty=10, template=1):
    doc = lambda kind: {"doc_type": kind, "doc_no": doc_no if kind == "PO" else f"{kind}-9", "supplier": {"name": supplier},
                        "lines": [{"sku_id": "S1", "qty": qty, "rate": 5.0}], "template": template}
    return {"docs": [doc("PO"), doc("GRN"), doc("INVOICE")]}


def write_dataset(root, sets):
    """sets: list of (set_id, split, set_json)."""
    root.mkdir(parents=True)
    manifest = []
    for set_id, split, s in sets:
        (root / set_id).mkdir()
        (root / set_id / "set.json").write_text(json.dumps(s), encoding="utf-8")
        manifest.append({"set_id": set_id, "split": split, "template": 1})
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_signature_ignores_rendering_but_not_content():
    assert content_signature(make_set(template=1)) == content_signature(make_set(template=6))
    assert content_signature(make_set(qty=10)) != content_signature(make_set(qty=11))
    assert content_signature(make_set(supplier="A")) != content_signature(make_set(supplier="B"))


def test_drop_overlap_removes_sets_the_checkpoint_may_have_seen(tmp_path):
    mine = write_dataset(tmp_path / "v1", [("set_0001", "test_seen", make_set(qty=1)),
                                           ("set_0002", "test_unseen", make_set(qty=2)),
                                           ("set_0003", "test_unseen", make_set(qty=3)),
                                           ("set_0004", "test_unseen", make_set(qty=4))])
    write_dataset(tmp_path / "v2", [("set_0001", "train", make_set(qty=2, template=6)),         # same content as v1 set 2
                                    ("set_0002", "test_seen", make_set(qty=3, template=8)),     # validation set: also excluded
                                    ("set_0003", "test_unseen", make_set(qty=4, template=4)),   # never seen by a checkpoint: kept
                                    ("set_0004", "train", make_set(qty=99))])
    kept, dropped = drop_overlap(mine, tmp_path / "v1", [tmp_path / "v2"])
    assert [m["set_id"] for m in kept] == ["set_0001", "set_0004"] and dropped == 2
    kept, dropped = drop_overlap(mine, tmp_path / "v1", [])
    assert len(kept) == 4 and dropped == 0
