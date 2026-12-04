import json
import subprocess
import sys

import pytest

from fiscle.config import ROOT
from fiscle.datagen.dataset import generate
from fiscle.datagen.sku import load_sku_master
from fiscle.extraction.labels import label_list
from fiscle.pipeline.systems import SYSTEM_NAMES, SystemUnavailable, build_system


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    generate(16, out, out / "sku_master.csv", seed=3)       # templates cycle: sets 1-3 and 9-11 use templates 1-3
    return out


@pytest.fixture(scope="module")
def master(data):
    return load_sku_master(data / "sku_master.csv")


def perfect_ocr(img):
    """The true words of the page, as if OCR were perfect (isolates pipeline logic from OCR errors)."""
    meta = json.loads(img.with_name(img.name.replace(".jpg", ".words.json")).read_text(encoding="utf-8"))
    return [{"text": w["text"], "box": w["box"]} for w in meta["words"]]


def seen_template_sets(data):
    out = []
    for d in sorted(data.glob("set_*")):
        s = json.loads((d / "set.json").read_text(encoding="utf-8"))
        if s["template"] in (1, 2, 3):                       # the regex extractor's header words come from these
            out.append(s)
    return out


def test_all_systems_share_one_interface(master, data, tmp_path):
    for name in ("A", "B", "C", "A+R", "B+R", "C+R"):
        system = build_system(name, master, "doctr", data, raw_dir=tmp_path, ocr=perfect_ocr)
        out = system.run_set("set_0001", "clean")
        assert system.name == name and set(out) == {"system", "set_id", "variant", "docs", "findings", "notes"}
        assert all("type" in f and "sku_id" in f for f in out["findings"])
        assert all(f["severity"] == "info" for f in out["notes"])
    with pytest.raises(ValueError, match="unknown system"):
        build_system("Z", master, "doctr", data)
    assert set(SYSTEM_NAMES) == {"A", "B", "C", "D", "A+R", "B+R", "C+R"}


def test_hybrid_rules_reproduce_ground_truth_with_perfect_ocr_on_seen_templates(master, data, tmp_path):
    """Regex extraction + embedding matching + full rule engine == injected discrepancies, set by set."""
    system = build_system("C+R", master, "doctr", data, raw_dir=tmp_path, ocr=perfect_ocr)
    injected = 0
    for s in seen_template_sets(data):
        out = system.run_set(s["set_id"], "clean")
        found = sorted((f["type"], f["sku_id"]) for f in out["findings"])
        truth = sorted((d["type"], d["sku_id"]) for d in s["discrepancies"])
        assert found == truth, s["set_id"]
        injected += len(truth)
    assert injected > 0, "the sampled sets should include at least one injected discrepancy"


def test_naive_baseline_is_weaker_than_the_rule_engine_on_the_same_extraction(master, data, tmp_path):
    naive = build_system("C", master, "doctr", data, raw_dir=tmp_path, ocr=perfect_ocr)
    full = build_system("C+R", master, "doctr", data, raw_dir=tmp_path, ocr=perfect_ocr)
    hit = lambda system: sum(len({(f["type"], f["sku_id"]) for f in system.run_set(s["set_id"], "clean")["findings"]}
                                 & {(d["type"], d["sku_id"]) for d in s["discrepancies"]})
                             for s in seen_template_sets(data))
    assert hit(full) >= hit(naive)


def test_raw_predictions_are_saved_and_deterministic(master, data, tmp_path):
    system = build_system("B+R", master, "doctr", data, raw_dir=tmp_path, ocr=perfect_ocr)
    first = system.run_set("set_0002", "clean")
    path = tmp_path / "B+R_doctr" / "clean" / "set_0002.json"
    saved = path.read_text(encoding="utf-8")
    assert json.loads(saved) == first
    system.run_set("set_0002", "clean")
    assert path.read_text(encoding="utf-8") == saved


def test_document_type_falls_back_to_the_document_number_prefix(master, data, tmp_path):
    from fiscle.pipeline.systems import Pipeline, _type_from_number
    assert [_type_from_number(n) for n in ("PO-2026-1711", "GRN/2026/9751", "inv-14207", "XYZ-1", None)] == \
        ["PO", "GRN", "INVOICE", None, None]
    untitled = {"doc_type": None, "document_no": "INV-14207", "lines": [], "gstins": []}
    system = Pipeline("X", lambda img, words: dict(untitled), build_system("C", master, "doctr", data)._matcher,
                      lambda docs: [], lambda img: [], data, "none", tmp_path)
    assert system.read_document(data / "set_0001" / "0_PO.clean.jpg")["doc_type"] == "INVOICE"


def test_system_d_without_checkpoint_is_unavailable_not_faked(master, data, tmp_path):
    with pytest.raises(SystemUnavailable, match="trained LayoutLMv3 checkpoint"):
        build_system("D", master, "doctr", data, checkpoint=tmp_path / "missing")


def test_run_eval_skips_d_and_exits_cleanly_without_inventing_numbers(data, tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_eval.py"), "--systems", "D", "--data", str(data),
                        "--checkpoint", str(tmp_path / "missing")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0
    assert "SKIPPED system D" in r.stdout and "Colab" in r.stdout and "nothing to report" in (r.stdout + r.stderr)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    """Random miniature LayoutLMv3: tests plumbing and robustness to garbage predictions, not accuracy."""
    transformers = pytest.importorskip("transformers")
    try:
        processor = transformers.LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
    except Exception as e:
        pytest.skip(f"LayoutLMv3 tokenizer unavailable: {e}")
    labels = label_list("full")
    cfg = transformers.LayoutLMv3Config(hidden_size=32, coordinate_size=4, shape_size=8, num_hidden_layers=2,
                                        num_attention_heads=2, intermediate_size=64, num_labels=len(labels),
                                        id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
                                        vocab_size=len(processor.tokenizer))
    path = tmp_path_factory.mktemp("tiny_d")
    transformers.LayoutLMv3ForTokenClassification(cfg).save_pretrained(path)
    processor.save_pretrained(path)
    return path


def test_system_d_runs_end_to_end_and_survives_garbage_predictions(master, data, tmp_path, tiny_checkpoint):
    system = build_system("D", master, "doctr", data, checkpoint=tiny_checkpoint, raw_dir=tmp_path, ocr=perfect_ocr)
    out = system.run_set("set_0001", "clean")
    assert set(out) == {"system", "set_id", "variant", "docs", "findings", "notes"} and len(out["docs"]) >= 3
    assert (tmp_path / "D_doctr" / "clean" / "set_0001.json").exists()
