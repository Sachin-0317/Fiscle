import pandas as pd

from fiscle.evaluation.report import ORACLE, MATCHING, build_markdown


def write_results(path):
    cols = ["system", "quality", "templates", "n_set_runs", "field_f1", "match_acc", "disc_precision", "disc_recall"]
    rows = lambda systems: [[s, q, t, 3, 0.1234 + i * 0.001, 0.5, 0.25, 0.75] for i, s in enumerate(systems)
                            for q, t in (("all", "all"), ("clean", "unseen (T4-5)"), ("noisy", "seen templates"))]
    pd.DataFrame(rows(["A", "B", "C", "A+R", "B+R", "C+R"]), columns=cols).to_csv(path / "eval_ABCARBRCR_doctr.csv", index=False)
    pd.DataFrame(rows(["A", "B", "C", "D", "A+R", "B+R", "C+R"]), columns=cols).to_csv(
        path / "eval_ABCDARBRCR_doctr_holdout.csv", index=False)
    pd.DataFrame([{"type": "ALL", "injected": 7, "found_correct": 7, "false_alarms": 0, "missed": 0, "precision": 1.0,
                   "recall": 1.0}]).to_csv(path / ORACLE, index=False)
    pd.DataFrame([{"matcher": "toy matcher", "lines": 9, "accuracy": 0.987}]).to_csv(path / MATCHING, index=False)


def test_report_contains_every_section_and_only_numbers_from_the_files(tmp_path):
    write_results(tmp_path)
    text = build_markdown(tmp_path)
    for heading in ("## 1.", "## 2.", "### System D by scan quality", "## 3.", "## 4."):
        assert heading in text
    assert "D: LayoutLMv3 + embeddings + rule engine" in text and "toy matcher" in text and "0.987" in text
    assert "0.123" in text and "synthetic" in text
    d_section = text.split("### System D by scan quality")[1].split("## 3.")[0]
    assert d_section.index("clean") < d_section.index("noisy")                 # clean first, then skewed/noisy


def test_report_skips_optional_sections_when_files_are_missing(tmp_path):
    write_results(tmp_path)
    (tmp_path / ORACLE).unlink()
    (tmp_path / MATCHING).unlink()
    text = build_markdown(tmp_path)
    assert "## 3." not in text and "## 4." not in text and "## 2." in text
