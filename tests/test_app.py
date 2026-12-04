"""Headless Streamlit checks (no models are loaded: the dashboard and report pages only read the database)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from fiscle.db.repository import Database
from tests.test_db import add_run, f

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def run_app(db_path, page=None, **env):
    import os
    os.environ["FISCLE_DB"] = str(db_path)
    try:
        at = AppTest.from_file(APP, default_timeout=60).run()
        if page:
            at.sidebar.radio[0].set_value(page).run()
        return at
    finally:
        os.environ.pop("FISCLE_DB", None)


@pytest.fixture()
def populated(tmp_path):
    db = Database(tmp_path / "app.db")
    add_run(db, "Acme Traders", "33AAAAA0000A1Z1", "2026-01-10", 1000.0, [f("QTY_EXCESS", 100.0)], source="demo")
    add_run(db, "Acme Traders", "33AAAAA0000A1Z1", "2026-02-10", 1000.0, [f("PRICE_MISMATCH", 50.0, "S2", "medium")])
    add_run(db, "Beta Foods", "27BBBBB0000B1Z2", "2026-02-20", 2000.0, [])
    return tmp_path / "app.db"


def test_reconcile_page_renders_without_loading_models(tmp_path):
    at = run_app(tmp_path / "empty.db")
    assert not at.exception and at.title[0].value == "Reconcile documents"
    assert [b.label for b in at.button] == ["Run reconciliation"]


def test_dashboard_shows_scorecard_charts_and_demo_banner(populated):
    at = run_app(populated, "Supplier dashboard")
    assert not at.exception and at.title[0].value == "Supplier dashboard"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Reconciliations"] == "3" and metrics["Suppliers"] == "2"
    assert any("demo reconciliations" in i.value for i in at.info)
    names = [df.value["supplier"].tolist() for df in at.dataframe if "supplier" in df.value.columns]
    assert names and set(names[0]) == {"Acme Traders", "Beta Foods"} and names[0][0] == "Acme Traders"   # least reliable first
    assert at.sidebar.checkbox[0].label == "Include demo data"


def test_dashboard_can_hide_demo_data(populated):
    import os
    os.environ["FISCLE_DB"] = str(populated)
    try:
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.sidebar.radio[0].set_value("Supplier dashboard").run()
        at.sidebar.checkbox[0].uncheck().run()
        assert not at.exception and {m.label: m.value for m in at.metric}["Reconciliations"] == "2"
        assert not at.info
    finally:
        os.environ.pop("FISCLE_DB", None)


def test_empty_dashboard_explains_what_to_do(tmp_path):
    at = run_app(tmp_path / "empty2.db", "Supplier dashboard")
    assert not at.exception and any("No reconciliations yet" in w.value for w in at.warning)


def test_past_runs_page_opens_a_report_with_explanations(populated):
    import os
    os.environ["FISCLE_DB"] = str(populated)
    try:
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.sidebar.radio[0].set_value("Past reconciliations").run()
        assert not at.exception and at.title[0].value == "Past reconciliations"
        assert any("No discrepancies found" in s.value for s in at.success)          # newest run (id 3) is the clean one
        at.selectbox[0].set_value(2).run()                                            # run 2 has a price mismatch
        assert not at.exception
        text = " ".join(m.value for m in at.markdown)
        assert "PRICE_MISMATCH" in text and "PRICE_MISMATCH explained" in text
        assert {m.label: m.value for m in at.metric}["Discrepancies"] == "1"
    finally:
        os.environ.pop("FISCLE_DB", None)
