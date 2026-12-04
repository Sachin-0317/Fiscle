"""Fiscle UI: reconcile a PO + GRN + invoice and review the findings, or browse supplier analytics.

Run:  streamlit run app\\streamlit_app.py       (set FISCLE_DB to use a different database file)
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fiscle.analytics import queries  # noqa: E402
from fiscle.config import ROOT, load_settings  # noqa: E402
from fiscle.datagen.sku import load_sku_master  # noqa: E402
from fiscle.db.repository import Database  # noqa: E402
from fiscle.rules.common import inr  # noqa: E402

CFG = load_settings()
DB_PATH = Path(os.environ.get("FISCLE_DB") or ROOT / CFG["paths"]["db"])
DATA_DIR = ROOT / CFG["paths"]["synthetic_dir"]
SEVERITY_ICON = {"high": "🔴 high", "medium": "🟠 medium", "low": "🟡 low", "info": "⚪ info"}
SYSTEM_TEXT = {"D": "D: LayoutLMv3 + embeddings + rule engine", "C+R": "C+R: regex + embeddings + rule engine (fallback)"}

st.set_page_config(page_title="Fiscle", page_icon="🧾", layout="wide")


@st.cache_resource
def _database(path: str) -> Database:
    return Database(path)


def get_db() -> Database:
    return _database(str(DB_PATH))          # keyed by path so a different FISCLE_DB never reuses a stale connection


@st.cache_resource(show_spinner="Loading OCR and models (first run only)...")
def _service(path: str):
    from fiscle.pipeline.runtime import build_default_service
    return build_default_service(path)


def get_service():
    return _service(str(DB_PATH))


@st.cache_data
def get_master() -> pd.DataFrame:
    return load_sku_master(ROOT / CFG["paths"]["sku_master"])


def active_system() -> str:
    return os.environ.get("FISCLE_SYSTEM") or ("D" if (ROOT / "checkpoints/layoutlmv3/final/config.json").exists() else "C+R")


def measured_quality(system: str) -> dict | None:
    """The system's overall results from the evaluation files (held-out run first); None if never evaluated."""
    for pattern in ("eval_*_holdout.csv", "eval_*_doctr.csv"):
        for path in sorted((ROOT / "results").glob(pattern)):
            df = pd.read_csv(path).rename(columns={"n_docs_sets": "n_set_runs"})     # older files used the old column name
            row = df[(df["system"] == system) & (df["quality"] == "all") & (df["templates"] == "all")]
            if not row.empty:
                return {**row.iloc[0].to_dict(), "file": path.name}
    return None


def sample_sets() -> list[str]:
    manifest = DATA_DIR / "manifest.json"
    if not manifest.exists():
        return []
    return [m["set_id"] for m in json.loads(manifest.read_text(encoding="utf-8")) if m["split"] != "train"]


# ------------------------------------------------------------------ report view
def render_report(rep: dict) -> None:
    run, findings = rep["run"], rep["findings"]
    real = [f for f in findings if f["severity"] != "info"]
    notes = [f for f in findings if f["severity"] == "info"]
    st.subheader(f"Reconciliation report #{run['id']}")
    if run["status"] != "ok":
        st.warning(f"Needs review: {run['note'] or run['status']}")
    c = st.columns(4)
    c[0].metric("Documents read", run["n_documents"])
    c[1].metric("Discrepancies", len(real))
    c[2].metric("High severity", sum(f["severity"] == "high" for f in real))
    c[3].metric("Estimated overbilled (pre-tax)", inr(run["total_overbilled"]))
    st.caption(f"Supplier: {run['supplier_name'] or 'not read'} | PO: {run['po_reference'] or 'not read'} | "
               f"system {run['system']} with {run['ocr']} OCR | source: {run['source']}")

    if not real:
        st.success("No discrepancies found.")
    else:
        names = dict(zip(get_master()["sku_id"], get_master()["canonical_name"]))
        table = pd.DataFrame([{"Severity": SEVERITY_ICON.get(f["severity"], f["severity"]), "Type": f["type"],
                               "Item": names.get(f["sku_id"], ""), "Document": f["doc_no"] or "", "Line": f["line_no"],
                               "Expected": f["expected"], "Actual": f["actual"],
                               "₹ impact": inr(f["rupee_impact"])} for f in real])
        st.dataframe(table, width="stretch", hide_index=True)
        st.markdown("**Why each finding was raised**")
        for f in real:
            st.markdown(f"- {SEVERITY_ICON.get(f['severity'])} **{f['type']}**: {f['explanation']}")
    if notes:
        with st.expander(f"Notes, not discrepancies ({len(notes)})"):
            for f in notes:
                st.markdown(f"- {f['explanation']}")

    st.markdown("**What was read from each document**")
    for d in rep["documents"]:
        with st.expander(f"{d['doc_type'] or 'UNREADABLE'} {d['document_no'] or ''}  ({d['filename']})"):
            left, right = st.columns([3, 2])
            left.write({"date": d["doc_date"], "PO reference": d["po_reference"], "subtotal": d["subtotal"],
                        "CGST": d["cgst"], "SGST": d["sgst"], "IGST": d["igst"], "grand total": d["grand_total"]})
            if d["lines"]:
                left.dataframe(pd.DataFrame(d["lines"]).drop(columns=["id", "document_id"]),
                               width="stretch", hide_index=True)
            if Path(d["stored_path"]).exists():
                right.image(d["stored_path"], width="stretch")


# ------------------------------------------------------------------ pages
def page_reconcile() -> None:
    st.title("Reconcile documents")
    system = active_system()
    st.caption(f"System: {SYSTEM_TEXT.get(system, system)}. Upload one PO, its goods receipt note and the invoice(s) "
               "for that PO. Only the first page of a PDF is read.")
    tab_upload, tab_sample = st.tabs(["Upload files", "Use a generated sample set"])
    files = tab_upload.file_uploader("PO, GRN and invoice(s)", type=["pdf", "jpg", "jpeg", "png"], accept_multiple_files=True)
    sets = sample_sets()
    sample = variant = None
    if sets:
        sample = tab_sample.selectbox("Sample set (PO + GRN + invoice)", sets)
        variant = tab_sample.radio("Scan quality", ["pdf", "clean", "skewed", "noisy"], horizontal=True,
                                   format_func=lambda v: {"pdf": "Original PDF"}.get(v, f"{v.title()} scan (JPG)"))
    else:
        tab_sample.info("No generated documents found. Run: python scripts\\generate_data.py --n 300")

    if st.button("Run reconciliation", type="primary"):
        try:
            service = get_service()
            with st.spinner("Reading documents (OCR + layout model) and checking them..."):
                ids = []
                if files:
                    ids = [service.save_upload(f.name, f.getvalue()) for f in files]
                elif sample:
                    folder = DATA_DIR / sample
                    if variant == "pdf":
                        ids = [service.save_upload(p.name, p.read_bytes()) for p in sorted(folder.glob("*.pdf"))]
                    else:
                        ids = [service.register_image(f"{sample}_{p.name}", p)
                               for p in sorted(folder.glob(f"*.{variant}.jpg"))]
                if not ids:
                    st.error("Upload at least one document or choose a sample set.")
                    st.stop()
                # generated sample documents are labelled demo so the dashboard never mixes them with real uploads
                st.session_state["run_id"] = service.reconcile(ids, source="upload" if files else "demo")
        except ValueError as e:
            st.error(str(e))
    if "run_id" in st.session_state:
        render_report(get_db().get_report(st.session_state["run_id"]))


def page_dashboard() -> None:
    st.title("Supplier dashboard")
    db = get_db()
    all_runs = db.list_runs(100000)
    n_demo = sum(r["source"] == "demo" for r in all_runs)
    include_demo = st.sidebar.checkbox("Include demo data", value=True) if n_demo else True
    sources = None if include_demo else ("upload",)
    if n_demo and include_demo:
        st.info(f"Includes {n_demo} demo reconciliations built from generated sample documents. They show how the "
                "dashboard works; they are not real supplier data and not evaluation results.")
    with st.expander("How far to trust these numbers"):
        q = measured_quality(active_system())
        if q:
            st.markdown(
                f"System **{q['system']}** was measured on generated test documents ({q['n_set_runs']} set-runs, three scan "
                f"qualities; `{q['file']}`): of the discrepancies it reports, about **{q['disc_precision']:.0%}** were real "
                f"(precision), and it caught about **{q['disc_recall']:.0%}** of the real ones (recall). So counts and ₹ amounts "
                "here are indicative: they include false alarms from misread scans and miss some real discrepancies. "
                "The main dataset is synthetic.")
        else:
            st.markdown("This system has not been evaluated yet, so no accuracy figure is available. Run "
                        "`python scripts\\run_eval.py` to measure it.")
    ov = queries.overview(db, sources)
    if ov["runs"] == 0:
        st.warning("No reconciliations yet. Reconcile documents on the other page, or load demo history with "
                   "`python scripts\\load_demo.py --n 80`.")
        return
    c = st.columns(4)
    c[0].metric("Reconciliations", ov["runs"])
    c[1].metric("Suppliers", ov["suppliers"])
    c[2].metric("With a discrepancy", f"{ov['discrepancy_rate']:.0%}")
    c[3].metric("Estimated overbilled (pre-tax)", inr(ov["overbilled"]))

    score = queries.supplier_scorecard(db, sources)
    st.subheader("Supplier reliability")
    st.caption("Reliability score = 100 x (1 - penalty); the penalty mixes the share of reconciliations with a discrepancy and "
               "the overbilled share of invoiced value (weights in settings, a heuristic). Suppliers with fewer than "
               f"{queries.DEFAULTS['min_runs']} reconciliations are marked low data.")
    view = score.assign(**{"discrepancy rate": score["discrepancy_rate"] * 100, "overbilled ₹": score["overbilled"],
                           "overbilled %": score["overbilled_pct"], "per 100 lines": score["discrepancies_per_100_lines"]})
    st.dataframe(view[["supplier", "runs", "discrepancy rate", "per 100 lines", "overbilled ₹", "overbilled %",
                       "reliability_score", "low_data"]],
                 width="stretch", hide_index=True,
                 column_config={"discrepancy rate": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                                "reliability_score": st.column_config.ProgressColumn("reliability", format="%.0f",
                                                                                     min_value=0, max_value=100),
                                "overbilled ₹": st.column_config.NumberColumn(format="₹%.0f"),
                                "overbilled %": st.column_config.NumberColumn(format="%.1f%%"),
                                "per 100 lines": st.column_config.NumberColumn(format="%.1f")})
    a, b = st.columns(2)
    a.markdown("**Discrepancy rate by supplier**")
    a.bar_chart(score.set_index("supplier")["discrepancy_rate"])
    b.markdown("**Estimated ₹ overbilled by supplier**")
    b.bar_chart(score.set_index("supplier")["overbilled"])

    st.subheader("Trend and error types")
    choice = st.selectbox("Supplier", ["All suppliers"] + list(score["supplier"]))
    sid = None if choice == "All suppliers" else int(score.loc[score["supplier"] == choice, "supplier_id"].iloc[0])
    trend = queries.monthly_trend(db, sid, sources)
    a, b = st.columns(2)
    a.markdown("**₹ overbilled per month**")
    a.bar_chart(trend.set_index("month")["overbilled"])
    b.markdown("**Discrepancy rate per month**")
    b.line_chart(trend.set_index("month")["discrepancy_rate"])
    errors = queries.error_breakdown(db, sid, sources)
    a, b = st.columns(2)
    a.markdown("**Breakdown by error type**")
    if errors.empty:
        a.write("No discrepancies.")
    else:
        a.bar_chart(errors.set_index("type")["count"])
    b.markdown("**Most frequently mismatched SKUs**")
    skus = queries.top_skus(db, get_master(), 10, sources)
    b.dataframe(skus.rename(columns={"overbilled": "overbilled ₹"}) if not skus.empty else skus,
                width="stretch", hide_index=True)


def page_runs() -> None:
    st.title("Past reconciliations")
    runs = get_db().list_runs(200)
    if not runs:
        st.info("Nothing here yet.")
        return
    st.dataframe(pd.DataFrame(runs)[["id", "created_at", "source", "system", "status", "supplier_name", "po_reference",
                                     "n_documents", "n_findings", "total_overbilled"]],
                 width="stretch", hide_index=True)
    pick = st.selectbox("Open report", [r["id"] for r in runs])
    render_report(get_db().get_report(pick))


PAGES = {"Reconcile documents": page_reconcile, "Supplier dashboard": page_dashboard, "Past reconciliations": page_runs}
choice = st.sidebar.radio("Fiscle", list(PAGES))
st.sidebar.caption("3-way reconciliation of PO, GRN and invoice. The main dataset is synthetic.")
PAGES[choice]()
