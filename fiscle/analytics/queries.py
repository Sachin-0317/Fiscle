"""Supplier leakage analytics over the stored runs. Every function returns a pandas DataFrame.

Definitions (all counts exclude INFO notes and runs that did not finish OK):
* discrepancy rate  = share of a supplier's reconciliations (PO sets) with at least one discrepancy;
* overbilled ₹      = sum of positive pre-tax rupee impacts (what the buyer would pay too much);
* overbilled %      = overbilled ₹ / invoiced subtotal of the same supplier;
* reliability score = 100 x (1 - penalty), penalty = w_rate x discrepancy rate + w_value x min(overbilled % / cap, 1).
  The weights and cap are heuristics set in configs/settings.yaml (`analytics`), not fitted to data.
"""
from __future__ import annotations

import pandas as pd

from fiscle.config import load_settings
from fiscle.db.repository import Database

DEFAULTS = {"weight_rate": 0.6, "weight_value": 0.4, "value_cap_pct": 5.0, "min_runs": 3}


def _params(cfg: dict | None = None) -> dict:
    return {**DEFAULTS, **((cfg or load_settings()).get("analytics") or {})}


def reliability_score(rate: float, overbilled_pct: float, p: dict) -> float:
    """0-100, higher is more reliable. See the module docstring for the formula."""
    penalty = p["weight_rate"] * rate + p["weight_value"] * min(overbilled_pct / p["value_cap_pct"], 1.0)
    return round(100 * (1 - min(max(penalty, 0.0), 1.0)), 1)


def _where(sources: tuple[str, ...] | None) -> tuple[str, list]:
    if not sources:
        return "r.status = 'ok'", []
    return f"r.status = 'ok' AND r.source IN ({','.join('?' * len(sources))})", list(sources)


def _frame(db: Database, sql: str, args: list | tuple = (), columns: list[str] | None = None) -> pd.DataFrame:
    """Query result as a DataFrame; `columns` keeps the shape when the result is empty."""
    with db.connect() as c:
        rows = [dict(r) for r in c.execute(sql, args).fetchall()]
    return pd.DataFrame(rows) if rows or columns is None else pd.DataFrame(columns=columns)


def supplier_scorecard(db: Database, sources: tuple[str, ...] | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """One row per supplier, worst reliability first."""
    p, (where, args) = _params(cfg), _where(sources)
    runs = _frame(db, f"""SELECT s.id AS supplier_id, s.name AS supplier, s.gstin, COUNT(r.id) AS runs,
                          SUM(r.n_findings > 0) AS runs_with_discrepancy, SUM(r.n_findings) AS discrepancies,
                          SUM(r.total_overbilled) AS overbilled
                          FROM suppliers s JOIN runs r ON r.supplier_id = s.id WHERE {where} GROUP BY s.id""", args)
    if runs.empty:
        return runs
    value = _frame(db, f"""SELECT r.supplier_id, COALESCE(SUM(d.subtotal), 0) AS invoiced_value
                           FROM runs r JOIN documents d ON d.run_id = r.id AND d.doc_type = 'INVOICE'
                           WHERE {where} GROUP BY r.supplier_id""", args, ["supplier_id", "invoiced_value"])
    lines = _frame(db, f"""SELECT r.supplier_id, COUNT(l.id) AS invoice_lines
                           FROM runs r JOIN documents d ON d.run_id = r.id AND d.doc_type = 'INVOICE'
                           JOIN line_items l ON l.document_id = d.id WHERE {where} GROUP BY r.supplier_id""",
                   args, ["supplier_id", "invoice_lines"])
    df = runs.merge(value, on="supplier_id", how="left").merge(lines, on="supplier_id", how="left")
    df = df.fillna({"invoiced_value": 0.0, "invoice_lines": 0})
    df["discrepancy_rate"] = df["runs_with_discrepancy"] / df["runs"]
    df["discrepancies_per_100_lines"] = df["discrepancies"] / df["invoice_lines"].where(df["invoice_lines"] > 0) * 100
    df["overbilled_pct"] = df["overbilled"] / df["invoiced_value"].where(df["invoiced_value"] > 0) * 100
    df["reliability_score"] = [reliability_score(r, 0.0 if pd.isna(v) else v, p)
                               for r, v in zip(df["discrepancy_rate"], df["overbilled_pct"])]
    df["low_data"] = df["runs"] < p["min_runs"]
    return df.sort_values(["reliability_score", "overbilled"], ascending=[True, False]).reset_index(drop=True)


def monthly_trend(db: Database, supplier_id: int | None = None, sources: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Per calendar month (invoice date, else upload date): runs, discrepancy rate and ₹ overbilled."""
    where, args = _where(sources)
    if supplier_id is not None:
        where, args = where + " AND r.supplier_id = ?", args + [supplier_id]
    df = _frame(db, f"""SELECT r.id, r.n_findings, r.total_overbilled,
                        COALESCE((SELECT MIN(d.doc_date) FROM documents d WHERE d.run_id = r.id AND d.doc_type = 'INVOICE'
                                  AND d.doc_date IS NOT NULL), substr(r.created_at, 1, 10)) AS run_date
                        FROM runs r WHERE {where}""", args)
    if df.empty:
        return pd.DataFrame(columns=["month", "runs", "runs_with_discrepancy", "discrepancy_rate", "overbilled"])
    df["month"] = df["run_date"].str.slice(0, 7)
    g = df.groupby("month").agg(runs=("id", "count"), runs_with_discrepancy=("n_findings", lambda s: int((s > 0).sum())),
                                overbilled=("total_overbilled", "sum")).reset_index()
    g["discrepancy_rate"] = g["runs_with_discrepancy"] / g["runs"]
    return g.sort_values("month").reset_index(drop=True)


def top_skus(db: Database, master: pd.DataFrame, n: int = 10, sources: tuple[str, ...] | None = None) -> pd.DataFrame:
    """The SKUs that most often appear in discrepancies."""
    where, args = _where(sources)
    df = _frame(db, f"""SELECT f.sku_id, COUNT(*) AS mismatches, SUM(MAX(f.rupee_impact, 0)) AS overbilled
                        FROM findings f JOIN runs r ON r.id = f.run_id
                        WHERE {where} AND f.severity != 'info' AND f.sku_id IS NOT NULL
                        GROUP BY f.sku_id ORDER BY mismatches DESC, overbilled DESC LIMIT ?""", args + [n])
    if df.empty:
        return df
    names = dict(zip(master["sku_id"], master["canonical_name"]))
    df.insert(1, "item", df["sku_id"].map(names).fillna("unknown"))
    return df


def error_breakdown(db: Database, supplier_id: int | None = None, sources: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Discrepancies by error type with count, share and ₹ overbilled."""
    where, args = _where(sources)
    if supplier_id is not None:
        where, args = where + " AND r.supplier_id = ?", args + [supplier_id]
    df = _frame(db, f"""SELECT f.type, COUNT(*) AS count, SUM(MAX(f.rupee_impact, 0)) AS overbilled
                        FROM findings f JOIN runs r ON r.id = f.run_id WHERE {where} AND f.severity != 'info'
                        GROUP BY f.type ORDER BY count DESC""", args)
    if not df.empty:
        df["share"] = df["count"] / df["count"].sum()
    return df


def overview(db: Database, sources: tuple[str, ...] | None = None) -> dict:
    """Headline numbers for the dashboard."""
    where, args = _where(sources)
    with db.connect() as c:
        row = c.execute(f"""SELECT COUNT(*) AS runs, COALESCE(SUM(n_findings > 0), 0) AS bad,
                            COALESCE(SUM(n_findings), 0) AS findings, COALESCE(SUM(total_overbilled), 0) AS overbilled
                            FROM runs r WHERE {where}""", args).fetchone()
        suppliers = c.execute(f"SELECT COUNT(DISTINCT supplier_id) FROM runs r WHERE {where}", args).fetchone()[0]
    return {"runs": row["runs"], "runs_with_discrepancy": row["bad"], "discrepancies": row["findings"],
            "overbilled": row["overbilled"], "suppliers": suppliers,
            "discrepancy_rate": row["bad"] / row["runs"] if row["runs"] else 0.0}
