"""SQLite repository: all SQL for writing and reading runs, documents, line items and findings."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

SCHEMA = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def plausible_date(iso: str | None) -> str | None:
    """OCR sometimes misreads a year ('2926'); a date outside 2000 .. next year is not stored (the run's upload
    date is used instead)."""
    try:
        year = int((iso or "")[:4])
    except ValueError:
        return None
    return iso if 2000 <= year <= datetime.now().year + 1 else None


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn = self._open() if self.path == ":memory:" else None
        with self.connect() as c:
            c.executescript(SCHEMA)

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = self._memory_conn or self._open()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if conn is not self._memory_conn:
                conn.close()

    # ---------------------------------------------------------------- writes
    def upsert_supplier(self, gstin: str | None, name: str | None) -> int | None:
        """Find or create a supplier. OCR makes one-character errors in GSTINs and names, so an exact match is
        tried first and then a close one: GSTINs within 3 edits, or names at least 90% similar. The first spelling
        seen is kept as the supplier's name (a noisy later reading never renames it)."""
        if not gstin and not name:
            return None
        with self.connect() as c:
            rows = c.execute("SELECT id, gstin, name FROM suppliers").fetchall()
            best, best_score = None, 0.0
            for r in rows:
                if gstin and r["gstin"] == gstin:
                    return r["id"]
                score = 0.0
                if gstin and r["gstin"] and Levenshtein.distance(gstin, r["gstin"]) <= 3:
                    score = 100.0 - Levenshtein.distance(gstin, r["gstin"])
                if name and r["name"]:
                    similarity = fuzz.ratio(name.casefold(), r["name"].casefold())
                    if similarity >= 90:
                        score = max(score, similarity)
                if score > best_score:
                    best, best_score = r["id"], score
            if best is not None:
                return best
            return c.execute("INSERT INTO suppliers (gstin, name, state_code) VALUES (?, ?, ?)",
                             (gstin, name or gstin, gstin[:2] if gstin else None)).lastrowid

    def add_document(self, filename: str, stored_path: str) -> int:
        with self.connect() as c:
            return c.execute("INSERT INTO documents (filename, stored_path, uploaded_at) VALUES (?, ?, ?)",
                             (filename, stored_path, _now())).lastrowid

    def get_document(self, document_id: int) -> dict | None:
        with self.connect() as c:
            row = c.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return dict(row) if row else None

    def create_run(self, system: str, ocr: str, source: str = "upload", created_at: str | None = None) -> int:
        with self.connect() as c:
            return c.execute("INSERT INTO runs (created_at, system, ocr, source, status) VALUES (?, ?, ?, ?, 'ok')",
                             (created_at or _now(), system, ocr, source)).lastrowid

    def save_extraction(self, document_id: int, run_id: int, parsed: dict, supplier_id: int | None) -> None:
        """Store what was read from one document and replace its line items."""
        with self.connect() as c:
            c.execute("""UPDATE documents SET run_id=?, doc_type=?, document_no=?, po_reference=?, doc_date=?,
                         supplier_id=?, subtotal=?, cgst=?, sgst=?, igst=?, grand_total=? WHERE id=?""",
                      (run_id, parsed.get("doc_type"), parsed.get("document_no"), parsed.get("po_reference"),
                       plausible_date(parsed.get("date")), supplier_id, parsed.get("subtotal"), parsed.get("cgst"), parsed.get("sgst"),
                       parsed.get("igst"), parsed.get("grand_total"), document_id))
            c.execute("DELETE FROM line_items WHERE document_id = ?", (document_id,))
            c.executemany("""INSERT INTO line_items (document_id, line_no, item_name, sku_id, match_score, quantity,
                              unit, rate, line_total, gst_rate) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                          [(document_id, i, l.get("item_name"), l.get("sku_id"), l.get("match_score"), l.get("quantity"),
                            l.get("unit"), l.get("rate"), l.get("line_total"), l.get("gst_rate"))
                           for i, l in enumerate(parsed.get("lines", []), 1)])

    def add_findings(self, run_id: int, findings: list[dict], doc_ids_by_no: dict[str, int]) -> None:
        with self.connect() as c:
            c.executemany("""INSERT INTO findings (run_id, document_id, type, severity, sku_id, line_no, doc_no,
                             expected, actual, rupee_impact, unit, explanation) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                          [(run_id, doc_ids_by_no.get(f.get("doc_no")), f["type"], f.get("severity") or "medium",
                            f.get("sku_id"), f.get("line"), f.get("doc_no"),
                            None if f.get("expected") is None else str(f["expected"]),
                            None if f.get("actual") is None else str(f["actual"]),
                            float(f.get("rupee_impact") or 0.0), f.get("unit"), f["explanation"]) for f in findings])

    def finish_run(self, run_id: int, supplier_id: int | None, po_reference: str | None, status: str,
                   note: str | None) -> None:
        with self.connect() as c:
            real = c.execute("SELECT COUNT(*) n, COALESCE(SUM(MAX(rupee_impact, 0)), 0) overbilled FROM findings "
                             "WHERE run_id = ? AND severity != 'info'", (run_id,)).fetchone()
            ndocs = c.execute("SELECT COUNT(*) FROM documents WHERE run_id = ?", (run_id,)).fetchone()[0]
            c.execute("""UPDATE runs SET supplier_id=?, po_reference=?, status=?, note=?, n_documents=?, n_findings=?,
                         total_overbilled=? WHERE id=?""",
                      (supplier_id, po_reference, status, note, ndocs, real["n"], real["overbilled"], run_id))

    # ---------------------------------------------------------------- reads
    def list_runs(self, limit: int = 100) -> list[dict]:
        with self.connect() as c:
            rows = c.execute("""SELECT r.*, s.name AS supplier_name FROM runs r LEFT JOIN suppliers s ON s.id = r.supplier_id
                                ORDER BY r.id DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_report(self, run_id: int) -> dict | None:
        """Everything about one run: the run, its documents with line items, and its findings (worst first)."""
        with self.connect() as c:
            run = c.execute("""SELECT r.*, s.name AS supplier_name, s.gstin AS supplier_gstin FROM runs r
                               LEFT JOIN suppliers s ON s.id = r.supplier_id WHERE r.id = ?""", (run_id,)).fetchone()
            if run is None:
                return None
            docs = [dict(d) for d in c.execute("SELECT * FROM documents WHERE run_id = ? ORDER BY id", (run_id,))]
            for d in docs:
                d["lines"] = [dict(l) for l in c.execute("SELECT * FROM line_items WHERE document_id = ? ORDER BY line_no",
                                                         (d["id"],))]
            findings = [dict(f) for f in c.execute(
                """SELECT * FROM findings WHERE run_id = ? ORDER BY
                   CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 WHEN 'low' THEN 2 ELSE 3 END,
                   ABS(rupee_impact) DESC, id""", (run_id,))]
        return {"run": dict(run), "documents": docs, "findings": findings}
