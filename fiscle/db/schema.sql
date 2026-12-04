-- Fiscle storage. One "run" reconciles one PO with its GRN(s) and invoice(s).
CREATE TABLE IF NOT EXISTS suppliers (
    id         INTEGER PRIMARY KEY,
    gstin      TEXT UNIQUE,              -- the stable identity; names vary across invoices
    name       TEXT NOT NULL,
    state_code TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY,
    created_at       TEXT NOT NULL,      -- ISO timestamp of the reconciliation
    system           TEXT NOT NULL,      -- e.g. D or C+R
    ocr              TEXT NOT NULL,
    source           TEXT NOT NULL DEFAULT 'upload',   -- 'upload' or 'demo'
    supplier_id      INTEGER REFERENCES suppliers(id),
    po_reference     TEXT,
    status           TEXT NOT NULL,      -- 'ok' or 'needs_review'
    note             TEXT,
    n_documents      INTEGER NOT NULL DEFAULT 0,
    n_findings       INTEGER NOT NULL DEFAULT 0,      -- discrepancies only (INFO notes excluded)
    total_overbilled REAL NOT NULL DEFAULT 0          -- sum of positive pre-tax rupee impacts
);

CREATE TABLE IF NOT EXISTS documents (
    id            INTEGER PRIMARY KEY,
    run_id        INTEGER REFERENCES runs(id),
    filename      TEXT NOT NULL,
    stored_path   TEXT NOT NULL,         -- page image used for OCR
    uploaded_at   TEXT NOT NULL,
    doc_type      TEXT,                  -- PO / GRN / INVOICE once read
    document_no   TEXT,
    po_reference  TEXT,
    doc_date      TEXT,                  -- ISO date printed on the document
    supplier_id   INTEGER REFERENCES suppliers(id),
    subtotal      REAL, cgst REAL, sgst REAL, igst REAL, grand_total REAL
);

CREATE TABLE IF NOT EXISTS line_items (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    line_no     INTEGER NOT NULL,
    item_name   TEXT,
    sku_id      TEXT,
    match_score REAL,
    quantity    REAL,
    unit        TEXT,
    rate        REAL,
    line_total  REAL,
    gst_rate    INTEGER
);

CREATE TABLE IF NOT EXISTS findings (
    id           INTEGER PRIMARY KEY,
    run_id       INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    document_id  INTEGER REFERENCES documents(id),
    type         TEXT NOT NULL,
    severity     TEXT NOT NULL,          -- high / medium / low / info
    sku_id       TEXT,
    line_no      INTEGER,
    doc_no       TEXT,
    expected     TEXT,
    actual       TEXT,
    rupee_impact REAL NOT NULL DEFAULT 0,
    unit         TEXT,
    explanation  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_findings_run ON findings(run_id);
CREATE INDEX IF NOT EXISTS idx_documents_run ON documents(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_supplier ON runs(supplier_id);
