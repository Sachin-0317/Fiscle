# Fiscle

**Three-way reconciliation (Purchase Order, Goods Receipt Note, Invoice) for FMCG wholesalers.**
Fiscle reads the three documents, matches products to a SKU master, checks quantity, price, units and GST, tags each
discrepancy with a severity and a plain-language explanation, and shows where each supplier leaks money.

It is a deep-learning project built on a hybrid design rule: **deep learning reads and matches** (LayoutLMv3 for field
extraction, MiniLM embeddings for product names), **deterministic Python decides** (arithmetic, GST, tolerances).

> **The main dataset is synthetic.** Every number below comes from generated documents, read by real OCR. Read
> [docs/limitations.md](docs/limitations.md) before trusting any figure, and [docs/results.md](docs/results.md) for the full tables.

## Results at a glance

Four systems on the same generated test documents (clean, skewed and noisy scans). D was trained on a different
dataset that shares some documents with the main test sets, so this table uses only the 35 test sets D has not seen
(33 injected discrepancies): small, so indicative only. Copied from `docs\results.md`; regenerate with `python scripts\make_report.py`.

| system | field F1 | product-match accuracy | discrepancy precision | discrepancy recall |
|---|---|---|---|---|
| A: OCR + regex + exact match | 0.392 | 0.022 | 0.118 | 0.061 |
| B: OCR + regex + RapidFuzz | 0.392 | 0.214 | 0.066 | 0.091 |
| C: OCR + regex + embeddings | 0.392 | 0.247 | 0.066 | 0.091 |
| **D: LayoutLMv3 + embeddings + rule engine** | **0.761** | **0.816** | **0.246** | **0.495** |

What to take from it: the layout model is far better than hand-written patterns, but even D reports mostly false alarms
(precision 0.25) because **OCR errors cascade into the arithmetic rules**, and accuracy falls on unseen layouts (field F1
0.96 on seen, 0.79 on unseen templates, clean scans). The rule engine alone reaches 273 of 273 injected discrepancies on
perfect input, which shows the rules agree with the generator, nothing more.

## Architecture

```mermaid
flowchart TD
    U["PO, GRN, invoice<br/>(PDF or scan)"] --> O["page image 120 dpi + deskew<br/>docTR OCR: words + boxes"]
    O --> X{extractor}
    X -->|"systems A, B, C"| R["regex + table headers"]
    X -->|"system D"| LM["LayoutLMv3<br/>token classification"]
    R --> M["SKU matching: exact / RapidFuzz / MiniLM<br/>+ pack-size check"]
    LM --> M
    M --> RE["rule engine: repair, quantity, price,<br/>totals, GST, severity"]
    RE --> FD["findings: type, line, expected, actual,<br/>rupee impact, explanation"]
    FD --> DB[("SQLite")]
    DB --> API["FastAPI"]
    DB --> UI["Streamlit: report + supplier dashboard"]
    subgraph data["Synthetic data (training and evaluation)"]
        direction LR
        T["Jinja2 templates"] --> E["Edge to PDF"] --> L["pdfplumber words + BIO labels"] --> V["clean / skewed / noisy"]
    end
    V -. "trains and tests" .-> LM
```

| layer | where | what it does |
|---|---|---|
| data generation | `fiscle\datagen` | templates, SKU master, injected discrepancies, exact word labels, scan noise |
| OCR | `fiscle\ocr` | deskew, docTR (Tesseract optional), cache, PDF/image page loader |
| extraction | `fiscle\extraction` | regex baseline, LayoutLMv3 dataset / training / inference, normalisation |
| matching | `fiscle\matching` | name normalisation, RapidFuzz, MiniLM embeddings, case / piece conversion |
| rules | `fiscle\rules` | the deterministic engine (below) |
| pipeline | `fiscle\pipeline` | systems A-D behind one interface, service layer used by API and UI |
| storage / analytics | `fiscle\db`, `fiscle\analytics` | SQLite, supplier scorecard, trends |
| evaluation | `fiscle\evaluation` | metrics, runner, leakage-free hold-out, report generator |
| interfaces | `fiscle\api`, `app` | FastAPI and Streamlit |

### The rule engine
`PO 500, GRN 470, invoice 480` becomes *"10 units of Cola 500ml billed but not received ... overbilled ₹100.00 before
tax"*, severity high. It checks: quantity across PO, GRN and all invoices of the PO in pieces (case to piece conversion,
partial shipments are not errors); price against the agreed rate per piece; line totals, subtotal and grand total within a
rounding tolerance; GST rate per HSN, CGST+SGST versus IGST from state codes, and tax arithmetic. Because OCR misreads
numbers, it also repairs a stray leading digit only when the document's own arithmetic proves it, sets aside
implausibly large errors as "please check" notes, and never turns a misread into a huge false overbilling.
All tolerances and thresholds are in `configs\settings.yaml`.

## Setup (Windows, PowerShell)

Requirements: Python 3.10 or 3.11, Git. Microsoft Edge (already on Windows 11) renders the PDFs through Playwright, so no GTK is needed.
```powershell
git clone <this repo> E:\Fiscle ; cd E:\Fiscle
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Optional: Tesseract for the weak-OCR baseline: `winget install UB-Mannheim.TesseractOCR`. A GPU is needed only to **train**
LayoutLMv3 (use the Colab notebook); everything else runs on CPU. Models (docTR, MiniLM, LayoutLMv3 tokenizer) download on first use.

## Usage

```powershell
# 1. generate the synthetic dataset (seeded; ~10 minutes) and eyeball the labels
python scripts\generate_data.py --n 300
python scripts\check_labels.py data\synthetic\set_0001 2_INVOICE --variant skewed

# 2. train LayoutLMv3 on a free Colab T4 (no GPU on the laptop)
python scripts\build_layout_dataset.py
python scripts\make_colab_bundle.py           # upload fiscle_colab_bundle.zip to Drive, run notebooks\train_layoutlmv3_colab.ipynb
# unzip the notebook's 'final' folder to checkpoints\layoutlmv3\final

# 3. evaluate (first run OCRs ~1500 images, about 40 minutes on CPU, then cached)
python scripts\run_eval.py --systems A B C A+R B+R C+R
python scripts\run_eval.py --systems A B C D A+R B+R C+R --exclude-training-overlap <folder D was trained on>
python scripts\eval_rules_oracle.py           # rule engine on perfect input
python scripts\eval_matching.py               # matchers on the true item text
python scripts\eval_extraction.py --model checkpoints\layoutlmv3\final --limit 20   # OCR vs extraction errors
python scripts\make_report.py                 # rewrites docs\results.md from the result files

# 4. run the app
python scripts\load_demo.py --n 80 --reset    # optional: demo history built from generated documents
streamlit run app\streamlit_app.py            # upload PO + GRN + invoice, or pick a sample set; supplier dashboard
uvicorn fiscle.api.main:app                   # REST API with interactive docs at http://127.0.0.1:8000/docs
```
The app uses system D when `checkpoints\layoutlmv3\final` exists and C+R otherwise (override with `FISCLE_SYSTEM`);
the database is `data\fiscle.db` (override with `FISCLE_DB`).

### Reproducibility
Data generation is seeded (`seed` in settings). Every evaluation writes `results\eval_*.csv/.md`, a `.manifest.json`
(git commit, dataset hash, settings, systems run or skipped) and each raw prediction under `results\raw\`. System D is
skipped, never faked, when no checkpoint exists. When D was trained on a dataset that shares documents with the test
sets, `--exclude-training-overlap` drops the overlapping test sets so D is not scored on content it memorised.

### API
`POST /documents` (PDF/JPG/PNG), `POST /reconcile {"document_ids": [...]}`, `GET /runs`, `GET /runs/{id}/report`,
`GET /analytics/{overview,suppliers,monthly,top-skus,errors}`.

### Dashboard
Discrepancy rate per supplier, estimated pre-tax ₹ overbilled per month, most frequently mismatched SKUs, trend over
time, breakdown by error type, and a reliability score `100 x (1 - (0.6 x discrepancy rate + 0.4 x min(overbilled % / 5, 1)))`
(a heuristic; weights in settings). It shows the system's measured precision and recall beside the numbers.

## Tests
```powershell
pytest                    # whole suite, about 30 minutes (it generates datasets and loads models)
pytest tests\test_rules.py tests\test_repair.py tests\test_db.py tests\test_app.py     # fast subset
```

## Project documents
* [docs/results.md](docs/results.md): all result tables, generated from the result files.
* [docs/limitations.md](docs/limitations.md): what is not done and what the numbers do not prove.
