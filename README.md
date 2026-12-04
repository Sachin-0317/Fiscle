# Fiscle

3-way reconciliation (PO ↔ GRN ↔ Invoice) for FMCG wholesalers. Deep learning extracts fields and matches products semantically; deterministic Python rules check arithmetic, GST and tolerances.

> **Data note:** the main dataset is synthetic. Results on synthetic data do not guarantee real-world performance.

## Status
Stage 0 (project setup) only. Sections below are filled in as stages land.

## Setup (Windows, PowerShell)
```powershell
cd E:\Fiscle
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

## Generate synthetic data (Stage 1)
PDF rendering uses headless Microsoft Edge through Playwright (WeasyPrint needs GTK, which is painful on Windows). Edge ships with Windows 11; if it is missing, run `playwright install chromium`.
```powershell
python scripts\generate_data.py --n 300          # writes data\synthetic\set_XXXX\...
python scripts\check_labels.py data\synthetic\set_0001 2_INVOICE --variant skewed   # box overlay PNG
pytest
```
Each set has a PO, a GRN and one or two invoices. Each document comes as a PDF plus `clean`, `skewed` and `noisy` JPEGs, each with `*.words.json` (word, pixel box, BIO label). `set.json` holds the document values and the list of injected discrepancies.
Templates 1-3 are used for training and seen-template testing; templates 4-5 are held out as unseen.
Word labels come from the clean PDF, before any skew or noise. Skew boxes are transformed with the same rotation matrix as the pixels; Augraphy noise does not move pixels.

## Baselines A and B and evaluation (Stage 2)
```powershell
python scripts\run_eval.py --systems A B              # all 156 test sets x 3 qualities (~30 min first time, OCR is cached)
python scripts\run_eval.py --systems A B --limit 3    # quick smoke run
python scripts\run_eval.py --systems A B --ocr tesseract   # needs Tesseract: winget install UB-Mannheim.TesseractOCR
```
- OCR: docTR (`db_mobilenet_v3_large` + `crnn_mobilenet_v3_small`, CPU) after a projection-profile deskew. OCR output is cached in `results\ocr_cache`; raw predictions go to `results\raw`.
- A = OCR + regex extraction + exact string match to the SKU master. B = same extraction + RapidFuzz match. Both use a naive reconciler (`fiscle\rules\baseline.py`) that does not convert units; the real rule engine arrives in Stage 5.
- The regex header keywords were written from templates 1-3 only, so templates 4-5 are genuinely unseen.
- Metrics: field-level F1 (multiset of doc type / field / value tuples), product-match accuracy (rows aligned by Hungarian assignment, then SKU id compared), discrepancy precision/recall on (type, SKU). Tables are written to `results\eval_*.csv` and `.md`.

## LayoutLMv3 extraction (Stage 3)
Training needs a GPU, so it runs on a free Colab T4. No trained-model metrics are reported until you have trained one.
```powershell
python scripts\build_layout_dataset.py                 # data\layoutlm\{train,test_seen,test_unseen}.jsonl (true words, boxes 0-1000, BIO labels)
python scripts\make_colab_bundle.py                    # fiscle_colab_bundle.zip -> upload to Google Drive
# open notebooks\train_layoutlmv3_colab.ipynb in Colab; download 'final' to checkpoints\layoutlmv3\final
python scripts\extract_one.py --model checkpoints\layoutlmv3\final --image data\synthetic\set_0001\2_INVOICE.clean.jpg
python scripts\eval_extraction.py --model checkpoints\layoutlmv3\final --limit 20
```
- Label sets: `small` (8 fields, start on template 1) and `full` (all 16 schema fields). Training uses the true words from Stage 1 on templates 1-3; templates 4-5 are never seen.
- `eval_extraction.py` reports OCR errors (word recall), extraction errors (entity F1 on the true words) and end-to-end field F1 (OCR words) in separate columns.
- The code path (dataset, training, save, load, inference) is tested on a tiny randomly initialised model in `tests\test_layout.py`; that test proves plumbing, not accuracy.

## Semantic SKU matching and unit conversion (Stage 4)
```powershell
python scripts\eval_matching.py                    # matcher ablation on the true item text of the test sets
python scripts\run_eval.py --systems C             # system C end to end (reuses the OCR cache)
```
- `fiscle\matching\normalize.py`: lower-casing, punctuation, canonical sizes ("1 L" = "1000ml") and a size parser.
- `fiscle\matching\matchers.py`: normalised RapidFuzz and `all-MiniLM-L6-v2` embedding matchers. When the text states a pack size, only SKUs with that size are candidates (a deterministic check, so "Amul Butter 500g" cannot match the 100g SKU).
- `fiscle\matching\units.py`: case/carton/box <-> pieces using the SKU master pack size, for quantities and rates; kg/litre are not convertible to pieces and raise an error.
- System C = OCR + regex extraction + embedding matching + the naive reconciler. Unit-aware reconciliation arrives with the rule engine (Stage 5).
- Thresholds in `configs\settings.yaml` were set from the train split only (see the comment there). The name variants are synthetic and come from six spelling styles, so 100% on them does not predict real-world accuracy.

## Rule engine (Stage 5)
```powershell
python scripts\eval_rules_oracle.py        # engine on the TRUE documents vs the injected discrepancies (no OCR)
pytest tests\test_rules.py
```
`fiscle\rules\engine.py` reconciles one PO with its GRN(s) and invoice(s) using deterministic rules only:
- `quantity.py`: PO vs GRN vs invoices in pieces (case <-> piece conversion), partial shipments, several invoices per PO summed. Billed more than received is `QTY_EXCESS`; billed for an item not on the GRN is `BILLED_NOT_RECEIVED`.
- `price.py`: invoice rate vs agreed PO rate per piece, within `tolerances.price_pct`.
- `totals.py`: line totals, subtotal and grand total within `tolerances.rounding_rupees`.
- `gst.py`: rate per HSN from the SKU master, CGST+SGST vs IGST from the supplier/buyer GSTIN state codes, tax arithmetic.
- `severity.py`: HIGH / MEDIUM / LOW / INFO from the finding type and rupee impact (`severity.*` in settings). The learned cause classifier is not built (first on the cut list).
Every finding has type, line, expected, actual, rupee impact (pre-tax, positive = overbilled), severity and a plain-language explanation. INFO findings (partial shipment, no GRN, unmatched line) are notes, not discrepancies.

## Full pipeline and evaluation (Stage 6)
All systems share one interface (`fiscle\pipeline\systems.py`): OCR -> extractor -> product matcher -> reconciler.

| system | extractor | product matcher | reconciler |
|---|---|---|---|
| A | regex | exact string | naive |
| B | regex | RapidFuzz | naive |
| C | regex | MiniLM embeddings | naive |
| D | LayoutLMv3 | MiniLM embeddings | full rule engine |
| A+R, B+R, C+R | as A, B, C | as A, B, C | full rule engine (ablation) |

The `+R` rows separate how much of the gain comes from the rule engine and how much from the extractor. System D needs a trained checkpoint; without one `run_eval.py` prints why it was skipped and reports nothing for it.

### Reproduce the results table
```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
python scripts\generate_data.py --n 300            # seeded (settings: seed), writes data\synthetic and the split manifest
python scripts\run_eval.py --systems A B C A+R B+R C+R          # first run OCRs ~1500 images with docTR (~40 min CPU), then cached
python scripts\run_eval.py --systems A B C D A+R B+R C+R        # adds D once checkpoints\layoutlmv3\final exists (Colab notebook)
```
**Scoring D honestly.** Datasets generated with the same seed share documents (same suppliers, numbers and items, rendered in different templates), so a checkpoint trained on one dataset memorises content from the other's test sets. When D was trained on `data\synthetic_v2`, score it with
```powershell
python scripts\run_eval.py --systems A B C D A+R B+R C+R --exclude-training-overlap data\synthetic_v2
```
which drops every test set whose content appears in that dataset's train or `test_seen` split (`results\eval_*_holdout.*`). The remainder is small, so read those numbers with wide error bars.

Outputs: `results\eval_<systems>_<ocr>.csv` and `.md` (split by quality clean/skewed/noisy and by seen vs unseen templates), `.manifest.json` (git commit, dataset hash, settings, systems run/skipped) and every raw prediction under `results\raw\<system>_<ocr>\<quality>\<set>.json`. `scripts\eval_rules_oracle.py` and `scripts\eval_matching.py` isolate the rule engine and the matchers from OCR.
Metrics are micro-averaged over the test sets; `n_set_runs` counts sets x qualities. The main dataset is synthetic.

## Storage, API, UI and analytics (Stage 7)
```powershell
python scripts\load_demo.py --n 80 --reset     # optional: reconcile generated sample sets into data\fiscle.db (source = demo)
streamlit run app\streamlit_app.py             # upload a PO + GRN + invoice, or pick a generated sample set; supplier dashboard
uvicorn fiscle.api.main:app                    # REST API, interactive docs at http://127.0.0.1:8000/docs
```
- **Which system runs:** D (LayoutLMv3 + embeddings + rule engine) when `checkpoints\layoutlmv3\final` exists, otherwise C+R. Override with `FISCLE_SYSTEM`. The Streamlit app and the API share one service layer (`fiscle\pipeline\service.py`) and one SQLite file (`data\fiscle.db`, or `FISCLE_DB`).
- **Storage** (`fiscle\db\schema.sql`): `suppliers` (identified by GSTIN), `runs`, `documents`, `line_items`, `findings`. A run is one PO with its GRN(s) and invoice(s).
- **API:** `POST /documents` (PDF/JPG/PNG, first page read), `POST /reconcile {"document_ids": [...]}`, `GET /runs`, `GET /runs/{id}/report`, `GET /analytics/{overview,suppliers,monthly,top-skus,errors}`.
- **Dashboard** (`fiscle\analytics\queries.py`): discrepancy rate per supplier, estimated pre-tax ₹ overbilled per month, most frequently mismatched SKUs, trend over time, breakdown by error type and a supplier reliability score. The score is `100 x (1 - (0.6 x discrepancy rate + 0.4 x min(overbilled % / 5, 1)))`, a heuristic whose weights live in `configs\settings.yaml`; suppliers with fewer than 3 reconciliations are marked low data.
- **Demo data is not evaluation data.** Runs loaded by `load_demo.py` are generated documents read by the real pipeline; the dashboard labels them as demo.
- **Misread numbers (applies to D and the `+R` systems, not the A-C baselines).** Running the pipeline on generated pages showed that docTR merges the rupee sign into about 5% of amounts as a stray leading character, and a leading digit turns a small amount into a huge false "overbilling". The rule engine therefore (1) *repairs* an amount only if dropping its first digit makes the document's own arithmetic consistent (`rules\repair.py`, each repair is reported as a note), (2) replaces price and quantity findings on a line whose quantity x rate disagrees with its own line total by a "please check" note, and (3) turns arithmetic or price errors larger than 50% / 100% of the expected amount (`plausibility` in settings) into a "please check" note, since such errors are far more likely misreads than billing slips. This trades recall on genuinely enormous errors for far fewer false alarms.
- **Identity and dates:** suppliers are matched by GSTIN within 3 edits or name similarity of at least 90%, because OCR makes one-character errors (a first run of the demo produced 21 "suppliers" from 12); the document type falls back to the document-number prefix when the title is unreadable; dates outside 2000 to next year are discarded as misreads.
- **Read the dashboard with its trust note:** it quotes the system's measured precision and recall from `results\eval_*.csv` (for D about 15% and 51% on held-out generated documents), so counts and ₹ amounts are indicative, not facts.
- Limits: one page per document, a PO/GRN/invoice group per reconciliation (grouping uploads by PO reference is left to the user), no authentication.

## Architecture, training, evaluation, app
To be written in later stages.
