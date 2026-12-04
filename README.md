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

## Architecture, training, evaluation, app
To be written in later stages.
