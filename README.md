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

## Architecture, training, evaluation, app
To be written in later stages.
