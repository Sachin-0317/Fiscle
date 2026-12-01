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

## Architecture, data generation, training, evaluation, app
To be written in later stages.
