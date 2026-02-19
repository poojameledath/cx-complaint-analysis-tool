# Customer Complaint Analysis Tool

A small Python tool that cleans customer complaint CSVs, extracts recurring themes, and outputs a structured summary report. Built as a Samsung technical assignment.

---

## Features

- Auto-detects the complaint text column
- Handles encoding issues (utf-8, utf-8-sig, latin-1)
- Validates and rejects bad rows without crashing
- Cleans and normalizes complaint text
- Masks PII (emails, phone numbers) and pseudonymizes customer IDs
- Removes exact and near-duplicate complaints
- Extracts themes using TF-IDF + KMeans clustering
- Outputs 5 structured files for review and audit

---

## Requirements

- Python 3.10 or higher
- See `requirements.txt` for dependencies

---

## Installation

```bash
# 1. Clone or download this repo, then navigate to the folder
cd complaint-tool

# 2. (Optional but recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Run with demo data (no CSV needed)
```bash
python complaint_tool.py --demo
```

### Run with your own CSV
```bash
python complaint_tool.py --input data.csv --outdir outputs
```

### All available options
```bash
python complaint_tool.py \
  --input data.csv \
  --outdir outputs \
  --text_col "Customer Feedback" \
  --date_col "submission_date" \
  --n_clusters 8 \
  --near_dup_threshold 0.90 \
  --chunksize 1000
```

| Flag | Default | Description |
|------|---------|-------------|
| `--input` | required | Path to input CSV file |
| `--outdir` | `outputs` | Folder to write results to |
| `--text_col` | auto-detect | Column name for complaint text |
| `--date_col` | auto-detect | Column name for submission date |
| `--n_clusters` | `8` | Number of themes to extract |
| `--near_dup_threshold` | `0.90` | Cosine similarity cutoff for near-duplicates |
| `--chunksize` | None | Read CSV in chunks (for large files) |
| `--demo` | False | Generate synthetic data and run pipeline |

---

## Output Files

All files are written to the `--outdir` folder (default: `outputs/`).

| File | Description |
|------|-------------|
| `cleaned_complaints.csv` | Cleaned and masked complaints with theme assignments |
| `themes.json` | Extracted themes with keywords and complaint counts |
| `summary.txt` | Human-readable report with top themes and sample complaints |
| `rejection_log.csv` | Rows that failed validation with reason codes |
| `audit_log.jsonl` | Append-only run log with metrics and timestamps |

---

## Pipeline Overview

```
CSV Input
   │
   ├─ 1. Ingestion        → Load CSV, fix encoding, normalize column names
   ├─ 2. Validation       → Reject empty/short rows, parse dates
   ├─ 3. Cleaning         → Lowercase, remove URLs/noise, expand contractions
   ├─ 4. PII Masking      → Mask emails & phones, hash customer IDs
   ├─ 5. Deduplication    → Remove exact & near-duplicate complaints
   ├─ 6. Theme Extraction → TF-IDF vectorization + KMeans clustering
   └─ 7. Export           → Write all 5 output files
```

---

## Example Output (summary.txt)

```
============================================================
  CUSTOMER COMPLAINT ANALYSIS SUMMARY
  Generated: 2024-01-15 14:10:59 UTC
============================================================

  Total rows loaded:        22
  Rows rejected (invalid):  2
  Exact duplicates removed: 0
  Near-dups removed:        0
  Rows after cleaning:      20

------------------------------------------------------------
  TOP THEMES
------------------------------------------------------------

  #1 — battery / hours / phone
       Complaints: 6
       Keywords:   battery, hours, phone, drain, charging, fast, dies, overnight
       Samples:
         - my phone battery drains super fast, cannot even last half a day...
```

---

## Project Structure

```
complaint-tool/
├── complaint_tool.py   # Main tool (single file)
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── outputs/            # Generated after running the tool
    ├── cleaned_complaints.csv
    ├── themes.json
    ├── summary.txt
    ├── rejection_log.csv
    └── audit_log.jsonl
```

---

## Troubleshooting

**`python` not found** → try `python3` instead

**`pip` not found** → try `python -m pip install -r requirements.txt`

**Permission error on Windows** → add `--user` flag: `pip install -r requirements.txt --user`

**`ModuleNotFoundError`** → dependencies not installed, re-run `pip install -r requirements.txt`

**No usable text column found** → use `--text_col "Your Column Name"` to specify it manually