# PhishGuard Research Edition

URL-based phishing detection with honest evaluation, calibration,
selective prediction, and explainability.

## Install

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

Start the web application with the project environment:

```powershell
.\\.venv\\Scripts\\python.exe run_web.py
```

On the Scanner page, select **Open camera** and allow camera access, or upload a
JPEG, PNG, or WebP QR image up to 8 MB. Camera scanning is available on localhost
or HTTPS; decoded URLs go through the same URL validation and phishing analysis
as manual scans. If an image or camera frame contains multiple QR codes, each
decoded value is checked and its result is shown separately.

Convert an Excel workbook to CSV (the first worksheet is used by default):

```powershell
.\\.venv\\Scripts\\python.exe excel_to_csv.py data\\raw\\dataset.xlsx
```

Specify a different output path or worksheet with `--output` and `--sheet`.

Train the URL classifier using QR-code image folders named `benign` and
`malicious` in Downloads (ZIP archives are also supported):

```powershell
.\.venv\Scripts\python.exe run.py train-qr
```

The command reads images from those folders (including nested folders), decodes HTTP(S) QR
payloads, and maps benign to legitimate (`1`) and malicious to phishing (`0`).
It saves the decoded URL dataset to `data/processed/qr_codes.parquet` and
re-trains the existing URL models used by QR scans. Alternate archive paths can
be supplied with `--benign-data` and `--malicious-data`.

## Interpreting scan results

Scores with a phishing probability of 50% or higher are labeled phishing.
Scores from 20% to under 50% are sent for manual review rather than being
shown as legitimate. Lower scores are still model estimates and do not prove
that a website is safe. A separate rule flags one-edit lookalike domains for
selected well-known brands as phishing, even when the model score is low.

## Data and model training

The training rows come directly from `data/raw/Mapping_File.xlsx`.
`Data_Dictionary.xlsx` documents the feature definitions; it does not contain
per-URL training labels. Validation maps the source labels to `0 = phishing`
and `1 = legitimate`, then saves the processed dataset for training. Run:

```powershell
.\\.venv\\Scripts\\python.exe run.py validate
.\\.venv\\Scripts\\python.exe run.py train
```