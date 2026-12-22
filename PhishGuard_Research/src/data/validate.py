import pandas as pd
from src.config import CONFIG, ROOT

def load_and_validate() -> pd.DataFrame:
    raw_path = ROOT / CONFIG["paths"]["raw_data"]
    if raw_path.suffix.lower() in {".xlsx", ".xlsm"}:
        df = pd.read_excel(raw_path, engine="openpyxl")
    elif raw_path.suffix.lower() == ".csv":
        df = pd.read_csv(raw_path, low_memory=False)
    else:
        raise ValueError(f"Unsupported dataset file type: {raw_path.suffix}")

    df.columns = df.columns.str.strip()
    tgt = CONFIG["columns"]["target"]
    url_col = CONFIG["columns"]["url"]

    if url_col not in df.columns and url_col.lower() in df.columns:
        df = df.rename(columns={url_col.lower(): url_col})

    assert tgt in df.columns, f"Missing target column {tgt}"
    assert url_col in df.columns, f"Missing URL column {url_col}"

    df = df.dropna(subset=[url_col, tgt]).copy()
    df[url_col] = df[url_col].astype(str).str.strip()
    df = df[df[url_col] != ""]
    df[tgt] = pd.to_numeric(df[tgt], errors="coerce")
    df = df.dropna(subset=[tgt])
    source_semantics = CONFIG["label_semantics"]
    label_mapping = {
        source_semantics["source_phishing"]: source_semantics["phishing"],
        source_semantics["source_legitimate"]: source_semantics["legitimate"],
    }
    unexpected_labels = set(df[tgt].unique()) - set(label_mapping)
    if unexpected_labels:
        raise ValueError(f"Unexpected source labels: {sorted(unexpected_labels)}")
    df[tgt] = df[tgt].map(label_mapping).astype(int)
    assert set(df[tgt].unique()) == {0, 1}, f"Unexpected labels: {df[tgt].unique()}"

    # Remove duplicate URLs (keeps first)
    df = df.drop_duplicates(subset=[url_col]).reset_index(drop=True)

    processed = ROOT / CONFIG["paths"]["processed"]
    processed.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed, index=False)
    print(f"Validated {len(df)} rows -> {processed}")
    return df