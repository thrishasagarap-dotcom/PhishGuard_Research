import pandas as pd, sys
from pathlib import Path
from src.config import CONFIG, ROOT

def audit():
    path = ROOT / CONFIG["paths"]["raw_data"]
    df = pd.read_csv(path, low_memory=False)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    tgt = CONFIG["columns"]["target"]
    print(f"\nTarget distribution:\n{df[tgt].value_counts(dropna=False)}")
    print(f"\nDuplicate URLs: {df[CONFIG['columns']['url']].duplicated().sum()}")
    print(f"Nulls per column (top 10):")
    print(df.isna().sum().sort_values(ascending=False).head(10))
    # Constant columns
    constant = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    print(f"\nConstant columns: {constant}")
    # Verify label semantics — print a few rows of both classes
    url_col = CONFIG["columns"]["url"]
    for lbl in df[tgt].unique():
        sample = df[df[tgt] == lbl][url_col].head(3).tolist()
        print(f"\nSample URLs where {tgt}={lbl}:")
        for u in sample: print(f"  {u}")

if __name__ == "__main__":
    audit()