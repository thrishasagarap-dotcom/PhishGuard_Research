"""
Temporal evaluation requires a timestamp column in the raw data.
This script refuses to fabricate timestamps and exits cleanly if the
column is not present.
"""
import sys, pandas as pd
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from sklearn.ensemble import RandomForestClassifier
from src.evaluation.metrics import compute_metrics

def run():
    df = pd.read_parquet(ROOT / CONFIG["paths"]["processed"])
    if "timestamp" not in df.columns:
        print("[run_temporal] SKIPPED: dataset has no `timestamp` column. "
              "Do not fabricate one. Provide a dataset with real timestamps "
              "or omit temporal claims from the paper.")
        sys.exit(0)

    df = df.sort_values("timestamp").reset_index(drop=True)
    split = int(len(df) * 0.7)
    tr, te = df.iloc[:split], df.iloc[split:]

    Xtr = pd.DataFrame([extract_url_features(u) for u in tr["URL"]])
    Xte = pd.DataFrame([extract_url_features(u) for u in te["URL"]])
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                 random_state=42, class_weight="balanced")
    clf.fit(Xtr, tr["label"].values)
    p = clf.predict_proba(Xte)[:, 1]
    m = compute_metrics(te["label"].values, p)
    m["split"] = "temporal"
    pd.DataFrame([m]).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "temporal_results.csv",
        index=False)

if __name__ == "__main__":
    run()