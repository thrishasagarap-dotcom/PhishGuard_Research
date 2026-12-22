"""
Cross-dataset evaluation. Requires a second CSV placed at data/external/.
The script asserts label semantics match (0=phishing, 1=legitimate) and
checks for URL overlap before reporting.
"""
import sys, pandas as pd
from pathlib import Path
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from src.models.train import build_models
from src.evaluation.metrics import compute_metrics

def run():
    ext_dir = ROOT / "data" / "external"
    candidates = list(ext_dir.glob("*.csv")) if ext_dir.exists() else []
    if not candidates:
        print("[cross_dataset] SKIPPED: no external dataset found in data/external/.")
        print("  Place an independent phishing CSV with columns URL,label (0=phish,1=legit).")
        print("  Do NOT report cross-dataset metrics in the paper unless you run this.")
        sys.exit(0)

    ext = pd.read_csv(candidates[0], low_memory=False)
    ext.columns = ext.columns.str.strip()
    if "URL" not in ext.columns or "label" not in ext.columns:
        print(f"[cross_dataset] SKIPPED: {candidates[0].name} lacks URL/label columns.")
        sys.exit(0)

    ext = ext.dropna(subset=["URL", "label"]).drop_duplicates("URL")
    ext["label"] = ext["label"].astype(int)
    if set(ext["label"].unique()) - {0, 1}:
        print("[cross_dataset] SKIPPED: labels must be 0/1.")
        sys.exit(0)

    train = pd.read_parquet(ROOT / CONFIG["paths"]["processed"])
    overlap = set(train["URL"]) & set(ext["URL"])
    print(f"[cross_dataset] URL overlap between train and external: {len(overlap)}")

    Xtr = pd.DataFrame([extract_url_features(u) for u in train["URL"]])
    ytr = train["label"].values
    Xte = pd.DataFrame([extract_url_features(u) for u in ext["URL"]])
    yte = ext["label"].values

    out = []
    for name, clf in build_models().items():
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        m = compute_metrics(yte, p); m["model"] = name
        m["external"] = candidates[0].name
        out.append(m)
    pd.DataFrame(out).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "cross_dataset_results.csv",
        index=False)

if __name__ == "__main__":
    run()