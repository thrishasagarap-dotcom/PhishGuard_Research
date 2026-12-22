import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from src.data.splits import grouped_split
from src.selective.selective import risk_coverage_curve, selective_at_coverage

def run():
    df = pd.read_parquet(ROOT / CONFIG["paths"]["processed"])
    uc, tc = CONFIG["columns"]["url"], CONFIG["columns"]["target"]
    tr, te = grouped_split(df, uc, tc)
    Xtr = pd.DataFrame([extract_url_features(u) for u in tr[uc]])
    Xte = pd.DataFrame([extract_url_features(u) for u in te[uc]])
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                 random_state=42, class_weight="balanced")
    clf.fit(Xtr, tr[tc].values)
    p = clf.predict_proba(Xte)[:, 1]

    rows = []
    for c in CONFIG["selective"]["target_coverage"]:
        r = selective_at_coverage(te[tc].values, p, c)
        r["target_coverage"] = c
        rows.append(r)
    pd.DataFrame(rows).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "selective_results.csv",
        index=False)

if __name__ == "__main__":
    run()