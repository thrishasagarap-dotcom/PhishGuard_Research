import pandas as pd, joblib
from sklearn.model_selection import train_test_split
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from src.models.train import build_models
from src.evaluation.metrics import compute_metrics

def run():
    df = pd.read_parquet(ROOT / CONFIG["paths"]["processed"])
    uc, tc = CONFIG["columns"]["url"], CONFIG["columns"]["target"]
    X = pd.DataFrame([extract_url_features(u) for u in df[uc]])
    y = df[tc].values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=42)
    out = []
    for name, clf in build_models().items():
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        m = compute_metrics(yte, p); m["model"] = name; m["split"] = "random"
        out.append(m)
    pd.DataFrame(out).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "random_results.csv",
        index=False)

if __name__ == "__main__":
    run()