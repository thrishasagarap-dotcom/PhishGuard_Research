import time, json, joblib
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from src.data.splits import grouped_split, assert_no_domain_overlap
from src.evaluation.metrics import compute_metrics

def build_models():
    c = CONFIG["models"]
    return {
        "logistic_regression": LogisticRegression(**c["logistic_regression"]),
        "random_forest": RandomForestClassifier(n_jobs=-1, random_state=42, **c["random_forest"]),
        "extra_trees": ExtraTreesClassifier(n_jobs=-1, random_state=42, **c["extra_trees"]),
        "xgboost": XGBClassifier(random_state=42, **c["xgboost"]),
    }

def featurize(df, url_col):
    return pd.DataFrame([extract_url_features(u) for u in df[url_col]])

def train_all(processed_path=None):
    dataset_path = processed_path or ROOT / CONFIG["paths"]["processed"]
    df = pd.read_parquet(dataset_path)
    url_col, tgt_col = CONFIG["columns"]["url"], CONFIG["columns"]["target"]

    train_df, test_df = grouped_split(df, url_col, tgt_col)
    assert_no_domain_overlap(train_df, test_df, url_col)

    Xtr, ytr = featurize(train_df, url_col), train_df[tgt_col]
    Xte, yte = featurize(test_df, url_col), test_df[tgt_col]

    art = ROOT / CONFIG["paths"]["artifacts"] / "models"
    art.mkdir(parents=True, exist_ok=True)

    results = []
    for name, clf in build_models().items():
        t0 = time.time()
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        m = compute_metrics(yte, proba)
        m["model"] = name
        m["train_seconds"] = round(time.time() - t0, 2)
        results.append(m)
        joblib.dump({"pipeline": pipe, "features": list(Xtr.columns)},
                    art / f"{name}.joblib")
        print(name, m)

    pd.DataFrame(results).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "grouped_results.csv",
        index=False,
    )

if __name__ == "__main__":
    train_all()