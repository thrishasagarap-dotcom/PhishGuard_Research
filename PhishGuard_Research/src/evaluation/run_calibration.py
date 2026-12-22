import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from src.data.splits import grouped_split
from src.calibration.calibrate import (expected_calibration_error,
                                       platt_fit, isotonic_fit)
from src.evaluation.metrics import compute_metrics
from sklearn.metrics import brier_score_loss

def run():
    df = pd.read_parquet(ROOT / CONFIG["paths"]["processed"])
    uc, tc = CONFIG["columns"]["url"], CONFIG["columns"]["target"]
    tr, te = grouped_split(df, uc, tc)
    Xtr = pd.DataFrame([extract_url_features(u) for u in tr[uc]])
    Xte = pd.DataFrame([extract_url_features(u) for u in te[uc]])
    ytr, yte = tr[tc].values, te[tc].values

    # Calibration split from training data
    Xfit, Xcal, yfit, ycal = train_test_split(
        Xtr, ytr, test_size=0.25, stratify=ytr, random_state=42)

    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                 random_state=42, class_weight="balanced")
    clf.fit(Xfit, yfit)

    raw_test  = clf.predict_proba(Xte)[:, 1]
    raw_cal   = clf.predict_proba(Xcal)[:, 1]

    platt = platt_fit(raw_cal, ycal)
    iso   = isotonic_fit(raw_cal, ycal)

    rows = []
    for name, p in [("uncalibrated", raw_test),
                    ("platt", platt(raw_test)),
                    ("isotonic", iso(raw_test))]:
        rows.append({
            "calibration": name,
            "brier": float(brier_score_loss(yte, p)),
            "ece":   expected_calibration_error(yte, p),
            **{k: v for k, v in compute_metrics(yte, p).items()
               if k in ("accuracy","f1","roc_auc","pr_auc")},
        })
    pd.DataFrame(rows).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "calibration_results.csv",
        index=False)

if __name__ == "__main__":
    run()