import json, joblib, pandas as pd, numpy as np
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features, find_brand_impersonation

MODEL_DIR = ROOT / CONFIG["paths"]["artifacts"] / "models"
HISTORY_FILE = ROOT / "artifacts" / "scan_history.jsonl"
PHISHING_THRESHOLD = 0.5
LEGITIMATE_MAX_PHISHING_PROBABILITY = 0.2

_cache = {}

def load_model(name: str = "random_forest"):
    if name in _cache:
        return _cache[name]
    bundle = joblib.load(MODEL_DIR / f"{name}.joblib")
    _cache[name] = bundle
    return bundle

def predict(raw_url: str, model_name: str = "random_forest") -> dict:
    bundle = load_model(model_name)
    feats = extract_url_features(raw_url)
    X = pd.DataFrame([feats]).reindex(columns=bundle["features"], fill_value=0)
    candidate = raw_url if "://" in raw_url else "//" + raw_url
    host = urlparse(candidate).hostname or ""
    brand_impersonation = find_brand_impersonation(host)

    pipe = bundle["pipeline"]
    clf_proba = pipe.predict_proba(X)[0]
    classes = list(pipe.named_steps["clf"].classes_)
    # Validation maps class 0 to phishing and class 1 to legitimate.
    p_phish = float(clf_proba[classes.index(0)])
    p_legit = float(clf_proba[classes.index(1)])

    # Uncertainty: distance from 0.5
    confidence = abs(p_phish - 0.5) * 2  # 0 = maximally uncertain, 1 = maximally sure
    if p_phish >= PHISHING_THRESHOLD or brand_impersonation:
        decision = "phishing"
    elif p_phish >= LEGITIMATE_MAX_PHISHING_PROBABILITY:
        decision = "manual_review"
    else:
        decision = "legitimate"

    # SHAP-lite: tree feature importances mapped to this sample (fast, honest)
    clf = pipe.named_steps["clf"]
    top_features = []
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        order = np.argsort(-importances)[:10]
        for i in order:
            top_features.append({
                "feature": bundle["features"][i],
                "importance": float(importances[i]),
                "value": float(X.iloc[0, i]),
            })

    return {
        "url": raw_url,
        "decision": decision,
        "phishing_probability": round(p_phish, 4),
        "legitimate_probability": round(p_legit, 4),
        "confidence": round(confidence, 4),
        "brand_impersonation": brand_impersonation,
        "top_features": top_features,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
    }

def append_history(record: dict):
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

def read_history(limit: int = 100) -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()[-limit:]
    out = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        required = {"timestamp", "url", "decision", "phishing_probability", "confidence"}
        if isinstance(record, dict) and required.issubset(record):
            out.append(record)
    return list(reversed(out))

def compute_stats() -> dict:
    history = read_history(limit=10000)
    total = len(history)
    phishing = sum(1 for h in history if h["decision"] == "phishing")
    legit = sum(1 for h in history if h["decision"] == "legitimate")
    review = sum(1 for h in history if h["decision"] == "manual_review")
    return {"total": total, "phishing": phishing,
            "legitimate": legit, "manual_review": review}