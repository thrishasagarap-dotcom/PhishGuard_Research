import numpy as np

def risk_coverage_curve(y_true, proba, confidence=None):
    """
    Sort by confidence (distance from 0.5). At each coverage level,
    compute error rate on the retained fraction.
    """
    if confidence is None:
        confidence = np.abs(proba - 0.5)
    order = np.argsort(-confidence)
    y_sorted = y_true[order]
    pred_sorted = (proba[order] >= 0.5).astype(int)
    errors = (pred_sorted != y_sorted).cumsum()
    coverages = np.arange(1, len(y_true) + 1) / len(y_true)
    risks = errors / np.arange(1, len(y_true) + 1)
    return coverages, risks

def selective_at_coverage(y_true, proba, target_coverage):
    coverages, risks = risk_coverage_curve(y_true, proba)
    idx = np.searchsorted(coverages, target_coverage)
    idx = min(idx, len(risks) - 1)
    return {"coverage": float(coverages[idx]), "risk": float(risks[idx])}