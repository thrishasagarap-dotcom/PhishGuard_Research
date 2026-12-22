import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

def expected_calibration_error(y_true, proba, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (proba >= lo) & (proba < hi)
        if mask.sum() == 0: continue
        ece += mask.mean() * abs(y_true[mask].mean() - proba[mask].mean())
    return float(ece)

def platt_fit(proba_val, y_val):
    lr = LogisticRegression()
    lr.fit(proba_val.reshape(-1, 1), y_val)
    return lambda p: lr.predict_proba(p.reshape(-1, 1))[:, 1]

def isotonic_fit(proba_val, y_val):
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(proba_val, y_val)
    return iso.predict