import shap, joblib, pandas as pd
from pathlib import Path
from src.config import CONFIG, ROOT

def load_and_explain(model_name="random_forest", X_sample: pd.DataFrame = None):
    bundle = joblib.load(ROOT / CONFIG["paths"]["artifacts"] / "models" / f"{model_name}.joblib")
    pipe = bundle["pipeline"]
    clf = pipe.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    X_t = pipe[:-1].transform(X_sample)
    sv = explainer.shap_values(X_t)
    if isinstance(sv, list):
        sv = sv[1]
    return sv, X_t, list(bundle["features"])