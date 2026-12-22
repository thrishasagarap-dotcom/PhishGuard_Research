import pandas as pd
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from src.data.splits import grouped_split, assert_no_domain_overlap
from src.models.train import build_models
from src.evaluation.metrics import compute_metrics

def run():
    df = pd.read_parquet(ROOT / CONFIG["paths"]["processed"])
    uc, tc = CONFIG["columns"]["url"], CONFIG["columns"]["target"]
    tr, te = grouped_split(df, uc, tc)
    assert_no_domain_overlap(tr, te, uc)
    Xtr = pd.DataFrame([extract_url_features(u) for u in tr[uc]])
    Xte = pd.DataFrame([extract_url_features(u) for u in te[uc]])
    out = []
    for name, clf in build_models().items():
        clf.fit(Xtr, tr[tc].values)
        p = clf.predict_proba(Xte)[:, 1]
        m = compute_metrics(te[tc].values, p); m["model"] = name; m["split"] = "grouped"
        out.append(m)
    pd.DataFrame(out).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "grouped_results.csv",
        index=False)

if __name__ == "__main__":
    run()