import pandas as pd
from src.config import CONFIG, ROOT
from src.features.url_features import extract_url_features
from src.data.splits import grouped_split
from sklearn.ensemble import RandomForestClassifier
from src.evaluation.metrics import compute_metrics

FEATURE_GROUPS = {
    "length_only":   ["url_length","hostname_length","path_length","query_length"],
    "char_counts":   ["dot_count","hyphen_count","underscore_count","slash_count",
                      "digit_count","digit_ratio","colon_count","semicolon_count",
                      "at_count","question_count","equal_count","ampersand_count","percent_count"],
    "structural":    ["subdomain_count","is_https","is_ip_address","has_port",
                      "has_punycode","has_www","is_shortener","host_entropy"],
    "keywords":      None,  # all word_* features
    "all":           None,
}

def _filter(df, group):
    if group in (None, "all"): return df
    return df[group]

def run():
    df = pd.read_parquet(ROOT / CONFIG["paths"]["processed"])
    uc, tc = CONFIG["columns"]["url"], CONFIG["columns"]["target"]
    tr, te = grouped_split(df, uc, tc)
    F_tr = pd.DataFrame([extract_url_features(u) for u in tr[uc]])
    F_te = pd.DataFrame([extract_url_features(u) for u in te[uc]])
    kw_cols = [c for c in F_tr.columns if c.startswith("word_")]
    out = []
    for name, cols in FEATURE_GROUPS.items():
        if name == "keywords": cols = kw_cols
        Xtr = _filter(F_tr, cols); Xte = _filter(F_te, cols)
        clf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42,
                                     class_weight="balanced")
        clf.fit(Xtr, tr[tc].values)
        p = clf.predict_proba(Xte)[:, 1]
        m = compute_metrics(te[tc].values, p)
        m["ablation"] = name; m["n_features"] = Xtr.shape[1]
        out.append(m)
    pd.DataFrame(out).to_csv(
        ROOT / CONFIG["paths"]["reports"] / "tables" / "ablation_results.csv",
        index=False)

if __name__ == "__main__":
    run()