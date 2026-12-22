import pandas as pd, tldextract
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from src.config import CONFIG
from urllib.parse import urlparse

_ext = tldextract.TLDExtract(suffix_list_urls=())

def registered_domain(url: str) -> str:
    candidate = url if "://" in url else "//" + url
    host = urlparse(candidate).hostname or ""
    if not host: return ""
    ext = _ext(host)
    return f"{ext.domain}.{ext.suffix}".lower() if ext.suffix else host.lower()

def random_split(df, url_col, tgt_col):
    return train_test_split(df, test_size=CONFIG["splits"]["test_size"],
                            stratify=df[tgt_col],
                            random_state=CONFIG["splits"]["random_state"])

def grouped_split(df, url_col, tgt_col):
    groups = df[url_col].map(registered_domain)
    gss = GroupShuffleSplit(n_splits=1,
                            test_size=CONFIG["splits"]["test_size"],
                            random_state=CONFIG["splits"]["random_state"])
    tr, te = next(gss.split(df, df[tgt_col], groups))
    return df.iloc[tr], df.iloc[te]

def assert_no_domain_overlap(train: pd.DataFrame, test: pd.DataFrame, url_col: str):
    tr = set(train[url_col].map(registered_domain))
    te = set(test[url_col].map(registered_domain))
    overlap = tr & te
    assert not overlap, f"Domain leakage: {list(overlap)[:5]}"