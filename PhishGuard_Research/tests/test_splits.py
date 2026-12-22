import pandas as pd
from src.data.splits import grouped_split, assert_no_domain_overlap, registered_domain

def test_registered_domain():
    assert registered_domain("https://www.bbc.co.uk/news") == "bbc.co.uk"
    assert registered_domain("https://login.secure.example.com/x") == "example.com"

def test_grouped_split_no_leakage():
    df = pd.DataFrame({
        "URL": [f"https://sub{i}.example.com/{i}" for i in range(20)] +
               [f"https://other{i}.test.com/{i}" for i in range(20)],
        "label": [0]*20 + [1]*20,
    })
    tr, te = grouped_split(df, "URL", "label")
    assert_no_domain_overlap(tr, te, "URL")