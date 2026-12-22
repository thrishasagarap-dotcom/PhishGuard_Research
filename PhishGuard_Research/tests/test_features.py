from src.features.url_features import extract_url_features

def test_https():
    f = extract_url_features("https://example.com")
    assert f["is_https"] == 1

def test_ip_address():
    f = extract_url_features("http://192.168.1.1/login")
    assert f["is_ip_address"] == 1

def test_shortener():
    f = extract_url_features("https://bit.ly/abc")
    assert f["is_shortener"] == 1

def test_suspicious_words():
    f = extract_url_features("https://secure-login-verify.example.com")
    assert f["word_login"] == 1
    assert f["word_verify"] == 1

def test_empty_url_no_crash():
    f = extract_url_features("")
    assert f["url_length"] == 0

def test_root_trailing_slash_does_not_change_features():
    assert extract_url_features("https://www.amazon.in/") == \
        extract_url_features("https://www.amazon.in")
    assert extract_url_features("https://example.com/?a=1") == \
        extract_url_features("https://example.com?a=1")

def test_brand_lookalike_detection():
    assert extract_url_features("https://www.googles.com/")["brand_lookalike"] == 1
    assert extract_url_features("https://www.google.com/")["brand_lookalike"] == 0