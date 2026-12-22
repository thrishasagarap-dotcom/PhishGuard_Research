from src.web.safety import validate_url

def test_reject_private_ip():
    ok, _ = validate_url("http://127.0.0.1/")
    assert not ok

def test_reject_javascript_scheme():
    ok, _ = validate_url("javascript:alert(1)")
    assert not ok

def test_reject_too_long():
    ok, _ = validate_url("https://example.com/" + "a" * 3000)
    assert not ok

def test_reject_empty():
    ok, _ = validate_url("")
    assert not ok

def test_accept_public_domain():
    # Requires network DNS; skip in offline CI by marking
    import pytest
    pytest.importorskip("socket")
    ok, _ = validate_url("https://www.wikipedia.org")
    assert ok

def test_accept_unresolvable_host_for_url_analysis(monkeypatch):
    import socket

    def raise_gaierror(*args, **kwargs):
        raise socket.gaierror("name does not resolve")

    monkeypatch.setattr("src.web.safety.socket.getaddrinfo", raise_gaierror)
    ok, normalized = validate_url("https://unregistered.invalid/path")

    assert ok
    assert normalized == "https://unregistered.invalid/path"

def test_still_reject_private_resolved_host(monkeypatch):
    monkeypatch.setattr(
        "src.web.safety.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, None, ("192.168.1.10", 0))],
    )
    ok, _ = validate_url("https://internal.example")

    assert not ok