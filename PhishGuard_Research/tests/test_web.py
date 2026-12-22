import pytest
import json
import cv2
from src.web.app import create_app
from src.web.services import predict, read_history

@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c

def test_index(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"PhishGuard" in r.data
    assert b"Scan a website QR code" in r.data
    assert b"start-qr-scan" in r.data
    assert b"qr-file" in r.data

def test_invalid_url_rejected(client):
    r = client.post("/scan", data={"url": "http://127.0.0.1/"})
    assert r.status_code == 400

@pytest.mark.parametrize(
    ("image_format", "content_type"),
    [(".jpg", "image/jpeg"), (".png", "image/png")],
)
def test_qr_image_decodes_website_url(client, image_format, content_type):
    qr = cv2.QRCodeEncoder_create().encode("https://example.com/")
    qr = cv2.resize(qr, (580, 580), interpolation=cv2.INTER_NEAREST)
    qr = cv2.copyMakeBorder(qr, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    encoded, image = cv2.imencode(image_format, qr)
    assert encoded

    response = client.post(
        "/decode-qr-image",
        data=image.tobytes(),
        content_type=content_type,
    )

    assert response.status_code == 200
    assert response.json == {
        "value": "https://example.com/",
        "values": ["https://example.com/"],
    }

def test_qr_image_decodes_all_codes_in_frame(client):
    urls = ["https://example.com/one", "https://example.org/two"]
    codes = []
    for url in urls:
        qr = cv2.QRCodeEncoder_create().encode(url)
        qr = cv2.resize(qr, (240, 240), interpolation=cv2.INTER_NEAREST)
        codes.append(cv2.copyMakeBorder(
            qr, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255
        ))
    frame = cv2.copyMakeBorder(
        cv2.hconcat(codes),
        40,
        40,
        40,
        40,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    encoded, image = cv2.imencode(".png", frame)
    assert encoded

    response = client.post(
        "/decode-qr-image",
        data=image.tobytes(),
        content_type="image/png",
    )

    assert response.status_code == 200
    assert set(response.json["values"]) == set(urls)
    assert response.json["value"] in urls

def test_fast_qr_scan_decodes_clear_camera_frame(client):
    qr = cv2.QRCodeEncoder_create().encode("https://example.com/fast")
    qr = cv2.resize(qr, (580, 580), interpolation=cv2.INTER_NEAREST)
    qr = cv2.copyMakeBorder(qr, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    encoded, image = cv2.imencode(".jpg", qr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert encoded

    response = client.post(
        "/decode-qr-image?fast=1",
        data=image.tobytes(),
        content_type="image/jpeg",
    )

    assert response.status_code == 200
    assert response.json == {
        "value": "https://example.com/fast",
        "values": ["https://example.com/fast"],
    }

def test_fast_qr_scan_decodes_inverted_qr(client):
    qr = cv2.QRCodeEncoder_create().encode("https://example.com/inverted")
    qr = cv2.resize(qr, (320, 320), interpolation=cv2.INTER_NEAREST)
    qr = cv2.copyMakeBorder(qr, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    inverted = cv2.bitwise_not(qr)
    encoded, image = cv2.imencode(".jpg", inverted, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert encoded

    response = client.post(
        "/decode-qr-image?fast=1",
        data=image.tobytes(),
        content_type="image/jpeg",
    )

    assert response.status_code == 200
    assert response.json == {
        "value": "https://example.com/inverted",
        "values": ["https://example.com/inverted"],
    }

def test_qr_image_rejects_wrong_content_type(client):
    response = client.post("/decode-qr-image", data=b"not-an-image")

    assert response.status_code == 415

def test_qr_image_decodes_compressed_camera_style_image(client):
    qr = cv2.QRCodeEncoder_create().encode("https://example.com/camera")
    qr = cv2.resize(qr, (320, 320), interpolation=cv2.INTER_NEAREST)
    qr = cv2.copyMakeBorder(qr, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
    _, jpeg = cv2.imencode(".jpg", qr, [cv2.IMWRITE_JPEG_QUALITY, 55])

    response = client.post(
        "/decode-qr-image",
        data=jpeg.tobytes(),
        content_type="image/jpeg",
    )

    assert response.status_code == 200
    assert response.json == {
        "value": "https://example.com/camera",
        "values": ["https://example.com/camera"],
    }

def test_valid_url_shows_result(client, monkeypatch):
    monkeypatch.setattr(
        "src.web.routes.predict",
        lambda url: {
            "url": url,
            "decision": "legitimate",
            "phishing_probability": 0.2,
            "legitimate_probability": 0.8,
            "confidence": 0.6,
            "top_features": [],
            "timestamp": "2026-01-01T00:00:00+00:00",
            "model": "test",
        },
    )
    monkeypatch.setattr("src.web.routes.validate_url",
                        lambda url: (True, url))
    monkeypatch.setattr("src.web.routes.append_history", lambda _result: None)

    r = client.post("/scan", data={"url": "https://example.com/"})
    assert r.status_code == 200
    assert b"Decision:" in r.data
    assert b"legitimate" in r.data

def test_multiple_qr_urls_show_each_scan_result(client, monkeypatch):
    monkeypatch.setattr(
        "src.web.routes.predict",
        lambda url: {
            "url": url,
            "decision": "legitimate",
            "phishing_probability": 0.1,
            "legitimate_probability": 0.9,
            "confidence": 0.8,
            "brand_impersonation": None,
            "top_features": [],
            "timestamp": "2026-01-01T00:00:00+00:00",
            "model": "test",
        },
    )
    monkeypatch.setattr(
        "src.web.routes.validate_url",
        lambda url: (True, url),
    )
    monkeypatch.setattr("src.web.routes.append_history", lambda _result: None)

    response = client.post(
        "/scan",
        data={"url": ["https://example.com/one", "https://example.org/two"]},
    )

    assert response.status_code == 200
    assert b"QR scan results" in response.data
    assert b"https://example.com/one" in response.data
    assert b"https://example.org/two" in response.data

def test_amazon_india_root_slash_does_not_change_decision():
    with_slash = predict("https://www.amazon.in/")
    without_slash = predict("https://www.amazon.in")

    assert with_slash["decision"] == "legitimate"
    assert with_slash["decision"] == without_slash["decision"]

@pytest.mark.parametrize(
    ("phishing_probability", "expected_decision"),
    [
        (0.19, "legitimate"),
        (0.20, "manual_review"),
        (0.49, "manual_review"),
        (0.50, "phishing"),
    ],
)
def test_prediction_routes_moderate_phishing_probability_to_review(
    monkeypatch, phishing_probability, expected_decision
):
    class FakeClassifier:
        classes_ = [0, 1]

    class FakePipeline:
        named_steps = {"clf": FakeClassifier()}

        def predict_proba(self, _features):
            return [[phishing_probability, 1 - phishing_probability]]

    monkeypatch.setattr(
        "src.web.services.load_model",
        lambda _name: {"features": [], "pipeline": FakePipeline()},
    )

    result = predict("https://example.com/")

    assert result["decision"] == expected_decision

def test_brand_lookalike_overrides_low_model_phishing_probability(monkeypatch):
    class FakeClassifier:
        classes_ = [0, 1]

    class FakePipeline:
        named_steps = {"clf": FakeClassifier()}

        def predict_proba(self, _features):
            return [[0.01, 0.99]]

    monkeypatch.setattr(
        "src.web.services.load_model",
        lambda _name: {"features": [], "pipeline": FakePipeline()},
    )

    result = predict("https://www.googles.com/")

    assert result["decision"] == "phishing"
    assert result["brand_impersonation"] == "Google"

def test_history_skips_incomplete_records(tmp_path, monkeypatch):
    history_file = tmp_path / "history.jsonl"
    valid_record = {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "url": "https://example.com/",
        "decision": "legitimate",
        "phishing_probability": 0.2,
        "confidence": 0.6,
    }
    history_file.write_text(
        json.dumps(valid_record) + "\n"
        + json.dumps({"url": "https://incomplete.example"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("src.web.services.HISTORY_FILE", history_file)

    assert read_history() == [valid_record]

def test_history_csv(client):
    r = client.get("/history.csv")
    assert r.status_code == 200
    assert r.mimetype == "text/csv"